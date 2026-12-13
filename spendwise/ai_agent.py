"""AI analyst: an LLM that explores the data through tools.

* ``discover`` – the model investigates freely and returns structured findings
  (patterns the fixed rule-based insights may not cover).
* ``ask`` – answers a user's question using the same tools.

Every amount the model cites is checked against the numbers the tools actually
returned (``verify_figures``), so unsupported figures are flagged in the UI.
The chat client is injectable, which lets the loop be tested without an API.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol

from .ai_tools import TOOL_SCHEMAS, DataToolbox

MAX_STEPS = 8            # model turns that may request tools
MAX_TOOL_CALLS = 24      # hard cap across the whole run
MAX_TOOL_RESULT_CHARS = 6000


# --------------------------------------------------------------------------- client
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatClient(Protocol):
    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 json_mode: bool = False) -> Reply: ...


class GroqChat:
    """Groq chat-completions client (OpenAI-compatible tool calling)."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.2, search_model: str | None = None):
        from groq import Groq

        self.client = Groq(api_key=api_key, timeout=60.0, max_retries=2)
        self.model = model
        self.search_model = search_model or model
        self.temperature = temperature

    def web_search(self, messages) -> str:
        """One completion with Groq's built-in browser search enabled (search happens server-side)."""
        resp = self.client.chat.completions.create(
            model=self.search_model, messages=messages, temperature=0, max_tokens=700,
            tools=[{"type": "browser_search"}], reasoning_effort="low")
        return resp.choices[0].message.content or ""

    def complete(self, messages, tools=None, json_mode=False) -> Reply:
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": self.temperature,
                        "max_tokens": 2048}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments or "{}") for tc in (msg.tool_calls or [])]
        return Reply(content=msg.content, tool_calls=calls)


class AIError(RuntimeError):
    """User-facing error from the AI layer."""


def groq_client() -> GroqChat:
    from . import llm

    key = llm._secret("GROQ_API_KEY")
    if not key:
        raise AIError("Groq is not configured. Set GROQ_API_KEY to use the AI analyst.")
    try:
        return GroqChat(key, llm.model_name(), search_model=llm.search_model_name())
    except ImportError as exc:
        raise AIError("The 'groq' package is not installed (pip install groq).") from exc


def _translate_error(exc: Exception) -> AIError:
    try:
        from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
    except ImportError:
        return AIError(str(exc))
    if isinstance(exc, AuthenticationError):
        return AIError("Groq rejected the API key. Check GROQ_API_KEY.")
    if isinstance(exc, RateLimitError):
        msg = str(exc)
        wait = re.search(r"try again in ([0-9hms.]+)", msg)
        when = f" Try again in {wait.group(1)}." if wait else ""
        if "per day" in msg or "TPD" in msg or "RPD" in msg:
            return AIError("Your Groq daily limit for this model is used up." + (when or " Try again later.")
                           + " You can set GROQ_MODEL to another Groq model, or upgrade your Groq plan.")
        return AIError("Groq rate limit reached (free tier: tokens per minute)." + (when or " Wait a minute and try again."))
    if isinstance(exc, APIStatusError):
        return AIError(f"Groq API error ({exc.status_code}). If the model was retired or does not support "
                       "tool calling, set GROQ_MODEL to a current Groq model that does.")
    if isinstance(exc, APIConnectionError):
        return AIError("Could not reach the Groq API. Check your internet connection.")
    return AIError(f"AI request failed: {exc}")


# --------------------------------------------------------------------------- loop
@dataclass
class AgentResult:
    content: str
    calls: list[dict]
    steps: int


def run_agent(client: ChatClient, toolbox: DataToolbox, messages: list[dict]) -> AgentResult:
    """Let the model call tools until it answers (bounded by MAX_STEPS / MAX_TOOL_CALLS)."""
    msgs = list(messages)
    for step in range(1, MAX_STEPS + 1):
        try:
            reply = client.complete(msgs, tools=TOOL_SCHEMAS)
        except AIError:
            raise
        except Exception as exc:
            raise _translate_error(exc) from exc
        if not reply.tool_calls:
            return AgentResult(reply.content or "", toolbox.calls, step)
        msgs.append({"role": "assistant", "content": reply.content or "",
                     "tool_calls": [{"id": tc.id, "type": "function",
                                     "function": {"name": tc.name, "arguments": tc.arguments}}
                                    for tc in reply.tool_calls]})
        for tc in reply.tool_calls:
            if len(toolbox.calls) >= MAX_TOOL_CALLS:
                result = json.dumps({"error": "tool call limit reached; answer with what you have"})
            else:
                result = toolbox.call(tc.name, tc.arguments)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": result[:MAX_TOOL_RESULT_CHARS]})
    # out of steps: ask for an answer without tools
    msgs.append({"role": "user", "content": "Stop calling tools now and answer with the data gathered so far."})
    try:
        reply = client.complete(msgs, tools=None)
    except Exception as exc:
        raise _translate_error(exc) from exc
    return AgentResult(reply.content or "", toolbox.calls, MAX_STEPS + 1)


# --------------------------------------------------------------------------- verification
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(k|K|m|M|lac|lakh|%)?(?![\w])")


def extract_amounts(text: str) -> list[float]:
    """Currency-like figures in text (>= 100, not percentages or years)."""
    out = []
    for m in _NUM_RE.finditer(text or ""):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        if suffix == "%":
            continue
        v = float(raw.replace(",", ""))
        v *= {"k": 1e3, "m": 1e6, "lac": 1e5, "lakh": 1e5}.get(suffix, 1)
        if v < 100:
            continue
        if "," not in raw and not suffix and 1990 <= v <= 2100 and v.is_integer():
            continue  # a year
        out.append(v)
    return out


def _numbers_in(obj) -> set[float]:
    nums: set[float] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            nums |= _numbers_in(v)
    elif isinstance(obj, list):
        for v in obj:
            nums |= _numbers_in(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        nums.add(abs(float(obj)))
    elif isinstance(obj, str):
        nums |= set(extract_amounts(obj))
    return nums


def data_numbers(calls: list[dict]) -> set[float]:
    nums: set[float] = set()
    for c in calls:
        try:
            nums |= _numbers_in(json.loads(c["result"]))
        except (ValueError, KeyError):
            continue
    return nums


def verify_figures(text: str, known: set[float], rel_tol: float = 0.02) -> tuple[list[float], list[float]]:
    """Split the amounts mentioned in text into (matched, unmatched) against tool data.

    A figure matches if it is within ``rel_tol`` of a tool number (allows
    rounding such as "PKR 48k" for 48,000).
    """
    matched, unmatched = [], []
    for v in extract_amounts(text):
        if any(abs(v - k) <= max(1.0, rel_tol * k) for k in known):
            matched.append(v)
        else:
            unmatched.append(v)
    return matched, unmatched


# --------------------------------------------------------------------------- prompts
_BASE = (
    "You are SpendWise's financial data analyst for a user in Pakistan. Amounts are in {currency}. "
    "You can only learn about the data by calling the provided tools; never invent numbers. "
    "Quote figures exactly as the tools return them (you may round, e.g. 48,000 → 48k). "
    "Statistically unusual transactions are things to review, never 'fraud'. "
    "Do not give investment, tax or legal advice."
)

DISCOVER_SYSTEM = _BASE + (
    "\n\nTask: investigate this person's spending and find non-obvious, useful patterns. Start with "
    "get_overview, then dig wherever the data looks interesting. Ideas (not a checklist): recurring charges "
    "and price increases, subscriptions that overlap, merchants that quietly grew, categories drifting "
    "month to month, timing habits (weekdays, salary-week splurges, end of month), many small purchases that "
    "add up, concentration on a few merchants, irregular income, seasonal effects, duplicate-looking charges, "
    "budget pressure, progress towards savings goals. Look for things a simple dashboard would miss. "
    "Use 5-12 tool calls."
)

FINDINGS_INSTRUCTION = (
    "Now report your findings as JSON only, in this exact shape:\n"
    '{{"findings": [{{"title": "short headline with the key number", '
    '"detail": "2-3 sentences explaining the pattern with figures from the tools", '
    '"severity": "alert|warning|info|positive", '
    '"topic": "one or two words, e.g. subscriptions, timing, merchants, income", '
    '"action": "one concrete, practical suggestion"}}]}}\n'
    "Give 4-8 findings, most important first. Every number must come from the tool results. "
    "Prefer patterns that are not just restating totals. Currency: {currency}."
)

ASK_SYSTEM = _BASE + (
    "\n\nAnswer the user's question about their own spending. Call tools to get the facts first. "
    "Be concise (under 200 words), use bullet points for lists, and state the figures you relied on. "
    "Relative dates such as 'last month' or 'this month' refer to the latest data (see get_overview), not "
    "today's calendar date. For savings goals call goal_status. "
    "If the data cannot answer the question, say so plainly."
)


# --------------------------------------------------------------------------- high level
@dataclass
class Finding:
    title: str
    detail: str
    severity: str
    topic: str
    action: str
    verified: bool
    unmatched: list[float]


@dataclass
class DiscoverResult:
    findings: list[Finding]
    calls: list[dict]
    raw: str


VALID_SEVERITY = {"alert", "warning", "info", "positive"}


_CITATION_RE = re.compile(r"\s*【[^】]*】")


def clean_text(text: str) -> str:
    """Remove model citation markers such as 【functions.recurring_payments】 (gpt-oss adds these)."""
    return _CITATION_RE.sub("", text or "").strip()


def parse_findings(raw: str, known: set[float]) -> list[Finding]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise AIError("The AI did not return findings in the expected format. Try again.")
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise AIError("The AI did not return valid JSON findings. Try again.") from exc
    items = data.get("findings", []) if isinstance(data, dict) else data
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not it.get("title"):
            continue
        title, detail = clean_text(str(it.get("title", ""))), clean_text(str(it.get("detail", "")))
        action = clean_text(str(it.get("action", "")))
        sev = str(it.get("severity", "info")).lower().strip()
        _, unmatched = verify_figures(" ".join([title, detail, action]), known)
        out.append(Finding(title=title, detail=detail, severity=sev if sev in VALID_SEVERITY else "info",
                           topic=str(it.get("topic", "")).strip().lower() or "general", action=action,
                           verified=not unmatched, unmatched=unmatched))
    if not out:
        raise AIError("The AI returned no findings. Try again.")
    return out


def discover(client: ChatClient, toolbox: DataToolbox) -> DiscoverResult:
    cur = toolbox.currency
    msgs = [{"role": "system", "content": DISCOVER_SYSTEM.format(currency=cur)},
            {"role": "user", "content": "Investigate my spending data and find the most useful patterns."}]
    explored = run_agent(client, toolbox, msgs)
    final_msgs = msgs + [
        {"role": "assistant", "content": explored.content or "(exploration complete)"},
        {"role": "user", "content": "Data you gathered:\n" + "\n".join(
            f"- {c['tool']}({json.dumps(c['args'])}) -> {c['result'][:1500]}" for c in toolbox.calls)
            + "\n\n" + FINDINGS_INSTRUCTION.format(currency=cur)},
    ]
    try:
        reply = client.complete(final_msgs, tools=None, json_mode=True)
    except Exception as exc:
        raise _translate_error(exc) from exc
    known = data_numbers(toolbox.calls)
    return DiscoverResult(findings=parse_findings(reply.content or "", known), calls=toolbox.calls,
                          raw=reply.content or "")


@dataclass
class Answer:
    text: str
    calls: list[dict]
    verified: bool
    unmatched: list[float]


def ask(client: ChatClient, toolbox: DataToolbox, question: str, history: list[dict] | None = None) -> Answer:
    question = (question or "").strip()
    if not question:
        raise AIError("Please type a question.")
    if len(question) > 1000:
        raise AIError("Please keep questions under 1,000 characters.")
    msgs = [{"role": "system", "content": ASK_SYSTEM.format(currency=toolbox.currency)}]
    for h in (history or [])[-6:]:   # short memory of the conversation (text only)
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:2000]})
    msgs.append({"role": "user", "content": question})
    res = run_agent(client, toolbox, msgs)
    text = clean_text(res.content)
    _, unmatched = verify_figures(text, data_numbers(res.calls))
    return Answer(text=text or "The AI returned an empty answer.", calls=res.calls,
                  verified=not unmatched, unmatched=unmatched)
