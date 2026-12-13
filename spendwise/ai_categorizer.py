"""AI categorization for transactions the rules and ML model left in "Other".

Only the transaction *descriptions* are sent (deduplicated by merchant), never
amounts or dates. The model answers with numeric ids, so its output is mapped
back by index and cannot rename or invent transactions. Suggestions are shown
for review; nothing is saved until the user accepts them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

from . import config
from .ai_agent import AIError, ChatClient, _translate_error
from .categorizer import normalize_description

BATCH_SIZE = 60
MAX_DESCRIPTIONS = 300
DEFAULT_ACCEPT_CONFIDENCE = 0.6
WEB_LOOKUPS_PER_RUN = 5          # each lookup can cost 5k-50k Groq tokens (search results count as input)
WEB_ACCEPT_CONFIDENCE = 0.6

SYSTEM = (
    "You categorize bank-statement transaction descriptions for a person in Pakistan. "
    "Categories: {cats}. "
    "Use your knowledge of Pakistani and international merchants, brands, abbreviations and payment "
    "processors (e.g. 'CHAAYE KHANA' is a cafe → Food, 'XJ-PAY' is unknown). "
    "Rent and home maintenance → Housing; donations and zakat → Charity; bank charges, taxes and insurance → "
    "Taxes & Fees; transfers to people and card bill payments → Transfers; ATM withdrawals → Cash. "
    "Use 'Other' only when you genuinely cannot tell. "
    "Never guess wildly: give low confidence when unsure."
)

INSTRUCTION = (
    "Categorize each description. Reply with JSON only:\n"
    '{{"results": [{{"id": <number>, "category": "<one of: {cats}>", "confidence": <0.0-1.0>, '
    '"reason": "<max 12 words>"}}]}}\n'
    "Include every id exactly once.\n\nDescriptions:\n{items}"
)


def candidates(df: pd.DataFrame, scope: str = "uncategorized") -> pd.DataFrame:
    """Expense rows eligible for AI categorization.

    scope="uncategorized": rows no rule or confident ML prediction matched.
    scope="all_other": every expense in "Other" that the user has not set manually
    (includes keyword matches such as ATM withdrawals).
    """
    exp = df[(df["type"] == "expense") & (df["category"] == "Other")]
    if scope == "uncategorized":
        exp = exp[exp["category_source"].isin(["default", "ml"])]
    else:
        exp = exp[~exp["category_source"].isin(["manual", "ai"])]
    return exp


def group_descriptions(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per merchant (normalized description) with the ids it covers."""
    if rows.empty:
        return pd.DataFrame(columns=["merchant", "description", "transactions", "ids"])
    g = rows.assign(merchant=rows["description"].map(normalize_description)).groupby("merchant")
    out = pd.DataFrame({
        "description": g["description"].agg(lambda s: s.mode().iloc[0]),
        "transactions": g.size(),
        "ids": g["id"].agg(list),
    }).reset_index()
    return out.sort_values("transactions", ascending=False).head(MAX_DESCRIPTIONS).reset_index(drop=True)


def _parse(raw: str, n: int) -> dict[int, dict]:
    try:
        data = json.loads(raw or "")
    except json.JSONDecodeError as exc:
        raise AIError("The AI returned an invalid response. Try again.") from exc
    items = data.get("results", []) if isinstance(data, dict) else []
    valid = {c.lower(): c for c in config.EXPENSE_CATEGORIES}
    out: dict[int, dict] = {}
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        try:
            i = int(it.get("id"))
        except (TypeError, ValueError):
            continue
        cat = valid.get(str(it.get("category", "")).strip().lower())
        if not (0 <= i < n) or cat is None or i in out:
            continue
        try:
            conf = min(max(float(it.get("confidence", 0.0)), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.0
        out[i] = {"category": cat, "confidence": conf, "reason": str(it.get("reason", ""))[:120]}
    return out


def suggest(client: ChatClient, groups: pd.DataFrame) -> pd.DataFrame:
    """Ask the model for a category per merchant group.

    Returns ``groups`` plus columns suggested, confidence, reason, accept.
    Groups the model skipped or answered invalidly stay "Other" with confidence 0.
    """
    if groups.empty:
        raise AIError("There are no transactions to categorize.")
    cats = ", ".join(config.EXPENSE_CATEGORIES)
    sugg: dict[int, dict] = {}
    descs = groups["description"].tolist()
    for start in range(0, len(descs), BATCH_SIZE):
        chunk = descs[start:start + BATCH_SIZE]
        items = "\n".join(f"{j}: {d[:120]}" for j, d in enumerate(chunk))
        msgs = [{"role": "system", "content": SYSTEM.format(cats=cats)},
                {"role": "user", "content": INSTRUCTION.format(cats=cats, items=items)}]
        try:
            reply = client.complete(msgs, tools=None, json_mode=True)
        except AIError:
            raise
        except Exception as exc:
            raise _translate_error(exc) from exc
        for j, s in _parse(reply.content or "", len(chunk)).items():
            sugg[start + j] = s
    out = groups.copy()
    out["suggested"] = [sugg.get(i, {}).get("category", "Other") for i in range(len(out))]
    out["confidence"] = [sugg.get(i, {}).get("confidence", 0.0) for i in range(len(out))]
    out["reason"] = [sugg.get(i, {}).get("reason", "No answer from the AI") for i in range(len(out))]
    out["accept"] = (out["suggested"] != "Other") & (out["confidence"] >= DEFAULT_ACCEPT_CONFIDENCE)
    return out


def apply(repo, reviewed: pd.DataFrame, remember: bool = True) -> int:
    """Save accepted suggestions (source 'ai'); optionally remember per merchant."""
    acc = reviewed[reviewed["accept"] & reviewed["suggested"].isin(config.EXPENSE_CATEGORIES)]
    updates = {int(i): (cat, float(conf)) for ids, cat, conf in
               zip(acc["ids"], acc["suggested"], acc["confidence"]) for i in ids}
    n = repo.set_ai_categories(updates)
    if remember and not acc.empty:
        repo.add_rules({m: c for m, c in zip(acc["merchant"], acc["suggested"]) if m})
    return n


# --------------------------------------------------------------------------- web lookup
SEARCH_SYSTEM = (
    "You identify the business behind a transaction description from a Pakistani bank statement. "
    "Search the web once or twice for the merchant name, then answer. "
    "Reply with JSON only, no other text: "
    '{{"business": "<what the business is, max 12 words>", "category": "<one of: {cats}>", '
    '"confidence": <0.0-1.0>}}. '
    "If the search does not identify it, use category Other with confidence below 0.3."
)


def needs_lookup(sugg: pd.DataFrame, threshold: float = DEFAULT_ACCEPT_CONFIDENCE) -> pd.Series:
    """Rows the AI could not place confidently (still Other, or low confidence)."""
    return (sugg["suggested"] == "Other") | (sugg["confidence"] < threshold)


def parse_lookup(raw: str) -> dict | None:
    """Parse the search model's JSON answer; None when unusable."""
    text = re.sub(r"\s*【[^】]*】", "", raw or "")
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    valid = {c.lower(): c for c in config.EXPENSE_CATEGORIES}
    cat = valid.get(str(data.get("category", "")).strip().lower())
    if cat is None:
        return None
    try:
        conf = min(max(float(data.get("confidence", 0.0)), 0.0), 1.0)
    except (TypeError, ValueError):
        conf = 0.0
    business = str(data.get("business", "")).strip()[:120] or "Unknown business"
    return {"business": business, "category": cat, "confidence": conf}


@dataclass
class LookupRun:
    table: pd.DataFrame
    searched: int = 0
    from_cache: int = 0
    found: int = 0
    remaining: int = 0
    error: str | None = None
    log: list[str] = field(default_factory=list)


def _apply_lookup(out: pd.DataFrame, i, res: dict, cached: bool) -> None:
    tag = "Web (saved)" if cached else "Web"
    out.at[i, "web"] = res["business"]
    current = out.at[i, "suggested"]
    if res["category"] != "Other" and (current == "Other" or res["confidence"] > out.at[i, "confidence"]):
        out.at[i, "suggested"] = res["category"]
        out.at[i, "confidence"] = res["confidence"]
        out.at[i, "reason"] = f"{tag}: {res['business']}"
        out.at[i, "accept"] = res["confidence"] >= WEB_ACCEPT_CONFIDENCE
    else:
        out.at[i, "reason"] = f"{tag}: {res['business']} (no better category)"


def apply_cached(sugg: pd.DataFrame, repo) -> pd.DataFrame:
    """Apply earlier web lookups saved in the database (free, no API call)."""
    out = sugg.copy()
    if "web" not in out:
        out["web"] = ""
    cache = repo.get_lookups(out["merchant"].tolist())
    for i in out.index[needs_lookup(out)]:
        res = cache.get(out.at[i, "merchant"])
        if res:
            _apply_lookup(out, i, res, cached=True)
    return out


def web_lookup(client, sugg: pd.DataFrame, repo, limit: int = WEB_LOOKUPS_PER_RUN,
               progress=None) -> LookupRun:
    """Search the web for merchants the AI could not place, one merchant per request.

    Only the merchant description is sent. Results are cached per merchant so a
    merchant is never searched twice. Stops early (keeping results so far) if
    Groq reports an error such as a rate limit.
    """
    out = apply_cached(sugg, repo)
    run = LookupRun(table=out)
    cache = repo.get_lookups(out["merchant"].tolist())
    todo = [i for i in out.index[needs_lookup(out)] if out.at[i, "merchant"] not in cache]
    run.from_cache = int(sum(out.at[i, "merchant"] in cache for i in out.index[needs_lookup(sugg)]))
    cats = ", ".join(config.EXPENSE_CATEGORIES)
    for n, i in enumerate(todo[:limit]):
        desc = str(out.at[i, "description"])[:120]
        if progress:
            progress(n, min(len(todo), limit), desc)
        msgs = [{"role": "system", "content": SEARCH_SYSTEM.format(cats=cats)},
                {"role": "user", "content": desc}]
        try:
            raw = client.web_search(msgs)
        except AIError as exc:
            run.error = str(exc)
            break
        except Exception as exc:
            run.error = str(_translate_error(exc))
            break
        run.searched += 1
        res = parse_lookup(raw)
        if res is None:
            run.log.append(f"{desc}: no usable answer")
            res = {"business": "Not identified", "category": "Other", "confidence": 0.0}
        repo.save_lookup(out.at[i, "merchant"], res["business"], res["category"], res["confidence"])
        _apply_lookup(out, i, res, cached=False)
        if res["category"] != "Other":
            run.found += 1
        run.log.append(f"{desc} → {res['business']} ({res['category']}, {res['confidence']:.0%})")
    run.remaining = max(len(todo) - run.searched, 0)
    run.table = out
    return run
