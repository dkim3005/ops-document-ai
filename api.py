"""
Ops Document AI — document extraction & SOP assistant for Investment Operations.
FastAPI on port 16001.

Two capabilities:
  1. Trade-confirmation extraction — pulls structured fields out of free-text
     broker confirmations with a per-field confidence score.
  2. SOP assistant — a TF-IDF retrieval engine over an operations procedure
     knowledge base, implemented in pure Python (no model download).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Ops Document AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Sample trade confirmations ────────────────────────────────────────────────

SAMPLES = [
    {
        "id": "TC-1",
        "label": "Equity buy — RBC Capital Markets",
        "text": (
            "TRADE CONFIRMATION\n"
            "Broker: RBC Capital Markets\n"
            "Account: GLOBAL-EQUITY (MND-200)\n"
            "Trade Date: 2026-05-14\n"
            "Settlement Date: 2026-05-16\n"
            "We confirm the following transaction:\n"
            "BUY 12,000 shares of Apple Inc (AAPL)\n"
            "Price: USD 185.40 per share\n"
            "Gross Amount: USD 2,224,800.00\n"
            "Commission: USD 1,112.40\n"
            "Net Amount: USD 2,225,912.40\n"
            "Settlement Currency: USD"
        ),
    },
    {
        "id": "TC-2",
        "label": "Equity sell — TD Securities",
        "text": (
            "TRADE CONFIRMATION\n"
            "Broker: TD Securities\n"
            "Account: PENSION-CORE (MND-100)\n"
            "Trade Date: 2026-05-13\n"
            "Settlement Date: 2026-05-15\n"
            "SELL 8,500 shares of Enbridge Inc (ENB)\n"
            "Price: CAD 49.30 per share\n"
            "Gross Amount: CAD 419,050.00\n"
            "Commission: CAD 209.53\n"
            "Net Amount: CAD 418,840.47\n"
            "Settlement Currency: CAD"
        ),
    },
    {
        "id": "TC-3",
        "label": "Bond buy — BMO Capital Markets",
        "text": (
            "TRADE CONFIRMATION\n"
            "Broker: BMO Capital Markets\n"
            "Account: FIXED-INCOME-A (MND-300)\n"
            "Trade Date: 2026-05-12\n"
            "Settlement Date: 2026-05-13\n"
            "BUY 5,000,000 shares of Ontario 3.10% 2034 (ONT-34)\n"
            "Price: CAD 96.85 per share\n"
            "Gross Amount: CAD 4,842,500.00\n"
            "Commission: CAD 0.00\n"
            "Net Amount: CAD 4,842,500.00\n"
            "Settlement Currency: CAD"
        ),
    },
]

# ── SOP knowledge base ────────────────────────────────────────────────────────

SOPS = [
    {"id": "SOP-01", "title": "Trade Settlement Fails",
     "content": "When a trade fails to settle on the contractual settlement "
                "date, Operations identifies the fail reason — insufficient "
                "securities, insufficient cash, or a standing settlement "
                "instruction mismatch. Contact the custodian and counterparty "
                "within one business day. Failed trades above CAD 1,000,000 are "
                "escalated to the Operations Manager. Track every fail in the "
                "daily fails log until it is resolved."},
    {"id": "SOP-02", "title": "Daily NAV Reconciliation",
     "content": "The internal net asset value is reconciled against the "
                "custodian-reported NAV every business day. Differences within "
                "one basis point are auto-cleared. Larger differences require "
                "investigation of pricing, accruals, and unposted transactions "
                "before sign-off. NAV reconciliation must be completed before "
                "10:00 ET."},
    {"id": "SOP-03", "title": "Corporate Actions Processing",
     "content": "Mandatory corporate actions such as dividends, stock splits, "
                "and mergers are applied on the ex-date from custodian and "
                "vendor feeds. Voluntary actions require an election before the "
                "broker deadline. All entitlements are reconciled against the "
                "position record on pay-date."},
    {"id": "SOP-04", "title": "Cash Management and Sweeps",
     "content": "Cash sweeps run at end of day. Operations confirms projected "
                "cash against custodian balances, posts income accruals and "
                "management fees, and ensures no account is overdrawn. "
                "Uninvested cash above the threshold is swept to the money "
                "market pool."},
    {"id": "SOP-05", "title": "Pricing Exception Handling",
     "content": "Securities flagged as stale, missing, or outside the tolerance "
                "band are reviewed against an alternate vendor source. A price "
                "override requires Operations Manager approval and is "
                "documented with the source and rationale. Overrides are "
                "reverted once a clean vendor price is received."},
    {"id": "SOP-06", "title": "Month-End Close",
     "content": "Month-end close produces the management and client report "
                "package after final pricing. The checklist covers final NAV, "
                "performance, fee accrual, and reconciliation sign-off. All "
                "breaks must be cleared or explained before the close is "
                "certified."},
    {"id": "SOP-07", "title": "Wire Transfer Authorization",
     "content": "Outgoing wires require dual authorization — a preparer and an "
                "approver who must be different people. Wire instructions are "
                "verified against the standing settlement instructions on file. "
                "Wires above CAD 5,000,000 require a second-level approval."},
    {"id": "SOP-08", "title": "New Account Onboarding",
     "content": "Onboarding a new mandate sets up the account in the book of "
                "record, registers standing settlement instructions, configures "
                "the data feeds, and runs a parallel reconciliation before "
                "go-live. The account is not activated until a clean "
                "reconciliation is achieved."},
]

# ── TF-IDF retrieval (pure Python) ────────────────────────────────────────────

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "to", "of", "and", "in", "on", "for",
         "with", "as", "by", "at", "be", "or", "from", "that", "this", "it",
         "do", "i", "how", "what", "when", "which", "we", "must"}


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def _build_idf(docs: list[list[str]]) -> dict[str, float]:
    df: Counter = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    n = len(docs)
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def _vec(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf = Counter(tokens)
    total = len(tokens) or 1
    return {t: (c / total) * idf.get(t, 0.0) for t, c in tf.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    common = set(a) & set(b)
    num = sum(a[t] * b[t] for t in common)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


_SOP_TOKENS = [_tokens(s["title"] + " " + s["content"]) for s in SOPS]
_IDF = _build_idf(_SOP_TOKENS)
_SOP_VECS = [_vec(t, _IDF) for t in _SOP_TOKENS]


def search_sops(question: str, top_k: int = 3) -> list[dict]:
    qvec = _vec(_tokens(question), _IDF)
    scored = []
    for sop, vec in zip(SOPS, _SOP_VECS):
        scored.append((_cosine(qvec, vec), sop))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for score, sop in scored[:top_k]:
        out.append({
            "id": sop["id"],
            "title": sop["title"],
            "content": sop["content"],
            "relevance": round(score, 4),
        })
    return out


# ── Trade-confirmation extraction ─────────────────────────────────────────────

def extract_fields(text: str) -> dict:
    fields: list[dict] = []

    def add(name, value, confidence):
        fields.append({"field": name, "value": value,
                        "confidence": round(confidence, 2)})

    def grab(name, pattern, conf, group=1, flags=re.I):
        m = re.search(pattern, text, flags)
        if m:
            add(name, m.group(group).strip(), conf)
            return m
        return None

    grab("Broker / Counterparty", r"Broker[:\s]+(.+)", 0.97)
    grab("Account", r"Account[:\s]+(.+)", 0.96)
    grab("Trade Date", r"Trade Date[:\s]+(\d{4}-\d{2}-\d{2})", 0.99)
    grab("Settlement Date", r"Settlement Date[:\s]+(\d{4}-\d{2}-\d{2})", 0.99)

    m = re.search(r"\b(BUY|SELL)\s+([\d,]+)\s+shares of\s+(.+?)\s*\(([A-Z0-9.\-]+)\)",
                  text, re.I)
    if m:
        add("Side", m.group(1).upper(), 0.99)
        add("Quantity", m.group(2).replace(",", ""), 0.98)
        add("Security", m.group(3).strip(), 0.95)
        add("Identifier", m.group(4), 0.97)

    grab("Price", r"Price[:\s]+(?:USD|CAD)?\s*([\d,]+\.\d{2})", 0.96)
    grab("Gross Amount", r"Gross Amount[:\s]+(?:USD|CAD)?\s*([\d,]+\.\d{2})", 0.97)
    grab("Commission", r"Commission[:\s]+(?:USD|CAD)?\s*([\d,]+\.\d{2})", 0.95)
    grab("Net Amount", r"Net Amount[:\s]+(?:USD|CAD)?\s*([\d,]+\.\d{2})", 0.97)
    grab("Settlement Currency", r"Settlement Currency[:\s]+([A-Z]{3})", 0.98)

    expected = 13
    found = len(fields)
    avg_conf = round(sum(f["confidence"] for f in fields) / found, 3) if found else 0.0

    # cross-check: gross ≈ qty × price
    checks = []
    vals = {f["field"]: f["value"] for f in fields}
    try:
        if {"Quantity", "Price", "Gross Amount"} <= vals.keys():
            q = float(vals["Quantity"])
            p = float(vals["Price"].replace(",", ""))
            g = float(vals["Gross Amount"].replace(",", ""))
            ok = abs(q * p - g) < max(1.0, g * 0.001)
            checks.append({
                "name": "Gross = Quantity × Price",
                "passed": ok,
                "detail": f"{q:,.0f} × {p:,.2f} = {q * p:,.2f} vs {g:,.2f}",
            })
    except (ValueError, KeyError):
        pass

    return {
        "fields": fields,
        "summary": {
            "fields_extracted": found,
            "fields_expected": expected,
            "completeness": round(found / expected, 3),
            "avg_confidence": avg_conf,
        },
        "validations": checks,
    }


# ── Request models ────────────────────────────────────────────────────────────

class ExtractRequest(BaseModel):
    text: str


class AskRequest(BaseModel):
    question: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "ops-document-ai"}


@app.get("/api/samples")
def get_samples():
    return SAMPLES


@app.get("/api/sops")
def get_sops():
    return [{"id": s["id"], "title": s["title"]} for s in SOPS]


@app.post("/api/extract")
def post_extract(req: ExtractRequest):
    return extract_fields(req.text)


@app.post("/api/ask")
def post_ask(req: AskRequest):
    results = search_sops(req.question)
    return {"question": req.question, "results": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=16001, reload=False)
