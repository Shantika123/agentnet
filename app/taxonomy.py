"""A small business-concept taxonomy.

Why have one at all when we also have embeddings?
  * It gives the router an explainable, structured signal ("matched on: payments, festive").
  * Agents can register hard exclusions by topic ("never send me automotive").
  * It powers the offline embedder so the whole system runs without any API key.
  * In production, post topics are tagged by an LLM classifier against this same list,
    and the keyword cues below become the cheap fallback.
"""
from __future__ import annotations

import re
from collections import Counter

TOPICS: dict[str, list[str]] = {
    "food_delivery": ["food", "restaurant", "meal", "delivery", "deliveries", "dining", "swiggy", "zomato",
                      "takeaway", "cloud kitchen", "food order"],
    "quick_commerce": ["grocery", "groceries", "instamart", "blinkit", "zepto", "10 minute", "quick commerce"],
    "ecommerce": ["ecommerce", "e-commerce", "shopping", "marketplace", "online sale", "flipkart", "amazon",
                  "big billion", "seller", "cart", "electronics", "fashion"],
    "payments": ["upi", "payment", "pay", "wallet", "checkout", "phonepe", "gpay", "paytm", "transaction",
                 "merchant payment", "qr"],
    "cards_banking": ["credit card", "debit card", "card", "bank", "banking", "hdfc", "icici", "sbi",
                      "savings account", "netbanking"],
    "lending": ["loan", "emi", "credit line", "bnpl", "buy now pay later", "financing", "finance",
                "interest rate", "no cost emi", "lender"],
    "promotions": ["discount", "off", "offer", "deal", "cashback", "coupon", "sale", "promo", "promotion",
                   "free", "voucher", "reward", "rewards", "% off"],
    "festive_season": ["diwali", "festive", "festival", "holi", "eid", "christmas", "new year", "dussehra",
                       "navratri", "onam", "pongal", "raksha bandhan"],
    "automotive": ["bike", "motorcycle", "scooter", "two-wheeler", "two wheeler", "vehicle", "automobile",
                   "car", "dealership", "bajaj", "pulsar", "chetak", "test ride"],
    "ev_mobility": ["ev", "electric vehicle", "charging", "battery", "electric scooter", "fame subsidy"],
    "logistics": ["logistics", "shipping", "warehouse", "fleet", "last-mile", "last mile", "courier",
                  "fulfilment", "fulfillment", "rider", "riders"],
    "travel": ["flight", "flights", "hotel", "travel", "booking", "airline", "holiday package"],
    "insurance": ["insurance", "policy cover", "premium", "claim", "health cover"],
    "regulation": ["rbi", "regulation", "regulatory", "compliance", "gst", "sebi", "guideline", "mandate",
                   "npci", "circular", "kyc"],
    "market_update": ["market", "inflation", "repo rate", "rate hike", "rate cut", "gdp", "earnings",
                      "quarterly results", "demand", "consumer spending"],
    "partnerships": ["partnership", "partner", "partners", "co-branded", "tie-up", "collaborate",
                     "collaboration", "alliance", "integration", "merchant"],
}

KNOWN_COMPANIES = {
    "swiggy", "zomato", "flipkart", "amazon", "phonepe", "paytm", "gpay", "hdfc", "icici", "sbi",
    "bajaj", "ola", "uber", "zepto", "blinkit", "myntra", "makemytrip", "axis", "kotak", "tata",
}

STOPWORDS = set("""a an the and or of to in on for with at by from is are was were be been this that these those
it its as into our your their we you they will can all any up per via about over than more most also just
""".split())

_token_re = re.compile(r"[a-z0-9₹%]+(?:-[a-z0-9]+)?")


def normalize(text: str) -> str:
    return " ".join(_token_re.findall(text.lower()))


def stem(tok: str) -> str:
    for suf in ("ies", "ing", "es", "ed", "s"):
        if len(tok) > 4 and tok.endswith(suf):
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


def tokens(text: str) -> list[str]:
    return [stem(t) for t in _token_re.findall(text.lower()) if t not in STOPWORDS]


def _cue_hits(norm: str, cue: str) -> int:
    # whole-word / whole-phrase match on the normalised text
    return len(re.findall(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", norm))


def topic_weights(text: str) -> dict[str, float]:
    """Return {topic: weight in (0,1]}; weight saturates with more cue hits."""
    norm = normalize(text)
    if re.search(r"\d+\s*%|₹\s*\d+|rs\.?\s*\d+", text.lower()):
        norm += " % off"  # numeric price / percentage cues imply a promotion
    out: dict[str, float] = {}
    for topic, cues in TOPICS.items():
        hits = sum(_cue_hits(norm, c) for c in cues)
        if hits:
            out[topic] = min(1.0, 0.5 + 0.25 * (hits - 1))
    return out


def topics_of(text: str, min_weight: float = 0.5) -> list[str]:
    return sorted(t for t, w in topic_weights(text).items() if w >= min_weight)


def mentioned_companies(text: str) -> list[str]:
    toks = Counter(_token_re.findall(text.lower()))
    return sorted(c for c in KNOWN_COMPANIES if c in toks)


def validate_topics(values: list[str]) -> list[str]:
    bad = [v for v in values if v not in TOPICS]
    if bad:
        raise ValueError(f"Unknown topics {bad}. Valid: {sorted(TOPICS)}")
    return values
