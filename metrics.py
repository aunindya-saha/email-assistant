"""
metrics.py — three orthogonal metrics. Each returns MetricResult(score: float
in [0,1], detail: dict). Method spread is deliberate so they don't all hit the
same ceiling: M1 grounded judge, M2 rubric judge, M3 pure deterministic.
"""
from __future__ import annotations
import re, json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

LLM = Callable[..., str]  # (messages=, model=, temperature=, response_format=) -> str

@dataclass
class MetricResult:
    score: float                                    # 0.0-1.0, for aggregation
    detail: Dict[str, Any] = field(default_factory=dict)

def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def _extract_fields_regex(text: str) -> dict:
    """Field-by-field extraction for when the JSON is malformed or truncated."""
    result: dict = {}
    m = re.search(r'["\']?rating["\']?\s*[:\\"\s]+(\d)', text)
    if m:
        result["rating"] = int(m.group(1))
    m = re.search(r'["\']?detected_tone["\']?\s*[:\\"]+\s*\\?"?([^"\\,}\n]{2,80})', text)
    if m:
        result["detected_tone"] = m.group(1).strip().strip('\\"\'')
    m = re.search(r'fact_checks["\']?\s*:\s*(\[.*?\])', text, re.DOTALL)
    if m:
        try:
            result["fact_checks"] = json.loads(m.group(1))
        except json.JSONDecodeError:
            result["fact_checks"] = []
    else:
        result.setdefault("fact_checks", [])
    m = re.search(r'hallucinations["\']?\s*:\s*(\[.*?\])', text, re.DOTALL)
    if m:
        try:
            result["hallucinations"] = json.loads(m.group(1))
        except json.JSONDecodeError:
            result["hallucinations"] = []
    else:
        result.setdefault("hallucinations", [])
    return result


def _extract_json(text: str) -> dict:
    """Strip ``` fences, then try progressively looser parse strategies.

    gpt-oss-120b:free has two failure modes on the free tier:
      1. Over-escaped quotes (\\" instead of ") — fixed by the replace step.
      2. Truncated JSON (max_tokens hit mid-response, closing brace missing) —
         handled by field-by-field regex as a last resort.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    repairs = [text, text.replace('\\"', '"'), re.sub(r'\\+"', '"', text)]
    for candidate in repairs:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass

    # All JSON strategies exhausted — extract fields individually from the
    # most-repaired variant so over-escaped quotes don't break array parsing.
    best_text = re.sub(r'\\+"', '"', text)
    extracted = _extract_fields_regex(best_text)
    if extracted:
        print(f"  [warn] Used regex fallback on malformed judge response.")
        return extracted

    raise ValueError(f"Could not parse judge JSON from: {text[:200]!r}")

# --- M1: Factual Faithfulness (grounded LLM judge) ------------------------- #
FAITHFULNESS_SYSTEM = (
    "You are a strict factual-grounding judge for emails. You receive an email "
    "and a numbered list of KEY FACTS the email was required to convey. For each "
    "fact, decide whether the email conveys it (paraphrase is fine). Then list "
    "any fabricated concrete commitments the email makes that are NOT supported "
    "by the facts (invented dates, prices, names, numbers, guarantees) as short "
    "phrases — omit the list if none exist. Respond ONLY with valid JSON, no "
    "markdown, of the exact form:\n"
    '{"fact_checks":[{"index":1,"present":true}],"hallucinations":[]}')
HALLUCINATION_PENALTY = 0.10
MAX_HALLUCINATION_PENALTY = 0.30

def factual_faithfulness(email: str, facts: List[str], llm: LLM,
                         judge_model: str) -> MetricResult:
    if not facts:
        return MetricResult(1.0, {"note": "no facts supplied"})
    numbered = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user = f'EMAIL:\n"""\n{email}\n"""\n\nKEY FACTS:\n{numbered}'
    raw = llm(messages=[{"role": "system", "content": FAITHFULNESS_SYSTEM},
                        {"role": "user", "content": user}],
              model=judge_model, temperature=0.0, max_tokens=600,
              response_format={"type": "json_object"})
    print(f"    [M1 raw] {raw!r}")
    data = _extract_json(raw)
    checks = data.get("fact_checks", []) or []
    present = min(sum(1 for c in checks if c.get("present") is True), len(facts))
    recall = present / len(facts)
    hallucinations = data.get("hallucinations", []) or []
    penalty = min(len(hallucinations) * HALLUCINATION_PENALTY, MAX_HALLUCINATION_PENALTY)
    return MetricResult(_clamp(recall - penalty), {
        "recall": round(recall, 4), "facts_present": present,
        "facts_total": len(facts), "hallucinations": hallucinations,
        "penalty": round(penalty, 4), "judge_raw": data})

# --- M2: Tone Adherence (rubric LLM judge) --------------------------------- #
TONE_SYSTEM = (
    "You are a strict tone-evaluation judge for professional emails. You receive "
    "a TARGET TONE and an email. Identify the email's actual tone in 3-5 words, "
    "then rate how well it matches the target on this rubric:\n"
    "5 = perfectly embodies the target tone throughout\n"
    "4 = matches well, only minor lapses\n"
    "3 = partially matches, noticeable drift\n"
    "2 = largely mismatched\n"
    "1 = opposite tone or no discernible match\n"
    "Respond ONLY with valid JSON, no markdown, of the exact form:\n"
    '{"detected_tone":"formal and direct","rating":4}')

def tone_adherence(email: str, tone: str, llm: LLM, judge_model: str) -> MetricResult:
    user = f'TARGET TONE: {tone}\n\nEMAIL:\n"""\n{email}\n"""'
    raw = llm(messages=[{"role": "system", "content": TONE_SYSTEM},
                        {"role": "user", "content": user}],
              model=judge_model, temperature=0.0, max_tokens=200,
              response_format={"type": "json_object"})
    print(f"    [M2 raw] {raw!r}")
    data = _extract_json(raw)
    rating = max(1.0, min(5.0, float(data.get("rating", 1))))
    score = (rating - 1.0) / 4.0            # min-max: 1->0.0, 5->1.0
    return MetricResult(_clamp(score), {
        "rating_1_5": rating, "target_tone": tone,
        "detected_tone": data.get("detected_tone")})

# --- M3: Conciseness & Structure Guardrail (deterministic, no LLM) --------- #
SOFT_WORD_LIMIT = 150       # no verbosity penalty up to here
HARD_WORD_LIMIT = 300       # verbosity score hits 0.0 here
STRUCTURE_WEIGHT = 0.6
VERBOSITY_WEIGHT = 0.4
_SUBJECT_RE = re.compile(r"^\s*subject\s*:", re.IGNORECASE | re.MULTILINE)
_GREETING_RE = re.compile(
    r"^\s*(dear|hi|hello|hey|greetings|good\s+(morning|afternoon|evening))\b",
    re.IGNORECASE | re.MULTILINE)
_SIGNOFF_RE = re.compile(
    r"\b(best regards|kind regards|warm regards|regards|sincerely|best wishes|"
    r"with gratitude|respectfully|yours sincerely|yours|thank you|thanks|cheers|"
    r"best)\b[,!.]?\s*$", re.IGNORECASE | re.MULTILINE)

def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))

def conciseness_structure(email: str) -> MetricResult:
    lines = [ln for ln in email.splitlines() if ln.strip()]
    has_subject = bool(_SUBJECT_RE.search(email))
    has_greeting = bool(_GREETING_RE.search("\n".join(lines[:4])))
    has_signoff = bool(_SIGNOFF_RE.search("\n".join(lines[-5:])))
    structure_score = sum([has_subject, has_greeting, has_signoff]) / 3.0
    wc = _word_count(email)
    if wc <= SOFT_WORD_LIMIT:
        verbosity_score = 1.0
    else:
        over = (wc - SOFT_WORD_LIMIT) / (HARD_WORD_LIMIT - SOFT_WORD_LIMIT)
        verbosity_score = _clamp(1.0 - over)
    score = STRUCTURE_WEIGHT * structure_score + VERBOSITY_WEIGHT * verbosity_score
    return MetricResult(_clamp(score), {
        "has_subject": has_subject, "has_greeting": has_greeting,
        "has_signoff": has_signoff, "structure_score": round(structure_score, 4),
        "word_count": wc, "verbosity_score": round(verbosity_score, 4)})

METRIC_NAMES = ["factual_faithfulness", "tone_adherence", "conciseness_structure"]

# Embedded in the evaluation output so the report carries each metric's
# definition + logic alongside the raw scores (assessment requirement).
METRIC_DEFINITIONS = {
    "factual_faithfulness": {
        "focus": "Fact Recall + Hallucination control",
        "method": "Grounded LLM-as-a-judge (temperature 0)",
        "definition": (
            "Measures whether the email conveys EVERY supplied key fact, and "
            "penalises fabricated concrete commitments (invented dates, prices, "
            "names, numbers, guarantees) not supported by the facts."),
        "logic": (
            "recall = facts_present / facts_total. penalty = "
            f"min(num_hallucinations * {HALLUCINATION_PENALTY}, {MAX_HALLUCINATION_PENALTY}). "
            "score = clamp(recall - penalty) in [0,1]."),
        "range": "0.0 (no facts conveyed) -> 1.0 (all facts, no hallucinations)",
    },
    "tone_adherence": {
        "focus": "Tone Accuracy",
        "method": "Rubric LLM-as-a-judge (temperature 0)",
        "definition": (
            "Measures how well the email's actual tone matches the requested "
            "target tone (e.g. formal, urgent, empathetic)."),
        "logic": (
            "Judge identifies the email's actual tone (3-5 words), then rates "
            "the match 1-5. score = (rating - 1) / 4, min-max normalised to [0,1]."),
        "range": "0.0 (opposite/no match) -> 1.0 (perfectly embodies target tone)",
    },
    "conciseness_structure": {
        "focus": "Conciseness + Format Adherence",
        "method": "Deterministic Python (no LLM)",
        "definition": (
            "Measures email structure (subject, greeting, sign-off present) and "
            "conciseness (penalises verbosity beyond a professional length)."),
        "logic": (
            "structure_score = (has_subject + has_greeting + has_signoff) / 3. "
            f"verbosity_score = 1.0 up to {SOFT_WORD_LIMIT} words, decaying "
            f"linearly to 0.0 at {HARD_WORD_LIMIT} words. "
            f"score = {STRUCTURE_WEIGHT} * structure + {VERBOSITY_WEIGHT} * verbosity."),
        "range": "0.0 (no structure / very verbose) -> 1.0 (well-formed + concise)",
    },
}

def score_email(email: str, scenario: Dict[str, Any], llm: LLM,
                judge_model: str) -> Dict[str, MetricResult]:
    return {
        "factual_faithfulness": factual_faithfulness(email, scenario["facts"], llm, judge_model),
        "tone_adherence": tone_adherence(email, scenario["tone"], llm, judge_model),
        "conciseness_structure": conciseness_structure(email)}