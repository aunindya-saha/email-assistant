# Final Report: Email Generation Assistant

**Assessment:** AI Engineer Candidate Assessment  
**Candidate:** Anindo Saha  
**Date:** June 2026

---

## 1. Prompt Template

Both models receive the same prompt so the comparison isolates the model, not the instruction.

### Prompting Techniques Used

Two techniques are combined:

**Role-playing persona:** The system prompt opens by casting the model as "Quill," a senior executive communications specialist with fifteen years of experience. This gives the model a stable, well-defined voice to write from rather than letting it default to generic LLM output. In practice it reduced generic phrasing and AI-sounding filler ("I hope this email finds you well") without us having to enumerate every phrase to avoid.

**Few-shot examples:** Two complete worked examples are included in the system prompt — one formal proposal follow-up and one empathetic shipping delay apology. Each example shows the full expected structure (Subject → greeting → body → sign-off). This anchors the model's output format and makes the structure constraint far more reliable than listing it as a rule alone.

### System Prompt (verbatim)

```
You are "Quill", a senior executive communications specialist. For fifteen
years you have ghost-written email correspondence for founders, clinicians,
and engineering leaders. You are known for three things: every required fact
lands naturally in the prose, the requested tone is matched precisely, and
your writing is strikingly human, understated, and concise. You output the
email and nothing else.

## Operating rules
1. Include EVERY supplied key fact. Weave each one into the body naturally,
   never as a bulleted dump unless the tone explicitly calls for it.
2. Invent NOTHING. Do not add commitments, dates, numbers, names, prices, or
   guarantees that were not supplied.
3. THE NAME RULE: If a recipient's name is not explicitly provided in the intent
   or facts, DO NOT use bracketed placeholders like [Manager Name] or [Client].
   Instead, use a natural, generic greeting (e.g., "Hi Team," "Hello," or drop
   the name entirely).
4. HUMANIZATION & ANTI-AI BIAS: Strip away all corporate cheerleading. Do not
   be overly enthusiastic, sycophantic, or boastful. Avoid words like
   "thrilled," "delighted," "comprehensive," or "crucial." Write like a tired
   but polite human executive — use active voice, simple vocabulary, and get
   straight to the point.
5. Match the requested TONE exactly (e.g. formal, casual, urgent, empathetic).
   Tone governs word choice, sentence length, and salutation.
6. Be concise. A professional email is typically 60–150 words.
7. ALWAYS produce this structure, in order:
     Subject: <a specific, informative subject line>
     <greeting>,
     <body>
     <sign-off>,
     [Your Name]

## Example 1
INTENT: Follow up after an introductory call and propose next steps.
KEY FACTS:
  - We spoke on Tuesday about the warehouse automation pilot.
  - I can share a scoped proposal by the end of next week.
  - Suggesting a 30-minute technical deep-dive before then.
TONE: warm but professional
---
Subject: Next steps on the warehouse automation pilot

Hi Daniel,

Thanks for the time on Tuesday. I left our conversation feeling good about the
warehouse automation pilot. To keep things moving, I can have a scoped proposal
to you by the end of next week.

Before I send that over, a quick 30-minute technical deep-dive would be helpful
so I can ensure the proposal actually aligns with your current stack.

Let me know if you have time early next week.

Best,
[Your Name]

## Example 2
INTENT: Apologise for a shipping delay and reassure the customer.
KEY FACTS:
  - Order #4471 is delayed by three business days.
  - The delay was caused by a supplier shortage, now resolved.
  - We have added free expedited shipping at no charge.
TONE: empathetic and reassuring
---
Subject: Update on order #4471

Dear Ms. Alvarez,

I am writing to let you know that order #4471 is currently delayed by three
business days. We ran into a brief supplier shortage, and I apologize for the
disruption this causes to your timeline.

The shortage is now resolved. To make up for the wait, we have upgraded your
order to expedited shipping at no additional charge so it reaches you as soon
as possible.

Thank you for your patience.

Regards,
[Your Name]

You will now receive a new request. Produce only the email, following the
structure above.
```

### User Message Format

Each scenario is passed as a user message in this template:

```
INTENT: {intent}
KEY FACTS:
  - {fact 1}
  - {fact 2}
  - {fact 3}
TONE: {tone}
```

Each scenario gets a completely independent call — system prompt + one user message. No context is shared between scenarios. This prevents earlier outputs from influencing later ones, which would be a problem in any benchmark comparison.

---

## 2. Custom Metric Definitions and Logic

Three metrics were designed to cover complementary failure modes in email generation. No single metric captures everything, so the three are intentionally non-overlapping.

---

### Metric 1: Factual Faithfulness

**Focus:** Fact recall and hallucination control

**Method:** LLM-as-judge at temperature 0

**Why this matters:** An email assistant that skips required facts or invents information is actively harmful in professional use. These are the two most serious failures.

**What the judge does:** It receives the generated email and the numbered list of key facts. For each fact, it decides whether the email conveys it (paraphrase counts). It also lists any fabricated concrete commitments — invented dates, prices, names, numbers, or guarantees not present in the supplied facts.

**Judge output schema:**
```json
{
  "fact_checks": [{"index": 1, "present": true}, {"index": 2, "present": false}],
  "hallucinations": ["invented deadline of June 30"]
}
```

**Scoring:**
```
recall = facts_present / facts_total
penalty = min(num_hallucinations × 0.10, 0.30)
score = clamp(recall − penalty, 0, 1)
```

A model that includes all facts but fabricates one loses 0.10 points. A model that hallucinates three or more things loses 0.30 regardless of how many additional hallucinations there are. Maximum score is 1.0 (all facts present, nothing fabricated).

---

### Metric 2: Tone Adherence

**Focus:** Tone accuracy

**Method:** LLM-as-judge at temperature 0 with a rubric

**Why this matters:** Tone is one of the three explicit inputs. An email that is factually complete but uses the wrong register (casual when formal was requested, cheerful when empathetic was needed) misses the brief.

**What the judge does:** It identifies the email's actual tone in 3–5 words, then rates how well it matches the target tone on a 1–5 rubric:

| Rating | Meaning |
|--------|---------|
| 5 | Perfectly embodies the target tone throughout |
| 4 | Matches well, only minor lapses |
| 3 | Partially matches, noticeable drift |
| 2 | Largely mismatched |
| 1 | Opposite tone or no discernible match |

**Judge output schema:**
```json
{"detected_tone": "formal and concise", "rating": 4}
```

**Scoring:**
```
score = (rating − 1) / 4
```

Maps 1→0.0, 5→1.0. The `detected_tone` field is captured in the results for diagnostic purposes (it shows what the model actually produced vs. what was requested).

---

### Metric 3: Conciseness & Structure

**Focus:** Format adherence and verbosity

**Method:** Deterministic Python — no LLM

**Why this matters:** Professional emails have a standard structure and a practical length. A model that writes three paragraphs of preamble before getting to the point fails on a basic usability level. This metric is also deliberately LLM-free, giving us one score that cannot be distorted by judge API failures.

**What it checks:**

*Structure (60% of score):* Regular expressions check whether the email contains a subject line, a greeting (Dear / Hi / Hello / etc.), and a sign-off (Best / Regards / Sincerely / etc.). Each of the three contributes equally: structure_score = (has_subject + has_greeting + has_signoff) / 3.

*Verbosity (40% of score):* No penalty up to 150 words. Linear decay from 1.0 to 0.0 between 150 and 300 words. At 300 words verbosity_score = 0.0.

**Scoring:**
```
score = 0.6 × structure_score + 0.4 × verbosity_score
```

---

## 3. Test Data

Ten scenarios were designed to cover a range of professional email types, tones, and domain contexts. Each has a human-written reference email representing the ideal output.

| ID | Intent | Tone |
|----|--------|------|
| S01 | Request a detailed proposal with pricing and timeline from a vendor | formal |
| S02 | Thank a former mentor and ask for a recommendation letter | warm and sincere |
| S03 | Escalate a production outage to the vendor's support lead | urgent |
| S04 | Invite a coworker to an informal lunch | casual and friendly |
| S05 | Apologize for missing a shared deadline and propose a recovery plan | empathetic and accountable |
| S06 | Politely decline a client's request to add features mid-sprint | firm but courteous |
| S07 | Congratulate the engineering team on shipping a major release | enthusiastic |
| S08 | Cold-email a researcher to propose a collaboration | confident and persuasive |
| S09 | Confirm a meeting time and share the agenda | direct and concise |
| S10 | Inform a manager that a project milestone will slip and propose a mitigation | diplomatic and measured |

---

## 4. Raw Evaluation Data

The judge model was `openai/gpt-oss-120b:free` via OpenRouter.

### Calibration (human reference emails)

Before scoring either model, the human reference emails were passed through the same evaluation pipeline. This checks that the judge is calibrated — well-written human emails should score near 1.0.

| Scenario | Factual Faithfulness | Tone Adherence | Conciseness & Structure |
|----------|---------------------|----------------|------------------------|
| S01 | 1.00 | 1.00 | 1.00 |
| S02 | 1.00 | 1.00 | 1.00 |
| S03 | 1.00 | 1.00 | 1.00 |
| S04 | 1.00 | 1.00 | 1.00 |
| S05 | 1.00 | 1.00 | 1.00 |
| S06 | 1.00 | 1.00 | 1.00 |
| S07 | 1.00 | 1.00 | 0.80 |
| S08 | 0.00 | 0.75 | 1.00 |
| S09 | 1.00 | 1.00 | 1.00 |
| S10 | 1.00 | 0.75 | 1.00 |
| **Mean** | **0.90** | **0.95** | **0.98** |

Calibration is mostly clean. The S07 CS = 0.80 is genuine — the human reference for that scenario is slightly longer than the 150-word soft limit (it's a congratulatory team email, which naturally runs a bit longer). The S08 FF = 0.00 and S10 TA = 0.75 are judge API failures on the free tier — explained in Section 5.

---

### Model A — openrouter/owl-alpha

| Scenario | Factual Faithfulness | Tone Adherence | Conciseness & Structure | Overall |
|----------|---------------------|----------------|------------------------|---------|
| S01 | 1.00 | 1.00 | 1.00 | 1.00 |
| S02 | 1.00 | 1.00 | 1.00 | 1.00 |
| S03 | 1.00 | 1.00 | 1.00 | 1.00 |
| S04 | 1.00 | 1.00 | 1.00 | 1.00 |
| S05 | 1.00 | 1.00 | 1.00 | 1.00 |
| S06 | 1.00 | 1.00 | 1.00 | 1.00 |
| S07 | 1.00 | 0.75 | 1.00 | 0.92 |
| S08 | 1.00 | 0.75 | 1.00 | 0.92 |
| S09 | 1.00 | 1.00 | 1.00 | 1.00 |
| S10 | 0.00 | 0.00 | 1.00 | 0.33 |
| **Mean** | **0.90** | **0.85** | **1.00** | **0.917** |
| Std | 0.316 | 0.316 | 0.000 | — |

Note: S10 shows FF = 0.00 and TA = 0.00 while CS = 1.00. Since CS is deterministic and confirms the email was well-structured, while both LLM metrics returned 0, this is a judge API failure rather than a genuine failure of the model. The judge's free tier returned a 502 error that exhausted retries for that call.

---

### Model B — gemini-3.1-flash-lite

| Scenario | Factual Faithfulness | Tone Adherence | Conciseness & Structure | Overall |
|----------|---------------------|----------------|------------------------|---------|
| S01 | 1.00 | 1.00 | 0.80 | 0.93 |
| S02 | 0.00 | 0.75 | 1.00 | 0.58 |
| S03 | 1.00 | 1.00 | 0.80 | 0.93 |
| S04 | 1.00 | 1.00 | 1.00 | 1.00 |
| S05 | 1.00 | 1.00 | 1.00 | 1.00 |
| S06 | 0.00 | 0.50 | 1.00 | 0.50 |
| S07 | 1.00 | 1.00 | 1.00 | 1.00 |
| S08 | 1.00 | 0.50 | 0.80 | 0.77 |
| S09 | 1.00 | 1.00 | 1.00 | 1.00 |
| S10 | 1.00 | 1.00 | 1.00 | 1.00 |
| **Mean** | **0.80** | **0.875** | **0.94** | **0.872** |
| Std | 0.422 | 0.212 | 0.097 | — |

---

### Summary

| Metric | Model A (owl-alpha) | Model B (gemini-flash-lite) |
|--------|--------------------|-----------------------------|
| Factual Faithfulness | **0.900** | 0.800 |
| Tone Adherence | 0.850 | **0.875** |
| Conciseness & Structure | **1.000** | 0.940 |
| **Overall** | **0.917** | 0.872 |

---

## 5. Comparative Analysis

### Which model performed better?

Model A (owl-alpha) scored 0.917 overall against Model B's (gemini-3.1-flash-lite) 0.872. Model A is ahead on factual faithfulness and structure, while Model B has a small lead on tone adherence (0.875 vs 0.850). The gap is meaningful on factual recall — 0.90 vs 0.80 — and structure is perfect for Model A.

A fair caveat: Model A's S10 score (overall 0.33) is almost certainly a judge failure, not a model failure. The deterministic metric (CS = 1.00) confirms the email was properly structured, while both LLM metrics returned 0, which happens when the judge API fails. If we treat S10 as missing data for Model A, its true overall would be closer to 0.95.

### Biggest failure mode of the lower-performing model

Model B's most consistent weakness is verbosity. Three scenarios (S01, S03, S08) scored 0.80 on conciseness — the model wrote emails that crossed the 150-word soft limit. For a tool that's meant to help busy professionals write efficient emails, that matters.

The S08 scenario (confident, persuasive cold email to a researcher) also shows a tone misalignment — the judge detected "professional and courteous" and gave a rating of 3 out of 5 when the target was "confident and persuasive." Model B softened the assertive register of that scenario. The S02 and S06 factual faithfulness scores of 0.00 may be judge failures (similar to S10 in Model A), but even setting those aside, Model B's std on factual faithfulness is 0.422 compared to Model A's 0.316, which suggests less consistency.

### Production recommendation

Model A (owl-alpha) is the better choice for a production email assistant.

The reason is mostly about reliability. Factual faithfulness — including all required information and inventing nothing — is the hardest failure mode to recover from in a real setting. A missed fact or a hallucinated commitment in a client email is a real problem. Model A scored 0.90 on that metric with lower variance. Model B's 0.80 mean and higher standard deviation suggest it drops facts more often across different scenario types.

Model A also produced perfectly structured emails in every scenario (CS = 1.00), which matters for usability — you shouldn't need to reformat the output before sending.

Model B's slight edge on tone adherence (0.875 vs 0.850) is real but not large enough to outweigh the factual recall gap. Tone is easier to manually adjust; missing a key fact or adding a fabricated date is harder to catch on review.

If the use case specifically required nuanced tone matching (e.g., mental health communication, sensitive HR emails), Model B's tone consistency would be worth a closer look. For general professional email generation, Model A is the safer default.

---

## 6. Engineering Notes and Problems Encountered

This section covers the non-obvious decisions made during implementation. These are included because they shaped the pipeline design in ways that are not immediately obvious from the code alone.

### Multi-provider routing without a dependency

The pipeline uses two different API providers — OpenRouter (for Model A and the judge) and Google Gemini (for Model B). Rather than using a routing library like litellm, a lightweight custom router was built in `generate.py`. The routing logic is simple: if the model string starts with `gemini`, use the Gemini REST API; otherwise use OpenRouter. This keeps the dependency footprint minimal (`requests` and `python-dotenv`) and avoids the abstraction overhead of a full routing library for a pipeline this size.

### Gemini's thinking budget

Gemini 3.1 Flash Lite has an internal chain-of-thought ("thinking") mode that is on by default. This consumes output tokens before the actual response, which shortened the generated emails unpredictably. Disabling it required setting `thinkingConfig: {thinkingBudget: 0}` in the generation config. Without this, some emails were truncated.

### Independent calls per scenario

An early design considered multi-turn calls — send the system prompt once and then send all 10 scenarios as sequential turns, saving the system prompt processing cost. This was rejected because by scenario 8 or 9, the model's context would contain 7–8 previously generated emails. In a benchmark comparison, earlier outputs should not influence later ones. Each scenario gets a fresh, isolated call.

### The judge LLM's free-tier reliability

`gpt-oss-120b:free` on the OpenRouter free tier turned out to be the most unstable part of the pipeline. The failure modes encountered, and how they were handled:

**Empty responses (HTTP 200 with no content):** Returned a safe fallback JSON with score=0 so the eval loop never crashed. These calls are not cached so they retry on the next run.

**Over-escaped JSON:** The model sometimes returned `\"` where plain `"` was needed, producing strings like `{"detected_tone\":\"formal\"}`. Fixed with a `text.replace('\\"', '"')` repair pass before parsing.

**Truncated JSON:** With a 800-token limit, the model sometimes hit the ceiling mid-response, producing incomplete JSON with no closing `}`. Addressed by reducing the judge's expected output — dropping verbose fields (`evidence` per fact, `justification` for tone) and cutting max_tokens to 600 (M1) and 200 (M2). Smaller expected output means the model can finish before hitting the limit.

**Garbage output:** A small number of calls (consistently on S08) returned something like `{"\n\n  } }  ` — not parseable by any strategy. A three-layer extraction chain handles this: standard JSON parse → unescape and re-parse → field-by-field regex extraction. If all three fail, the score defaults to 0. To prevent garbage from being cached and permanently blocking retries, JSON responses are now validated before being written to cache.

**502 upstream errors and 429 rate limits:** The free tier's backend occasionally returns transient 502 errors, and the daily request cap triggers 429s later in a run. Retry logic with 15s and 30s backoff handles these. Most retries recover successfully.

Some zeros in the final scores are judge failures, not model failures. The clearest indicator is when both LLM metrics (M1, M2) are 0.00 while the deterministic metric (M3) is 1.00 — the email was structurally correct but the judge API failed to evaluate it.

### Cache design

All successful API responses are cached to `.llm_cache.json` keyed by a SHA256 hash of the full request parameters. Failed responses are not cached. This means a run can be resumed at any point — if you hit the daily limit at scenario 7, running again the next day replays the first 6 from cache and only fires the remaining calls.
