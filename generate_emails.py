"""
generate_emails.py — Stage 1: generate emails for all scenarios independently,
print them to terminal, and save to generated_emails.json.

Each scenario gets a fresh [system + user] call — fully isolated, no context
bleed between scenarios. This is the correct approach for a benchmark where
each scenario should be evaluated on its own merits.

Run this first. Once you're happy with the outputs, run evaluate.py.

Usage:
    $env:LLM_BACKEND="live"
    python generate_emails.py
"""
import os, json
from pathlib import Path
from llm_client import complete
from prompt_template import build_messages

MODEL_A = os.environ.get("MODEL_A", "openrouter/owl-alpha")
MODEL_B = os.environ.get("MODEL_B", "gemini-3.1-flash-lite")
GEN_TEMPERATURE = float(os.environ.get("GEN_TEMPERATURE", "0.5"))

HERE = Path(__file__).parent
SCENARIOS_PATH = HERE / "scenarios.json"
OUT_PATH = HERE / "generated_emails.json"


def generate_email(scenario: dict, model: str) -> str:
    msgs = build_messages(scenario["intent"], scenario["facts"], scenario["tone"])
    return complete(messages=msgs, model=model,
                    temperature=GEN_TEMPERATURE, max_tokens=800).strip()


def main() -> None:
    backend = os.environ.get("LLM_BACKEND", "dummy")
    if backend == "dummy":
        print("DUMMY BACKEND — set LLM_BACKEND=live for real API calls.\n")

    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(scenarios)} scenarios.")
    print(f"Model A : {MODEL_A}")
    print(f"Model B : {MODEL_B}")
    print("Each scenario is an independent call — no context shared between them.\n")

    results = []
    for sc in scenarios:
        results.append({
            "id": sc["id"],
            "intent": sc["intent"],
            "tone": sc["tone"],
            "facts": sc["facts"],
            "human_reference_email": sc["human_reference_email"],
            "model_a_email": "",
            "model_b_email": "",
        })

    # --- Model A ---
    print("=" * 70)
    print(f"GENERATING: Model A = {MODEL_A}")
    print("=" * 70 + "\n")
    for i, sc in enumerate(scenarios):
        email = generate_email(sc, MODEL_A)
        results[i]["model_a_email"] = email
        print(f"--- [{sc['id']}] {sc['intent'][:60]} ---")
        print(f"Tone: {sc['tone']}")
        print(email)
        print()

    # --- Model B ---
    print("=" * 70)
    print(f"GENERATING: Model B = {MODEL_B}")
    print("=" * 70 + "\n")
    for i, sc in enumerate(scenarios):
        email = generate_email(sc, MODEL_B)
        results[i]["model_b_email"] = email
        print(f"--- [{sc['id']}] {sc['intent'][:60]} ---")
        print(f"Tone: {sc['tone']}")
        print(email)
        print()

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"Saved all emails to {OUT_PATH.name}")


if __name__ == "__main__":
    main()
