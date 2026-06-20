"""
evaluate.py — Stage 2: load generated_emails.json, run calibration + judge
evaluation, and write the output files.

Run generate_emails.py first to produce generated_emails.json.

Usage:
    $env:LLM_BACKEND="live"
    python evaluate.py
"""
import os, csv, json, statistics
from pathlib import Path
from typing import Dict, List
from llm_client import complete
from metrics import score_email, MetricResult, METRIC_NAMES, METRIC_DEFINITIONS

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b:free")
MODEL_A = os.environ.get("MODEL_A", "openrouter/owl-alpha")
MODEL_B = os.environ.get("MODEL_B", "gemini-3.1-flash-lite")

HERE = Path(__file__).parent
EMAILS_PATH = HERE / "generated_emails.json"
OUT_JSON = HERE / "evaluation_results.json"
OUT_CSV = HERE / "scores_matrix.csv"
OUT_EMAILS_CSV = HERE / "emails_comparison.csv"


def _judge(**kwargs) -> str:
    return complete(**kwargs)


def _floats(scored: Dict[str, MetricResult]) -> Dict[str, float]:
    return {name: round(res.score, 4) for name, res in scored.items()}


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    agg = {}
    for m in METRIC_NAMES:
        vals = [r[m] for r in rows]
        agg[m] = {"mean": round(statistics.mean(vals), 4) if vals else 0.0,
                  "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                  "n": len(vals)}
    means = [agg[m]["mean"] for m in METRIC_NAMES]
    agg["overall"] = {"mean": round(statistics.mean(means), 4) if means else 0.0}
    return agg


def _row_str(sid, f):
    return f"  [{sid}] " + "  ".join(f"{m}={f[m]:.2f}" for m in METRIC_NAMES)


def main() -> None:
    if not EMAILS_PATH.exists():
        print(f"ERROR: {EMAILS_PATH.name} not found.")
        print("Run generate_emails.py first to produce it.")
        return

    backend = os.environ.get("LLM_BACKEND", "dummy")
    if backend == "dummy":
        print("DUMMY BACKEND — set LLM_BACKEND=live for real judge calls.\n")

    scenarios = json.loads(EMAILS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(scenarios)} scenarios from {EMAILS_PATH.name}.")
    print(f"Judge: {JUDGE_MODEL}\n")

    results = {
        "config": {"model_a": MODEL_A, "model_b": MODEL_B,
                   "judge_model": JUDGE_MODEL, "backend": backend},
        "metric_definitions": METRIC_DEFINITIONS,
        "calibration": {},
        "models": {},
    }

    # 1. Calibration on human reference emails (expect ~1.0)
    print("--- CALIBRATION (human reference emails; expect ~1.0) ---")
    calib_rows = []
    for sc in scenarios:
        print(f"  Scoring [{sc['id']}] human reference...")
        f = _floats(score_email(sc["human_reference_email"], sc, _judge, JUDGE_MODEL))
        calib_rows.append(f)
        print(_row_str(sc["id"], f))
    results["calibration"] = {"aggregate": aggregate(calib_rows), "raw": calib_rows}
    print("  means:", {m: results["calibration"]["aggregate"][m]["mean"] for m in METRIC_NAMES}, "\n")

    # 2. Evaluate each model's saved emails
    for label, email_key in [("model_a", "model_a_email"), ("model_b", "model_b_email")]:
        model_name = MODEL_A if label == "model_a" else MODEL_B
        print(f"--- EVALUATING {label} = {model_name} ---")
        rows, records = [], []
        for sc in scenarios:
            email = sc.get(email_key, "")
            if not email:
                print(f"  [{sc['id']}] MISSING email — skipping.")
                continue
            print(f"  Scoring [{sc['id']}]...")
            scored = score_email(email, sc, _judge, JUDGE_MODEL)
            f = _floats(scored)
            rows.append(f)
            records.append({
                "id": sc["id"], "intent": sc["intent"], "tone": sc["tone"],
                "facts": sc["facts"], "generated_email": email, "scores": f,
                "details": {m: scored[m].detail for m in METRIC_NAMES},
            })
            print(_row_str(sc["id"], f))
        results["models"][label] = {
            "model": model_name,
            "aggregate": aggregate(rows),
            "scenarios": records,
        }
        agg = results["models"][label]["aggregate"]
        print("  means:", {m: agg[m]["mean"] for m in METRIC_NAMES},
              "overall:", agg["overall"]["mean"], "\n")

    # 3. Export
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(results)
    _write_emails_csv(results)
    print(f"Wrote {OUT_JSON.name}, {OUT_CSV.name}, {OUT_EMAILS_CSV.name}.")
    _print_summary(results)


def _write_csv(results: Dict) -> None:
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "scenario_id", *METRIC_NAMES, "overall"])
        for label in ("model_a", "model_b"):
            for rec in results["models"][label]["scenarios"]:
                overall = round(sum(rec["scores"][m] for m in METRIC_NAMES) / len(METRIC_NAMES), 4)
                w.writerow([label, rec["id"], *[rec["scores"][m] for m in METRIC_NAMES], overall])
        for label in ("model_a", "model_b"):
            agg = results["models"][label]["aggregate"]
            w.writerow([f"{label}_MEAN", "-", *[agg[m]["mean"] for m in METRIC_NAMES], agg["overall"]["mean"]])
            w.writerow([f"{label}_STD", "-", *[agg[m]["std"] for m in METRIC_NAMES], "-"])


def _write_emails_csv(results: Dict) -> None:
    a = {r["id"]: r for r in results["models"]["model_a"]["scenarios"]}
    b = {r["id"]: r for r in results["models"]["model_b"]["scenarios"]}
    cols = ["scenario_id", "intent", "tone", "key_facts",
            "model_a_email", *[f"model_a_{m}" for m in METRIC_NAMES],
            "model_b_email", *[f"model_b_{m}" for m in METRIC_NAMES]]
    with OUT_EMAILS_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for sid in a:
            ra, rb = a[sid], b.get(sid, {})
            w.writerow([
                sid, ra["intent"], ra["tone"], " | ".join(ra["facts"]),
                ra["generated_email"], *[ra["scores"][m] for m in METRIC_NAMES],
                rb.get("generated_email", ""), *[rb.get("scores", {}).get(m, "") for m in METRIC_NAMES],
            ])


def _print_summary(results: Dict) -> None:
    print("\n=== SUMMARY (mean +/- std over scenarios) ===")
    for label in ("model_a", "model_b"):
        agg = results["models"][label]["aggregate"]
        print(f"{label} ({results['models'][label]['model']}):")
        for m in METRIC_NAMES:
            print(f"  {m:24s} {agg[m]['mean']:.3f} +/- {agg[m]['std']:.3f}")
        print(f"  {'OVERALL':24s} {agg['overall']['mean']:.3f}")


if __name__ == "__main__":
    main()
