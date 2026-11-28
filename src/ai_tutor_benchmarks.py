"""
ai_tutor_benchmarks.py
======================
Measured evidence for the project report. Nothing here needs an API; everything runs on the same engine.

  run_eval_benchmark(engine)     automatic marking vs HUMAN marks (agreement, error, ranking correlation)
  run_adaptivity_check(engine)   simulated learners: does difficulty go down for a struggling one and up for a strong one?
  run_mcq_gate_check()           the MCQ validator on known-bad and known-good option sets
  run_all(engine)                all three + a printable summary

GRADED_SET is a SEED set: 20 question/reference/student-answer triples with a human mark (0, 0.5 or 1)
written in advance of seeing the system's scores. Replace or extend it with your own marked answers
(same tuple layout) -- 50-100 items makes the numbers publishable.
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Tuple

import ai_tutor_inference as ati

# (question, reference answer, student answer, human mark: 1 = correct, 0.5 = partial, 0 = wrong)
GRADED_SET: List[Tuple[str, str, str, float]] = [
    ("What is the bisection method?",
     "The bisection method finds a root of a continuous function by repeatedly halving an interval [a, b] where f(a) and f(b) have opposite signs and keeping the half that contains the sign change.",
     "It repeatedly halves an interval where the function changes sign and keeps the half that contains the root.", 1),
    ("What is the bisection method?",
     "The bisection method finds a root of a continuous function by repeatedly halving an interval [a, b] where f(a) and f(b) have opposite signs and keeping the half that contains the sign change.",
     "It is a way of finding roots.", 0.5),
    ("What is the bisection method?",
     "The bisection method finds a root of a continuous function by repeatedly halving an interval [a, b] where f(a) and f(b) have opposite signs and keeping the half that contains the sign change.",
     "It is a method for computing integrals using parabolas.", 0),
    ("Why must f be continuous for bisection to work?",
     "Continuity together with a sign change guarantees by the Intermediate Value Theorem that a root exists inside the interval; without continuity the function could jump over zero.",
     "If the function is continuous and the signs at the ends differ it must cross zero somewhere between, so a root exists. A jump could skip zero.", 1),
    ("Why must f be continuous for bisection to work?",
     "Continuity together with a sign change guarantees by the Intermediate Value Theorem that a root exists inside the interval; without continuity the function could jump over zero.",
     "Because the method needs the function to be smooth.", 0.5),
    ("Why must f be continuous for bisection to work?",
     "Continuity together with a sign change guarantees by the Intermediate Value Theorem that a root exists inside the interval; without continuity the function could jump over zero.",
     "I do not know.", 0),
    ("Compare Newton-Raphson with bisection.",
     "Newton-Raphson uses the derivative and converges quadratically near a simple root but needs a good initial guess and can diverge. Bisection needs no derivative, always converges for a sign-change interval, but is slow (linear).",
     "Newton uses the derivative and is faster, quadratic, but may diverge if the guess is bad. Bisection always converges but is slow.", 1),
    ("Compare Newton-Raphson with bisection.",
     "Newton-Raphson uses the derivative and converges quadratically near a simple root but needs a good initial guess and can diverge. Bisection needs no derivative, always converges for a sign-change interval, but is slow (linear).",
     "Both are used for finding roots.", 0.5),
    ("Compare Newton-Raphson with bisection.",
     "Newton-Raphson uses the derivative and converges quadratically near a simple root but needs a good initial guess and can diverge. Bisection needs no derivative, always converges for a sign-change interval, but is slow (linear).",
     "Newton-Raphson is a method for solving linear systems by elimination.", 0),
    ("What is the first midpoint of bisection for f(x) = x^3 - x - 1 on [1, 2]?",
     "The midpoint is c = (1 + 2) / 2 = 1.5.", "c = (1+2)/2 = 1.5", 1),
    ("What is the first midpoint of bisection for f(x) = x^3 - x - 1 on [1, 2]?",
     "The midpoint is c = (1 + 2) / 2 = 1.5.", "The midpoint is 2.5", 0),
    ("What is the first midpoint of bisection for f(x) = x^3 - x - 1 on [1, 2]?",
     "The midpoint is c = (1 + 2) / 2 = 1.5.", "You take the middle of the interval.", 0.5),
    ("How many bisection steps are needed to reduce an interval of length 1 to below 0.001?",
     "Need (1/2)^n < 0.001, so n > log2(1000) = 9.97, hence n = 10 steps.", "n must exceed log2(1000) which is about 9.97, so 10 steps.", 1),
    ("How many bisection steps are needed to reduce an interval of length 1 to below 0.001?",
     "Need (1/2)^n < 0.001, so n > log2(1000) = 9.97, hence n = 10 steps.", "About 100 steps.", 0),
    ("State Simpson's rule.",
     "Simpson's rule approximates an integral with parabolas through three points: (h/3)[f0 + 4 f1 + 2 f2 + 4 f3 + ... + fn] for an even number of subintervals.",
     "It integrates by fitting parabolas, with weights 1, 4, 2, 4, ..., 1 times h/3, and needs an even number of intervals.", 1),
    ("State Simpson's rule.",
     "Simpson's rule approximates an integral with parabolas through three points: (h/3)[f0 + 4 f1 + 2 f2 + 4 f3 + ... + fn] for an even number of subintervals.",
     "It approximates an integral using several points.", 0.5),
    ("State Simpson's rule.",
     "Simpson's rule approximates an integral with parabolas through three points: (h/3)[f0 + 4 f1 + 2 f2 + 4 f3 + ... + fn] for an even number of subintervals.",
     "It is used to find roots of equations by halving intervals.", 0),
    ("What does partial pivoting do in Gaussian elimination?",
     "Partial pivoting swaps rows so that the largest available pivot element is used, which reduces round-off error and avoids dividing by zero.",
     "It swaps rows to use the largest pivot, which reduces rounding error and avoids zero pivots.", 1),
    ("What does partial pivoting do in Gaussian elimination?",
     "Partial pivoting swaps rows so that the largest available pivot element is used, which reduces round-off error and avoids dividing by zero.",
     "It swaps rows.", 0.5),
]


def _spearman(a: List[float], b: List[float]) -> float:
    try:
        from scipy.stats import spearmanr
        r = spearmanr(a, b).correlation
        return float(r) if r == r else 0.0
    except Exception:
        return 0.0


def _bucket(score: float) -> float:
    """Map a 0-1 system score to the human scale 0 / 0.5 / 1 using the engine's own thresholds."""
    if score >= ati.CFG["correct_threshold"]:
        return 1.0
    if score >= ati.CFG["partial_threshold"]:
        return 0.5
    return 0.0


def run_eval_benchmark(engine, graded=None, verbose: bool = False) -> Dict[str, Any]:
    graded = graded or GRADED_SET
    rows = []
    for q_text, ref, ans, human in graded:
        engine.reset_session()
        q = ati.Question(qtype="open", text=q_text, correct_answer=ref, topic="bench", difficulty="medium")
        r = engine.evaluate(q, ans)
        rows.append({"question": q_text, "answer": ans, "human": human, "system": r.combined, "verdict": r.verdict,
                     "bucket": _bucket(r.combined), "semantic": r.semantic_score, "keyword": r.keyword_score,
                     "confidence": r.confidence})
    n = len(rows)
    hum = [r["human"] for r in rows]; sysb = [r["bucket"] for r in rows]; sc = [r["system"] for r in rows]
    exact = sum(1 for h, s in zip(hum, sysb) if h == s) / n
    within = sum(1 for h, s in zip(hum, sysb) if abs(h - s) <= 0.5) / n
    mae = statistics.mean(abs(h - s) for h, s in zip(hum, sc))
    big_err = [r for r in rows if abs(r["human"] - r["bucket"]) >= 1.0]       # correct marked wrong or the reverse
    by_class = {}
    for cls in (1, 0.5, 0):
        sub = [r for r in rows if r["human"] == cls]
        by_class[str(cls)] = {"n": len(sub), "mean_system_score": round(statistics.mean(r["system"] for r in sub), 3) if sub else None,
                              "agree": round(sum(1 for r in sub if r["bucket"] == cls) / len(sub), 3) if sub else None}
    out = {"n": n, "exact_agreement": round(exact, 3), "within_one_band": round(within, 3),
           "mean_abs_error": round(mae, 3), "spearman": round(_spearman(hum, sc), 3),
           "serious_disagreements": len(big_err), "by_human_mark": by_class,
           "judge": "base model + lexical" if ati.CFG["judge_with_base"] and engine.model is not None else "lexical only (no LLM judge)",
           "rows": rows if verbose else None}
    out["worst"] = [{"q": r["question"][:60], "answer": r["answer"][:60], "human": r["human"], "system": round(r["system"], 2)}
                    for r in sorted(rows, key=lambda r: -abs(r["human"] - r["system"]))[:4]]
    return out


def _simulate(engine, answers: List[float], topic="T") -> List[str]:
    """Feed a sequence of scores (0-1) into the real tracker and return the difficulty chosen BEFORE each next question."""
    engine.reset_session()
    levels = []
    for sc in answers:
        levels.append(engine.mastery.effective_difficulty(topic))
        engine.mastery.record(topic, sc, sc >= ati.CFG["correct_threshold"], difficulty=levels[-1])
    levels.append(engine.mastery.effective_difficulty(topic))
    return levels


def run_adaptivity_check(engine) -> Dict[str, Any]:
    order = {"easy": 0, "medium": 1, "hard": 2}
    struggling = _simulate(engine, [0.2, 0.1, 0.25, 0.15, 0.2, 0.1])
    strong = _simulate(engine, [0.95, 0.9, 0.92, 0.95, 0.9, 0.97])
    recovering = _simulate(engine, [0.1, 0.15, 0.1, 0.9, 0.95, 0.92, 0.95])
    # one topic strong, a second weak: the weak topic must stay easy even when overall trend is high
    engine.reset_session()
    for _ in range(4):
        engine.mastery.record("Good", 0.95, True)
    for _ in range(3):
        engine.mastery.record("Bad", 0.1, False)
    mixed = {"Good": engine.mastery.effective_difficulty("Good"), "Bad": engine.mastery.effective_difficulty("Bad")}
    checks = {
        "struggling learner is never given 'hard'": "hard" not in struggling,
        "struggling learner ends on 'easy'": struggling[-1] == "easy",
        "strong learner ends on 'hard'": strong[-1] == "hard",
        "strong learner is never pushed down to 'easy'": "easy" not in strong[1:],
        "recovering learner moves up again (easy -> not easy)": order[recovering[-1]] > order[recovering[3]],
        "weak topic stays 'easy' while a strong topic is good": mixed["Bad"] == "easy",
    }
    engine.reset_session()
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks),
            "struggling_path": struggling, "strong_path": strong, "recovering_path": recovering, "mixed": mixed}


MCQ_CASES = [
    # (label, question, options, key index, should_pass)
    ("good: textbook MCQ", "What is calculated first after selecting the initial interval in bisection?",
     ["Derivative of the function", "Midpoint of the interval", "Gradient of the function", "Second derivative"], 1, True),
    ("good: numeric options", "How many halving steps reduce length 1 below 0.001?", ["5", "10", "100", "1000"], 1, True),
    ("bad: index debris", "Which topic is on the page?", ["54, 59", "Gaussian rules 86", "3", "error 54"], 0, False),
    ("bad: duplicate options", "What does bisection halve?", ["The interval", "The interval", "The slope", "The error"], 0, False),
    ("bad: near-duplicate", "What does bisection halve?", ["the search interval each step", "the search interval at each step", "The slope", "The error"], 0, False),
    ("bad: 'all of the above'", "Which are root-finding methods?", ["Bisection", "Newton", "Secant", "All of the above"], 3, False),
    ("bad: garbled option", "What is the condition?", ["ˇˇ fpxq ´ gpyq ˇˇ xp0q", "continuity", "convexity", "linearity"], 1, False),
    ("bad: answer in question", "The midpoint rule uses which formula?", ["midpoint rule", "trapezoid", "simpson", "newton"], 0, False),
    ("bad: mixed numeric/text", "What is h?", ["0.5", "the step size", "1", "2"], 1, False),
    ("bad: empty option", "Pick one", ["", "a thing", "another thing", "last thing"], 1, False),
]


def run_mcq_gate_check() -> Dict[str, Any]:
    rows, ok = [], 0
    for label, q, opts, key, expect in MCQ_CASES:
        probs = ati.mcq_problems(q, opts, key)
        passed = (not probs) == expect
        ok += passed
        rows.append({"case": label, "accepted": not probs, "expected": expect, "ok": passed, "problems": probs[:2]})
    return {"passed": ok, "total": len(rows), "rows": rows}


def run_all(engine, verbose: bool = True) -> Dict[str, Any]:
    res = {"evaluation": run_eval_benchmark(engine), "adaptivity": run_adaptivity_check(engine), "mcq_gate": run_mcq_gate_check()}
    if verbose:
        e, a, m = res["evaluation"], res["adaptivity"], res["mcq_gate"]
        print(f"EVALUATION vs human marks  ({e['n']} answers; judge: {e['judge']})")
        print(f"  exact verdict agreement : {e['exact_agreement']:.0%}")
        print(f"  within one band         : {e['within_one_band']:.0%}")
        print(f"  mean absolute error     : {e['mean_abs_error']:.2f}")
        print(f"  Spearman rank corr.     : {e['spearman']:.2f}")
        print(f"  serious disagreements   : {e['serious_disagreements']}  (correct<->wrong flips)")
        for k, v in e["by_human_mark"].items():
            print(f"    human={k}: n={v['n']}  mean system score={v['mean_system_score']}  agree={v['agree']}")
        for w in e["worst"]:
            print(f"    worst: human {w['human']} vs system {w['system']}  | {w['q']} | {w['answer']}")
        print(f"ADAPTIVITY  {a['passed']}/{a['total']} checks")
        for k, v in a["checks"].items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        print(f"MCQ GATE   {m['passed']}/{m['total']} cases handled correctly")
        for r in m["rows"]:
            print(f"  {'ok  ' if r['ok'] else 'WRONG'} {r['case']:28s} accepted={r['accepted']}  {r['problems']}")
    return res
