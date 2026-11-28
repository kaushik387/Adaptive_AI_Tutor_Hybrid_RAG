"""
ai_tutor_graph.py
==================
LangGraph orchestration over AITutorEngine.

Two small compiled graphs, because the UI already provides the pause between them (the learner
reads a question, types an answer, presses Submit):

  question_graph :  choose_topic -> decide_difficulty -> generate_question -> END
  eval_graph     :  evaluate -> refresh_report -> END

The adaptive behaviour lives in the graph steps, and it runs for EVERY question -- not once per quiz:
  * choose_topic       spreads questions across topics, favouring weak ones
  * decide_difficulty  lower of (recent overall trend, this topic's mastery) -> a struggling learner
                       is never pushed to hard questions
  * generate_question  one question, from a chunk of that topic

AdaptiveQuizOrchestrator holds the quiz session (plan, position, questions already asked) so app.py
only calls: start_session() / next_question() / submit_answer().
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph

try:
    from langgraph.graph import START, END
except ImportError:                       # older langgraph
    from langgraph.constants import START, END

import ai_tutor_inference as ati


# ══════════════════════════════════════════════════════════════════════════
# Question graph
# ══════════════════════════════════════════════════════════════════════════

class QuestionState(TypedDict):
    engine: Any
    item: Dict[str, Any]                  # {"qtype": "open"|"mcq", "topic": str|None, "difficulty": str|None}
    candidates: Optional[List[str]]       # restrict to these topics (practice mode) or None for all
    asked: List[Any]                      # Questions already asked this session
    topic: Optional[str]
    difficulty: Optional[str]
    question: Optional[Any]
    error: str


def node_choose_topic(state: QuestionState) -> Dict[str, Any]:
    engine, item = state["engine"], state["item"]
    topic = item.get("topic") or engine.pick_topic(state.get("candidates"), [q.topic for q in state["asked"]])
    return {"topic": topic}


def node_decide_difficulty(state: QuestionState) -> Dict[str, Any]:
    engine, item = state["engine"], state["item"]
    return {"difficulty": item.get("difficulty") or engine.mastery.effective_difficulty(state["topic"])}


def node_generate_question(state: QuestionState) -> Dict[str, Any]:
    engine = state["engine"]
    try:
        q = engine.generate_question(state["item"]["qtype"], state["difficulty"], state["topic"],
                                     asked=state["asked"])
    except Exception as e:                # surface it in the UI instead of crashing the handler
        return {"question": None, "error": f"{type(e).__name__}: {e}"}
    if q is None:
        return {"question": None,
                "error": "Could not write a usable question from this part of the document."}
    return {"question": q, "error": ""}


def build_question_graph():
    g = StateGraph(QuestionState)
    g.add_node("choose_topic", node_choose_topic)
    g.add_node("decide_difficulty", node_decide_difficulty)
    g.add_node("generate_question", node_generate_question)
    g.add_edge(START, "choose_topic")
    g.add_edge("choose_topic", "decide_difficulty")
    g.add_edge("decide_difficulty", "generate_question")
    g.add_edge("generate_question", END)
    return g.compile()


# ══════════════════════════════════════════════════════════════════════════
# Evaluation graph
# ══════════════════════════════════════════════════════════════════════════

class EvalState(TypedDict):
    engine: Any
    question: Any
    student_answer: str
    result: Optional[Any]
    report: Dict[str, Any]
    error: str


def node_evaluate(state: EvalState) -> Dict[str, Any]:
    try:
        return {"result": state["engine"].evaluate(state["question"], state["student_answer"]), "error": ""}
    except Exception as e:
        return {"result": None, "error": f"{type(e).__name__}: {e}"}


def node_refresh_report(state: EvalState) -> Dict[str, Any]:
    if state.get("error"):
        return {}
    return {"report": state["engine"].session_report()}


def build_eval_graph():
    g = StateGraph(EvalState)
    g.add_node("evaluate", node_evaluate)
    g.add_node("refresh_report", node_refresh_report)
    g.add_edge(START, "evaluate")
    g.add_edge("evaluate", "refresh_report")
    g.add_edge("refresh_report", END)
    return g.compile()


# ══════════════════════════════════════════════════════════════════════════
# Orchestrator -- what app.py calls
# ══════════════════════════════════════════════════════════════════════════

class AdaptiveQuizOrchestrator:
    def __init__(self, engine: "ati.AITutorEngine"):
        self.engine = engine
        self.question_graph = build_question_graph()
        self.eval_graph = build_eval_graph()
        self.session: Optional[Dict[str, Any]] = None

    # ── session ──────────────────────────────────────────────────────────

    def start_session(self, n_open: int = 2, n_mcq: int = 2, topics: Optional[List[str]] = None,
                      plan: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Begin a quiz. `plan` (from engine.recommend_next_session) fixes type+topic per slot;
        `topics` restricts a normal quiz to those topics (practice mode). Difficulty is never fixed
        here -- it is decided per question."""
        if plan:
            items = [{"qtype": p["qtype"], "topic": p.get("topic"), "difficulty": p.get("difficulty")} for p in plan]
        else:
            items = [{"qtype": t, "topic": None, "difficulty": None} for t in ati.make_plan(n_open, n_mcq)]
        self.session = {"items": items, "index": 0, "asked": [], "candidates": list(topics) if topics else None}
        return self.header()

    def header(self) -> Dict[str, Any]:
        eng, ses = self.engine, self.session or {"items": [], "candidates": None}
        scope = ses["candidates"] or sorted({i["topic"] for i in ses["items"] if i.get("topic")}) or eng.topics
        summ = eng.mastery.summary()
        seen = [summ[t] for t in scope if t in summ]
        n = sum(v["attempts"] for v in seen)
        mastery = (sum(v["mastery"] * v["attempts"] for v in seen) / n) if n else None
        kinds = [i["qtype"] for i in ses["items"]]
        return {
            "document": eng.doc_name, "topics": scope, "mastery": mastery,
            "difficulty": eng.mastery.get_next_difficulty(),
            "n_open": kinds.count("open"), "n_mcq": kinds.count("mcq"), "total": len(kinds),
            "generator": ("base Qwen2.5-3B (adapters off)" if ati.CFG["generation_backend"] == "base"
                          else "fine-tuned Q-gen / QA adapters"),
            "scoring": "semantic + keyword/number match + " +
                       ("base-model judge" if ati.CFG["judge_with_base"] else "eval adapter"),
        }

    def next_question(self) -> Dict[str, Any]:
        ses = self.session
        total = len(ses["items"]) if ses else 0
        if not ses or ses["index"] >= total:
            return {"done": True, "question": None, "position": total, "total": total, "error": ""}
        item = ses["items"][ses["index"]]
        out = self.question_graph.invoke({
            "engine": self.engine, "item": item, "candidates": ses["candidates"], "asked": ses["asked"],
            "topic": None, "difficulty": None, "question": None, "error": "",
        })
        ses["index"] += 1                                  # a slot that fails is skipped, not retried forever
        if out["question"] is None:
            return {"done": ses["index"] >= total, "question": None, "position": ses["index"], "total": total,
                    "error": out["error"], "skipped": True}
        ses["asked"].append(out["question"])
        return {"done": False, "question": out["question"], "position": ses["index"], "total": total,
                "difficulty": out["difficulty"], "error": ""}

    def has_more(self) -> bool:
        return bool(self.session) and self.session["index"] < len(self.session["items"])

    def submit_answer(self, question: "ati.Question", student_answer: str) -> Dict[str, Any]:
        out = self.eval_graph.invoke({
            "engine": self.engine, "question": question, "student_answer": student_answer,
            "result": None, "report": {}, "error": "",
        })
        return {"result": out["result"], "report": out.get("report", {}), "error": out["error"]}
