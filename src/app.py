"""
app.py
======
Gradio front end for the Adaptive AI Tutor.

  build_demo(engine)  -> gradio Blocks wired to an already-loaded AITutorEngine (the notebook uses this,
                         so the model is NOT loaded a second time)
  launch_demo(demo)   -> launches with the right theme/css arguments for the installed Gradio version
  python app.py       -> standalone: loads the engine from ADAPTERS_DIR, then serves

Environment variables (standalone / Spaces):
  ADAPTERS_DIR   folder containing qa/ qgen/ eval/ adapter subfolders
  GRADIO_SHARE   "true" (default) for a public link when run locally or on Kaggle
  PORT           server port (default 7860)

One learner at a time: the engine holds a single document and a single mastery record.
"""

import inspect
import os
import sys
from typing import Any, Dict, List, Optional

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or "/kaggle/working")
import ai_tutor_inference as ati
from ai_tutor_graph import AdaptiveQuizOrchestrator

BAR_W = 20
DIFF_BADGE = {"easy": "🟢 EASY", "medium": "🟡 MEDIUM", "hard": "🔴 HARD"}
VERDICT_ICON = {"CORRECT": "✅", "PARTIALLY CORRECT": "⚠️", "NEEDS IMPROVEMENT": "❌", "INCORRECT": "❌"}
EMPTY_REPORT = "No attempts yet this session."


# ══════════════════════════════════════════════════════════════════════════
# Formatting (pure functions -- no Gradio, easy to test)
# ══════════════════════════════════════════════════════════════════════════

def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def bar(p: float) -> str:
    n = int(round(max(0.0, min(1.0, p)) * BAR_W))
    return "█" * n + "░" * (BAR_W - n)


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def fmt_load_info(li: Dict[str, Any]) -> str:
    """One line on HOW the text was obtained -- so a bad extraction is visible before anyone asks a question."""
    if not li:
        return ""
    bits = []
    if li.get("pages"):
        bits.append(f"{li['pages']} pages")
    if li.get("scanned_pages"):
        bits.append(f"{li['scanned_pages']} scanned (OCR)")
    if li.get("vision_pages"):
        bits.append(f"{li['vision_pages']} read by the local vision model")
    if li.get("garbled_flagged"):
        bits.append(f"{li['garbled_flagged']} with broken math text, {li.get('garbled_rescued', 0)} repaired")
    return ("Extraction: " + " · ".join(bits)) if bits else ""


def fmt_ingest(info: Dict[str, Any]) -> str:
    lines = [f"**Indexed** {info['source']} — {info['chunks']} chunks"
             + (f" ({info['duplicates_removed']} repeated chunks removed)" if info["duplicates_removed"] else "") + ".",
             fmt_load_info(info.get("load_info") or {}),
             "", "**Topics detected:**"]
    lines += [f"- {t} ({n} chunks)" for t, n in info["topics"].items()]
    lines += ["", "Ready for **Ask** and **Adaptive quiz**. Quiz history was reset for this document."]
    return "\n".join(lines)


def fmt_sources(a: Dict[str, Any]) -> str:
    ids = ", ".join(str(i) for i in a["chunk_ids"])
    topics = ", ".join(a["topics"]) or "—"
    where = (f"**Where:** {', '.join(a['refs'])}  \n") if a.get("refs") else ""
    return (f"**Source:** {a['source_file']} · chunks {ids}  \n{where}**Topics:** {topics}  \n"
            f"*Retrieval: {a['retrieval']}*")


def fmt_header(h: Dict[str, Any]) -> str:
    mastery = "no attempts yet" if h["mastery"] is None else pct(h["mastery"])
    topics = ", ".join(h["topics"][:6]) + (" …" if len(h["topics"]) > 6 else "")
    return (f"**Adaptive quiz** · {h['document']}  \n"
            f"Topics in scope: {topics}  \n"
            f"Current mastery: {mastery}  \n"
            f"Starting difficulty: {h['difficulty'].upper()} — re-decided after every answer  \n"
            f"Composition: {h['n_open']} open-ended · {h['n_mcq']} MCQ  \n"
            f"Questions by: {h['generator']} · Scored by: {h['scoring']}")


def fmt_question(q: "ati.Question", position: int, total: int) -> str:
    kind = "MCQ" if q.qtype == "mcq" else "Open-ended"
    src = f" · from {q.source_ref}" if getattr(q, "source_ref", "") else ""
    return (f"**Question {position} of {total}** · {DIFF_BADGE.get(q.difficulty, q.difficulty)} · {kind} · "
            f"Topic: {q.topic or '—'}{src}\n\n{q.text}")


def fmt_result(r: "ati.EvalResult", q: "ati.Question") -> str:
    out = [f"### {VERDICT_ICON.get(r.verdict, '')} {r.verdict}"]
    if q.qtype == "open":
        out += ["| Semantic | Keyword | Combined | Confidence |", "|:-:|:-:|:-:|:-:|",
                f"| {r.semantic_score:.2f} | {r.keyword_score:.2f} | {r.combined:.2f} | {r.confidence:.2f} |",
                "", "*Confidence = how closely the independent scorers agree; it cannot tell you whether the "
                "reference answer itself is right.*", ""]
        if r.matched_keywords:
            out.append(f"**Concepts you covered:** {', '.join(r.matched_keywords)}  ")
        if r.missed_keywords:
            out.append(f"**Missing concepts:** {', '.join(r.missed_keywords)}  ")
    else:
        out.append(f"Score: {r.combined:.2f} / 1.00")
    out += ["", "**Tutor feedback**", r.feedback]
    if r.tip:
        out.append(f"\n*{r.tip}*")
    if q.qtype == "open" and q.correct_answer:
        out.append(f"\n**Reference answer** (model-written, check it against your notes): {_short(q.correct_answer, 450)}")
    before = "first attempt" if r.mastery_before is None else pct(r.mastery_before)
    out += ["", f"**Mastery update — {r.topic}**  ",
            f"Previous: {before} → Updated: {pct(r.mastery_after)}  "]
    if r.weakness:
        out.append(f"Detected weakness: {r.weakness}  ")
    out.append(f"Next recommended level: {DIFF_BADGE.get(r.next_difficulty, r.next_difficulty)}")
    return "\n".join(out)


def fmt_report(rep: Optional[Dict[str, Any]]) -> str:
    if not rep or not rep.get("total_attempts"):
        return EMPTY_REPORT
    out = [f"## Session report — {rep['document']}", "",
           f"Questions attempted: **{rep['total_attempts']}** · Correct: **{rep['correct']}** · "
           f"Partially correct: **{rep['partial']}** · Incorrect: **{rep['incorrect']}**  ",
           f"Average score: **{pct(rep['average_score'])}** · Average confidence: **{pct(rep['average_confidence'])}**  ",
           f"Composition: {rep['composition']['open']} open-ended · {rep['composition']['mcq']} MCQ  ",
           f"Next question difficulty: **{rep['current_difficulty'].upper()}**", "", "### Topic performance", "```"]
    for t, v in sorted(rep["topics"].items(), key=lambda kv: -kv[1]["mastery"]):
        out.append(f"{_short(t, 26):<26} {bar(v['mastery'])} {pct(v['mastery']):>4}  "
                   f"{v['difficulty']:<6} {v['attempts']} att.")
    out.append("```")
    if rep["strong_topics"]:
        out.append("**Strong topics:** " + ", ".join(rep["strong_topics"]) + "  ")
    if rep["weak_topics"]:
        out.append("**Topics to revise:** " + ", ".join(rep["weak_topics"]) + "  ")
    if rep["overall_mastery"] is not None:
        out.append(f"**Current overall mastery:** {pct(rep['overall_mastery'])}")
    out += ["", "### Recommended next session"] + [f"- {l}" for l in rep["recommendation"]["lines"]]
    return "\n".join(out)


def fmt_system(au: Dict[str, Any]) -> str:
    """The audit view: what is running, which model does which task, what was rejected, how pages were read."""
    na = au["no_api"]
    out = ["## System status", "",
           f"**{na['verdict']}.** Hosted fallback enabled: {na['hosted_fallback_enabled']} · hosted client active: "
           f"{na['hosted_client_active']}" + (f" · API keys found in the environment but ignored: {', '.join(na['api_keys_in_environment_ignored'])}"
                                              if na["api_keys_in_environment_ignored"] else ""),
           "", f"Base model: `{au['base_model']}` ({'loaded' if au['model_loaded'] else 'not loaded yet'}) · "
           f"generation backend: **{au['generation_backend']}** · judge: **{'base model' if au['judge_with_base'] else 'eval adapter'}**",
           "", "### Fine-tuned adapters", "| Adapter | Found | Rank | Size | Loaded |", "|:--|:-:|:-:|:-:|:-:|"]
    for n, a in au["adapters"].items():
        out.append(f"| {n} | {'yes' if a['found'] else 'no'} | {a.get('rank', '—')} | "
                   f"{str(a['size_mb']) + ' MB' if a.get('size_mb') else '—'} | {'yes' if a.get('loaded_in_engine') else 'no'} |")
    out += ["", "### Which model does which task", "| Task | Policy | Calls so far |", "|:--|:--|:--|"]
    for task, (who, why) in au["policy"].items():
        calls = au["calls_by_task"].get(task)
        out.append(f"| {task} | **{who}** — {why} | {', '.join(f'{k}: {v}' for k, v in calls.items()) if calls else '—'} |")
    qg = au["question_generation"]
    out += ["", "### Question generation", ", ".join(f"{k}: {v}" for k, v in qg.items()) if qg else "No questions generated yet."]
    ocr = au["ocr"]
    out += ["", "### Page reading (OCR)",
            ", ".join(f"{k}: {v}" for k, v in ocr.items()) if ocr else "No scanned or garbled pages read in this session.",
            f"Vision model switched off after repeated failures: {au['vision_disabled']}"]
    d = au["document"]
    if d["name"]:
        out += ["", f"### Current document\n{d['name']} — {d['chunks']} chunks, {d['topics']} topics"]
    return "\n".join(out)


def fmt_benchmarks(res: Dict[str, Any]) -> str:
    e, a, m = res["evaluation"], res["adaptivity"], res["mcq_gate"]
    out = [f"## Measured behaviour", "",
           f"### Marking vs human marks ({e['n']} seed answers; judge: {e['judge']})",
           f"- Exact verdict agreement: **{e['exact_agreement']:.0%}** · within one band: **{e['within_one_band']:.0%}**",
           f"- Mean absolute error: **{e['mean_abs_error']:.2f}** · Spearman: **{e['spearman']:.2f}** · "
           f"correct↔wrong flips: **{e['serious_disagreements']}**", "",
           "| Human mark | n | Mean system score | Agreement |", "|:-:|:-:|:-:|:-:|"]
    for k, v in e["by_human_mark"].items():
        out.append(f"| {k} | {v['n']} | {v['mean_system_score']} | {v['agree']} |")
    out += ["", f"### Adaptivity ({a['passed']}/{a['total']} behaviours hold)"]
    out += [f"- {'✅' if ok else '❌'} {name}" for name, ok in a["checks"].items()]
    out += ["", f"### MCQ quality gate ({m['passed']}/{m['total']} test sets handled correctly)"]
    out += [f"- {'✅' if r['ok'] else '❌'} {r['case']} → {'accepted' if r['accepted'] else 'rejected'}" for r in m["rows"]]
    return "\n".join(out)


# ══════════════════════════════════════════════════════════════════════════
# Look: serif, plain
# ══════════════════════════════════════════════════════════════════════════

def _make_theme():
    try:
        return gr.themes.Default(
            primary_hue="slate", neutral_hue="stone",
            font=[gr.themes.GoogleFont("Source Serif 4"), "Georgia", "Times New Roman", "serif"],
            font_mono=["ui-monospace", "Menlo", "Consolas", "monospace"],
        )
    except Exception:
        return None


THEME = _make_theme()
CSS = ".gradio-container {max-width: 920px !important; margin: 0 auto;} .prose {line-height: 1.55;}"


def _blocks() -> "gr.Blocks":
    params = inspect.signature(gr.Blocks.__init__).parameters     # Gradio <=5: theme/css live here
    kw: Dict[str, Any] = {"title": "Adaptive AI Tutor"}
    if "theme" in params and THEME is not None:
        kw["theme"] = THEME
    if "css" in params:
        kw["css"] = CSS
    return gr.Blocks(**kw)


def launch_demo(demo: "gr.Blocks", **kw):
    params = inspect.signature(gr.Blocks.launch).parameters       # Gradio 6: theme/css moved to launch()
    if "theme" in params and THEME is not None:
        kw.setdefault("theme", THEME)
    if "css" in params:
        kw.setdefault("css", CSS)
    kw.setdefault("share", True)
    return demo.launch(**kw)


def _path_of(file) -> Optional[str]:
    """gr.File hands over a str, a str subclass with .name, or a tempfile wrapper depending on version."""
    if file is None:
        return None
    return str(getattr(file, "name", file))


# ══════════════════════════════════════════════════════════════════════════
# The app
# ══════════════════════════════════════════════════════════════════════════

def build_demo(engine: "ati.AITutorEngine") -> "gr.Blocks":
    orch = AdaptiveQuizOrchestrator(engine)
    state: Dict[str, Any] = {"question": None, "submitted": True}

    def ensure_ready():
        if engine.model is None:
            engine.load_model()

    def no_doc() -> bool:
        return engine.index is None

    # -- the 8 quiz widgets are always updated together: --------------------------------------------
    #    header, question, mcq choice, open answer, submit button, result card, next button, report
    def quiz_view(header="", question="", mcq=None, open_box=None, submit=False, result="", nxt=None, report=None):
        return (header, question,
                mcq if mcq is not None else gr.update(visible=False),
                open_box if open_box is not None else gr.update(visible=False),
                gr.update(visible=submit), result,
                nxt if nxt is not None else gr.update(visible=False),
                report if report is not None else gr.update())

    def next_btn(label="Next question →"):
        return gr.update(visible=True, value=label)

    def show_question(out: Dict[str, Any], header: Optional[str] = None):
        """Turn orchestrator.next_question() output into the 8-tuple."""
        head = header if header is not None else gr.update()
        if out["question"] is None:
            state["question"], state["submitted"] = None, True
            if out["done"]:
                rep = engine.session_report()
                msg = "**Quiz complete.**" + (f"  \n⚠ {out['error']}" if out.get("error") else "")
                return quiz_view(head, msg, result=fmt_report(rep), report=fmt_report(rep))
            return quiz_view(head, f"⚠ {out['error']} That slot was skipped.", nxt=next_btn())
        q = out["question"]
        state["question"], state["submitted"] = q, False
        mcq = gr.update(choices=q.options, value=None, visible=True) if q.qtype == "mcq" else None
        open_box = gr.update(value="", visible=True) if q.qtype == "open" else None
        return quiz_view(head, fmt_question(q, out["position"], out["total"]), mcq, open_box, submit=True)

    def begin(**session_args):
        if no_doc():
            return quiz_view(question="Upload and index a document first (tab 1).")
        ensure_ready()
        header = fmt_header(orch.start_session(**session_args))
        return show_question(orch.next_question(), header)

    # ── tab 1 ──────────────────────────────────────────────────────────
    def on_upload(file):
        path = _path_of(file)
        blank_ask = ("", "", "")
        if path is None:
            return ("No file uploaded.",) + blank_ask + quiz_view(report=EMPTY_REPORT)
        ensure_ready()
        try:
            info = engine.ingest(path)
        except Exception as e:
            return (f"Could not index that file: {e}",) + blank_ask + quiz_view(report=EMPTY_REPORT)
        orch.session, state["question"], state["submitted"] = None, None, True
        return (fmt_ingest(info),) + blank_ask + quiz_view(report=EMPTY_REPORT)

    def on_check(file):
        path = _path_of(file)
        if path is None:
            return "No file uploaded."
        try:
            r = ati.diagnose_extraction(path)
        except Exception as e:
            return f"Diagnostic failed: {e}"
        bad = [f"{ref} ({sc})" for ref, sc in r["garble_scores"] if sc >= ati.CFG["garble_threshold"]]
        return (f"Characters extracted: {r['chars_extracted']}  \nDigit ratio: {r['digit_ratio']} · "
                f"Alpha ratio: {r['alpha_ratio']} · Symbol ratio: {r['symbol_ratio']}  \n"
                f"{fmt_load_info(r['load_info'])}  \n"
                + (f"**Pages with broken math text:** {', '.join(bad[:10])}  \n" if bad else "No broken math text detected.  \n")
                + f"\n**Preview**\n\n```\n{r['preview']}\n```")

    # ── tab 2 ──────────────────────────────────────────────────────────
    def on_ask(query):
        if not (query or "").strip():
            return "Type a question first.", "", ""
        if no_doc():
            return "Upload and index a document first (tab 1).", "", ""
        ensure_ready()
        a = engine.ask(query)
        return a["answer"], fmt_sources(a), a["context"]

    # ── tab 3 ──────────────────────────────────────────────────────────
    def on_start(n_open, n_mcq):
        n_open, n_mcq = max(0, int(n_open or 0)), max(0, int(n_mcq or 0))
        if n_open + n_mcq == 0:
            return quiz_view(question="Choose at least one question.")
        return begin(n_open=n_open, n_mcq=n_mcq)

    def on_practice():
        weak = engine.mastery.weak_topics()
        if no_doc():
            return quiz_view(question="Upload and index a document first (tab 1).")
        if not weak:
            return quiz_view(question="No weak topics yet — answer a few questions first, then come back.")
        return begin(n_open=2, n_mcq=1, topics=weak[:3])

    def on_recommended():
        plan = engine.recommend_next_session()["plan"] if not no_doc() else []
        if not plan:
            return quiz_view(question="No recommendation yet — take a quiz first.")
        return begin(plan=plan)

    def on_submit(mcq_choice, open_answer):
        q = state["question"]
        if q is None or state["submitted"]:
            return gr.update(), gr.update(), gr.update(), gr.update()
        answer = mcq_choice if q.qtype == "mcq" else (open_answer or "").strip()
        if not answer:
            return "Please answer first.", gr.update(), gr.update(), gr.update()
        outcome = orch.submit_answer(q, answer)
        if outcome["error"]:
            return f"⚠ Evaluation failed: {outcome['error']}", gr.update(), gr.update(), gr.update()
        state["submitted"] = True
        label = "Next question →" if orch.has_more() else "Finish quiz"
        return (fmt_result(outcome["result"], q), gr.update(visible=False), next_btn(label),
                fmt_report(outcome["report"]))

    def on_next():
        if state["question"] is not None and not state["submitted"]:      # never skip an unanswered question
            return tuple(gr.update() for _ in range(8))
        if orch.has_more():
            return show_question(orch.next_question())
        rep = engine.session_report()
        return quiz_view(question="**Quiz complete.**", result=fmt_report(rep), report=fmt_report(rep))

    # ── tab 4 ──────────────────────────────────────────────────────────
    def on_report():
        return fmt_report(engine.session_report())

    # ── tab 5 ──────────────────────────────────────────────────────────
    def on_system():
        return fmt_system(engine.audit())

    def on_benchmarks():
        """Runs the benchmark set, then puts the learner's quiz session back exactly as it was."""
        import ai_tutor_benchmarks as bench
        ensure_ready()
        saved = (engine.mastery, set(engine._used_chunks))
        try:
            return fmt_benchmarks(bench.run_all(engine, verbose=False))
        except Exception as e:
            return f"Benchmark failed: {type(e).__name__}: {e}"
        finally:
            engine.mastery, engine._used_chunks = saved

    # ── layout ─────────────────────────────────────────────────────────
    with _blocks() as demo:
        gr.Markdown("# Adaptive AI Tutor\nUpload your study material, ask questions about it, and take a quiz "
                    "that adapts to how you are doing.")
        with gr.Tabs():
            with gr.Tab("1. Document"):
                file_in = gr.File(label="PDF · DOCX · PPTX · TXT · CSV · XLSX · image",
                                  file_types=[".pdf", ".docx", ".doc", ".pptx", ".ppt", ".txt", ".md",
                                              ".csv", ".xlsx", ".xls", ".png", ".jpg", ".jpeg"])
                with gr.Row():
                    index_btn = gr.Button("Index document", variant="primary")
                    check_btn = gr.Button("Check extraction quality only")
                status_md = gr.Markdown()

            with gr.Tab("2. Ask"):
                question_in = gr.Textbox(label="Your question", lines=2)
                ask_btn = gr.Button("Ask", variant="primary")
                answer_md = gr.Markdown()
                sources_md = gr.Markdown()
                with gr.Accordion("Retrieved context", open=False):
                    context_box = gr.Textbox(show_label=False, interactive=False, lines=8)

            with gr.Tab("3. Adaptive quiz"):
                with gr.Row():
                    n_open = gr.Number(label="Open-ended questions", value=2, precision=0, minimum=0)
                    n_mcq = gr.Number(label="MCQs", value=2, precision=0, minimum=0)
                with gr.Row():
                    start_btn = gr.Button("Start adaptive quiz", variant="primary")
                    practice_btn = gr.Button("Practice weak topics")
                    recommended_btn = gr.Button("Start recommended session")
                header_md = gr.Markdown()
                question_md = gr.Markdown()
                mcq_choice = gr.Radio(label="Choose an answer", choices=[], visible=False)
                open_answer = gr.Textbox(label="Your answer", lines=4, visible=False)
                submit_btn = gr.Button("Submit answer", variant="primary", visible=False)
                result_md = gr.Markdown()
                next_btn_c = gr.Button("Next question →", visible=False)

            with gr.Tab("4. Report"):
                refresh_btn = gr.Button("Refresh report")
                report_md = gr.Markdown(EMPTY_REPORT)

            with gr.Tab("5. System"):
                gr.Markdown("What is running, which model does which task, and measured behaviour. "
                            "Nothing here calls an external API.")
                with gr.Row():
                    system_btn = gr.Button("Refresh system status")
                    bench_btn = gr.Button("Run benchmarks (marking, adaptivity, MCQ gate)")
                system_md = gr.Markdown()
                bench_md = gr.Markdown()

        quiz_outputs = [header_md, question_md, mcq_choice, open_answer, submit_btn, result_md, next_btn_c, report_md]

        index_btn.click(on_upload, inputs=file_in, outputs=[status_md, answer_md, sources_md, context_box] + quiz_outputs)
        check_btn.click(on_check, inputs=file_in, outputs=status_md)
        ask_btn.click(on_ask, inputs=question_in, outputs=[answer_md, sources_md, context_box])
        start_btn.click(on_start, inputs=[n_open, n_mcq], outputs=quiz_outputs)
        practice_btn.click(on_practice, outputs=quiz_outputs)
        recommended_btn.click(on_recommended, outputs=quiz_outputs)
        submit_btn.click(on_submit, inputs=[mcq_choice, open_answer],
                         outputs=[result_md, submit_btn, next_btn_c, report_md])
        next_btn_c.click(on_next, outputs=quiz_outputs)
        refresh_btn.click(on_report, outputs=report_md)
        system_btn.click(on_system, outputs=system_md)
        bench_btn.click(on_benchmarks, outputs=bench_md)

    demo._tutor_handlers = {  # exposed for tests
        "upload": on_upload, "check": on_check, "ask": on_ask, "start": on_start, "practice": on_practice,
        "recommended": on_recommended, "submit": on_submit, "next": on_next, "report": on_report,
        "system": on_system, "benchmarks": on_benchmarks}
    return demo


def main():
    engine = ati.AITutorEngine(adapters_dir=os.environ.get("ADAPTERS_DIR", "./ai_tutor/adapters"))
    engine.load_model()
    launch_demo(build_demo(engine),
                share=os.environ.get("GRADIO_SHARE", "true").lower() == "true",
                server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))


if __name__ == "__main__":
    main()
