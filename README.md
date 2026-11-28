# Adaptive AI Tutor: Hybrid RAG, Question Generation and Semantic Answer Assessment

An adaptive tutor that works from your own study material. You upload a document (lecture notes, a textbook chapter, slides, a spreadsheet or a scanned page), and the tutor answers questions about it with page references, builds a quiz that adapts to how you are doing, marks your answers with feedback, and tells you which topics to revise next.

Everything runs locally on one GPU with open weight models. No API key or hosted LLM service is used anywhere.

This repository holds the final implementation (v4), the code modules, the evaluation results and a demo video. The project was built and tested on Kaggle (GPU T4).

**Authors:** Kaushik Bhattacharyya and Sayan Mitra, MSc Data Science, University of Kalyani

---

## Demo

A 2 minute 39 second walkthrough of the Gradio app is in [`demo/Adaptive_AI_Tutor_Demo.mp4`](demo/Adaptive_AI_Tutor_Demo.mp4). It covers document upload, question answering, the adaptive quiz, marking and feedback, the session report and practice on weak topics.

| Upload and index a document | Ask a question |
|---|---|
| ![Document upload](docs/screenshots/01_document_upload.png) | ![Ask](docs/screenshots/03_ask_question.png) |

| Adaptive quiz setup | Marking of an open answer |
|---|---|
| ![Quiz setup](docs/screenshots/04_quiz_setup.png) | ![Marking](docs/screenshots/05_open_answer_marking.png) |

| Mastery update after an answer | Session report |
|---|---|
| ![Mastery](docs/screenshots/11_mastery_update.png) | ![Report](docs/screenshots/12_session_report.png) |

All 15 screenshots are in [`docs/screenshots`](docs/screenshots).

---

## What the system does

1. **Reads the document.** PDF, DOCX, PPTX, XLSX, CSV, TXT and images are supported. Every piece of text keeps its page, slide or sheet number. Scanned pages, and pages whose maths text is broken, are read again by a local vision model (Qwen2.5-VL 3B), with Tesseract as a fallback.
2. **Indexes it.** Text is cut into chunks of 600 characters with 100 characters of overlap. Near duplicate chunks are removed. Chunks are embedded with BGE base and stored in a FAISS index, and a BM25 keyword index is built over the same chunks. KMeans groups the chunks into topics (at most 15), and the language model names each topic.
3. **Answers questions (hybrid RAG).** A question searches FAISS (top 20) and BM25 (top 10). The merged list is reranked by a cross encoder, and the best 5 chunks go to Qwen2.5-3B-Instruct, which writes a structured answer and cites the pages it used.
4. **Builds an adaptive quiz.** Questions are generated one at a time from chunks of the chosen topic, both open ended and multiple choice. Every MCQ passes quality gates (format, option checks, and an independent solver that must agree with the answer key).
5. **Marks answers.** An open answer gets a combined score: half from semantic similarity and keyword or number coverage, and half from the language model acting as a judge. The result is CORRECT, PARTIALLY CORRECT or NEEDS IMPROVEMENT, with covered and missing concepts, feedback, a hint and a reference answer.
6. **Tracks mastery and adapts.** Each topic has a mastery score from recent answers. The next topic is the least asked and weakest one, and the next difficulty is the lower of the overall trend and that topic's level. LangGraph runs these steps as a small state machine.
7. **Reports.** A session report shows strong and weak topics and a plan for the next session. "Practice weak topics" starts a new round on the topics that need work.

![Research workflow](docs/fig1_workflow.png)

---

## Models used

| Role | Model |
|---|---|
| Language model (answers, questions, judge, topic names) | `Qwen/Qwen2.5-3B-Instruct`, loaded in 4 bit (NF4) |
| Vision OCR for scanned or garbled pages | `Qwen/Qwen2.5-VL-3B-Instruct`, 4 bit, loaded only when needed |
| Dense retrieval embeddings | `BAAI/bge-base-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Semantic similarity for marking | `sentence-transformers/all-MiniLM-L6-v2` |
| Fine tuned adapters (evaluated, see below) | Three QLoRA adapters: `qa`, `qgen`, `eval` |

### About the fine tuned adapters

Three QLoRA adapters were trained on Qwen2.5-3B-Instruct (rank 16, alpha 32, all attention and MLP projections) using public QA datasets such as SQuAD, MS MARCO, CoQA, SciQ and RACE. The notebook loads all three and compares them with the base model on the same document (Cell 6b and evaluation stage 3).

The base model did better at writing questions. Generated MCQs passed the quality checks 39.5% of the time with the base model and 13.3% with the adapters. So the final system uses **hybrid RAG with the base model**, and the adapters remain available as an alternative backend (`CFG["generation_backend"] = "adapter"`).

The adapter weights are about 120 MB each, which is over GitHub's 100 MB file limit, so they are not stored in this repository. See [`adapters/README.md`](adapters/README.md) for where to get them.

---

## Results (one document, 245 pages, 941 chunks)

Each stage was evaluated on its own. The full report is in [`results/EVAL_REPORT.md`](results/EVAL_REPORT.md).

**Retrieval** (50 synthetic queries)

| System | Hit@1 | Hit@5 | MRR@10 | nDCG@10 | ms per query |
|---|---|---|---|---|---|
| Dense (BGE + FAISS) | 0.54 | 0.82 | 0.66 | 0.72 | 11.6 |
| BM25 | 0.50 | 0.68 | 0.59 | 0.63 | 2.2 |
| Hybrid (fusion, no rerank) | 0.56 | 0.86 | 0.69 | 0.74 | 13.3 |
| Hybrid + cross encoder | **0.68** | **0.88** | **0.76** | **0.79** | 77.4 |

**Answer generation** (20 questions, single run): mean correctness 0.60 without context, 0.74 with retrieval and 0.85 with the gold chunk given directly.

**Question generation:** with the base model, 100% of open questions and 39.5% of MCQ attempts passed the checks, and 93% of questions were relevant to their source chunk.

**Marking** (58 constructed answers): band accuracy 0.74, weighted kappa 0.71, AUC 0.93 for telling correct from wrong answers. The same input always gets the same score.

**Adaptivity** (simulated learners): 62% of questions landed at the right level for the learner, against 34% for the best fixed difficulty. A struggling learner was never given a hard question.

### Known limitations

These are stated openly in the evaluation.

- Test questions and reference answers were generated from the document by the model, not written by independent people.
- Human review of question quality was not done.
- Only about 31% of answer sentences are directly supported by the retrieved text, because the prompt also allows general knowledge.
- An answer with one wrong number among correct ones can still be marked CORRECT, and half correct answers are often marked too low.
- Scanned maths is the hardest input. Vision OCR is capped at 30 pages per document, so many broken pages in a long scanned file stay unrepaired.
- Only one document and simulated learners were tested.

---

## Repository layout

```
notebooks/
  ai-tutor-v4-final.ipynb     Final executed Kaggle notebook (complete implementation + evaluation)
src/
  ai_tutor_inference.py       Engine: loaders, OCR, chunking, hybrid retrieval, QA, question generation,
                              marking, mastery tracking, reports, audit
  ai_tutor_graph.py           LangGraph layer and the adaptive quiz orchestrator
  app.py                      Gradio app (Document, Ask, Adaptive quiz, Report, System tabs)
  ai_tutor_benchmarks.py      Marking vs hand marks, adaptivity rules, MCQ gate checks
  ai_tutor_eval_suite.py      Five stage evaluation (retrieval, RAG, questions, marking, adaptivity)
results/
  EVAL_REPORT.md              Evaluation report printed by the notebook
demo/
  Adaptive_AI_Tutor_Demo.mp4  Walkthrough video of the app
docs/
  fig1_workflow.png           Research workflow diagram
  fig1_workflow.mmd           Mermaid source of the diagram
  screenshots/                15 screenshots of the Gradio app
adapters/
  README.md                   Where to get the three LoRA adapters and how to plug them in
```

The files in `src/` are the exact modules that the notebook writes with `%%writefile`, taken from the final run.

---

## How to run

### Option 1: Kaggle (the way it was built)

1. Create a Kaggle notebook and upload `notebooks/ai-tutor-v4-final.ipynb`.
2. Settings: **GPU T4** accelerator, **Internet on**.
3. Add the adapters dataset as input: search for `ai-tutor-adapter` by `sayanmitra38` (see `adapters/README.md`).
4. Add your study document as a dataset, and set `TEST_DOC_PATH` in Cell 5.
5. Run the cells in order. Cell 9 prints a public Gradio link to the app.

Cells 6b to 6d and E0 to E6 are checks and evaluation. They can be skipped if you only want the app. After changing any `%%writefile` cell, restart the session and run again from the top.

### Option 2: your own GPU machine

```bash
git clone https://github.com/kaushik387/Adaptive_AI_Tutor_Hybrid_RAG.git
cd Adaptive_AI_Tutor_Hybrid_RAG
pip install -r requirements.txt
# optional, for scanned pages:  sudo apt install tesseract-ocr
export ADAPTERS_DIR=/path/to/ai_tutor/adapters
cd src && python app.py
```

A CUDA GPU with about 8 GB of memory or more is recommended. The app opens on port 7860, and a public share link is printed unless `GRADIO_SHARE=false` is set.

---

## Notebook guide

| Cell | What it does |
|---|---|
| 1 | Installs libraries and checks the GPU |
| 2 | Finds the three adapter folders and checks each is complete |
| 3 | Writes the engine `ai_tutor_inference.py` |
| 3b | Writes the benchmark module `ai_tutor_benchmarks.py` |
| 4 | Loads Qwen2.5-3B in 4 bit with the three adapters |
| 5 | Checks how well text is extracted from the test document |
| 6 | End to end test: ingest, topics, one question, a small quiz |
| 6b | Base model vs adapters for question generation |
| 6c | Audit: no API in use, adapter details, which model served each task |
| 6d | Benchmarks: marking vs hand marks, adaptivity rules, MCQ gate |
| E0 to E6 | Evaluation add-on: retrieval, RAG answers, question generation, marking, adaptivity, final report |
| 7 | Writes the LangGraph layer `ai_tutor_graph.py` |
| 8 | Writes the Gradio app `app.py` |
| 9 | Launches the app |

---

## Tech stack

Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, sentence-transformers, FAISS, rank-bm25, scikit-learn, LangGraph, Gradio, PyMuPDF, python-docx, python-pptx, openpyxl, Tesseract.

---

## Acknowledgement

We thank Dr. Debabrata Saddar, Department of Computer Science and Engineering, University of Kalyani, for his guidance throughout this work, and Kaggle for the GPU resources used in the experiments.
