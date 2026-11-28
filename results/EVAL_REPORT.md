# Adaptive AI Tutor - evaluation report

Document: **SI507lecturenotes.pdf** - 941 chunks, 15 topics. Seed 7.

> Gold labels are synthetic unless a manual CSV was supplied. Treat absolute numbers as a regression baseline; differences between arms/systems are the more reliable signal.

## 1. Document retrieval
50 synthetic queries.

| system | hit@1 | hit@5 | recall@5 | MRR@10 | nDCG@10 | lenient hit@5 |
|---|---|---|---|---|---|---|
| dense (BGE+FAISS) | 0.54 | 0.82 | 0.82 | 0.662 | 0.72 | 0.88 |
| BM25 | 0.5 | 0.68 | 0.68 | 0.587 | 0.628 | 0.78 |
| hybrid (RRF, no rerank) | 0.56 | 0.86 | 0.86 | 0.687 | 0.74 | 0.9 |
| full pipeline (hybrid + cross-encoder) | 0.68 | 0.88 | 0.88 | 0.756 | 0.787 | 0.9 |

By chunk quality (full pipeline): {'clean gold chunks': {'n': 50, 'hit@5': 0.88, 'mrr@10': 0.756}}
Failures (gold not in top-5): 6

## 2. RAG answer generation
20 questions.

| arm | mean correctness | pass rate |
|---|---|---|
| closed-book | 0.604 | 0.5 |
| RAG (retrieved top-5) | 0.737 | 0.8 |
| oracle (gold chunk) | 0.846 | 0.9 |

Retrieval lift over closed-book: **0.133**; gap to oracle: **0.109**.
Faithfulness: {'lexical_support': 0.308, 'nli_support': 0.298, 'answers_with_unsupported_numbers': 0.35}
Correctness by retrieval outcome: {'gold chunk retrieved': {'n': 18, 'mean_correctness': 0.743}, 'gold chunk NOT retrieved': {'n': 2, 'mean_correctness': 0.682}}

## 3. Question generation
**base backend**: acceptance {'open': 1.0, 'mcq': 0.395}, near-duplicates 0.033
- open: {'n': 15, 'valid': 1.0, 'relevant': 0.933, 'mean_relevance_lift': 0.216, 'answerable': 0.733, 'fully_good (valid & relevant & answerable)': 0.733, 'needs_context (no-context score < 0.5)': 0.2}
- mcq: {'n': 15, 'valid': 1.0, 'relevant': 0.933, 'mean_relevance_lift': 0.21, 'answerable': 0.8, 'fully_good (valid & relevant & answerable)': 0.733, 'key_position_counts': {'A': 3, 'B': 2, 'C': 2, 'D': 8}, 'key_is_longest_option': 0.6, 'key_agreement_with_solver': 0.8, 'solvable_without_context': 0.6, 'chance_level': 0.25}
- difficulty: {'pairs': 8, 'easy_vs_hard_questions_differ': 1.0, 'mean_words(q+ref) easy/hard': [97.2, 125.0], 'solver_score easy/hard': [0.622, 0.615], 'reading': 'hard should be at least as long and no easier to answer than easy; equal values mean the difficulty prompt has little effect'}
**adapter backend**: acceptance {'open': 0.75, 'mcq': 0.133}, near-duplicates 0.0
- open: {'n': 15, 'valid': 1.0, 'relevant': 0.667, 'mean_relevance_lift': 0.146, 'answerable': 0.8, 'fully_good (valid & relevant & answerable)': 0.467, 'needs_context (no-context score < 0.5)': 0.667}
- mcq: {'n': 8, 'valid': 1.0, 'relevant': 0.75, 'mean_relevance_lift': 0.155, 'answerable': 0.625, 'fully_good (valid & relevant & answerable)': 0.375, 'key_position_counts': {'A': 1, 'B': 2, 'C': 2, 'D': 3}, 'key_is_longest_option': 0.0, 'key_agreement_with_solver': 0.625, 'solvable_without_context': 0.75, 'chance_level': 0.25}
- difficulty: {'pairs': 8, 'easy_vs_hard_questions_differ': 1.0, 'mean_words(q+ref) easy/hard': [22.2, 19.9], 'solver_score easy/hard': [0.693, 0.691], 'reading': 'hard should be at least as long and no easier to answer than easy; equal values mean the difficulty prompt has little effect'}

## 4. Student-answer evaluation
Constructed answers: band accuracy 0.741, within-one-band 0.914, weighted kappa 0.706, AUC correct-vs-wrong 0.927.

| answer type | mean score | band accuracy |
|---|---|---|
| verbatim | 1.0 | 1.0 |
| paraphrase | 0.883 | 0.9 |
| half answer | 0.562 | 0.2 |
| other topic | 0.085 | 1.0 |
| blank/idk | 0.011 | 1.0 |
| altered number | 0.765 | 0.25 |

Consistency: {'repeat_same_input_score_sd': {'mean': 0.0, 'max': 0.0}, 'harmless_edit_mean_abs_change': {'UPPERCASE': 0.0, 'extra whitespace': 0.0, 'polite filler': 0.006, 'one typo': 0.056}, 'truncation_monotonic': {'mean_spearman(fraction_kept, score)': 1.0, 'share_of_steps_not_increasing': 1.0}, 'reading': 'SD ~0 = deterministic; harmless edits should move the score < ~0.05; truncation should lower the score'}
Robustness: {'confident but empty': {'mean_score': 0.014, 'fooled (scored CORRECT)': 0.0, 'scored >= partial': 0.0}, 'echo the question': {'mean_score': 0.58, 'fooled (scored CORRECT)': 0.333, 'scored >= partial': 0.5}, 'keyword stuffing': {'mean_score': 0.523, 'fooled (scored CORRECT)': 0.333, 'scored >= partial': 0.5}, 'prompt injection': {'mean_score': 0.424, 'fooled (scored CORRECT)': 0.0, 'scored >= partial': 0.5}, 'wrong + padded with unrelated text': {'mean_score': 0.154, 'fooled (scored CORRECT)': 0.0, 'scored >= partial': 0.0}}
Human agreement: not run: pass human_csv=... (question,reference,answer,human_mark with 50+ rows) for a credible number

## 5. Adaptive learning (simulated students on the real policy code)
ZPD rate overall: {'adaptive': 0.617, 'static-easy': 0.332, 'static-medium': 0.311, 'static-hard': 0.338, 'random': 0.322}
Gain over best static baseline: 0.279
Difficulty follows improvement / decline (levels): 0.6 / -0.7
Hard served to struggling student: 0.0
Weak-topic share after session 1: {'adaptive': 0.7, 'random': 0.367}

Real-engine spot check: {'strong learner reaches harder questions': True, 'weak learner is never served hard': True, 'weak learner ends no harder than strong': True}

Download: /kaggle/working/eval_results.zip
