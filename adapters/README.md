# LoRA adapters

The three fine tuned adapters are not stored in this repository. Each `adapter_model.safetensors` file is about 120 MB, which is more than GitHub allows for a single file (100 MB).

## Where to get them

Kaggle dataset: **ai-tutor-adapter** by **sayanmitra38**
https://www.kaggle.com/datasets/sayanmitra38/ai-tutor-adapter

In a Kaggle notebook, use *Add Input*, search for `ai-tutor-adapter` and attach it. The notebook looks for the adapters at

```
/kaggle/input/datasets/sayanmitra38/ai-tutor-adapter/ai_tutor/adapters
```

and searches the rest of `/kaggle/input` if they are somewhere else.

## Expected folder structure

```
ai_tutor/adapters/
  qa/     adapter_model.safetensors, adapter_config.json, tokenizer files   (checkpoint 500)
  qgen/   adapter_model.safetensors, adapter_config.json, tokenizer files   (checkpoint 375)
  eval/   adapter_model.safetensors, adapter_config.json, tokenizer files   (checkpoint 500)
  training_env.json
```

To run outside Kaggle, download the dataset and point the app at it:

```bash
export ADAPTERS_DIR=/path/to/ai_tutor/adapters
```

## Adapter details (from the notebook's audit, Cell 6c)

| Adapter | Purpose | Size | LoRA rank | LoRA alpha |
|---|---|---|---|---|
| `qa` | Short answers from a passage | 119.8 MB | 16 | 32 |
| `qgen` | Question generation | 119.8 MB | 16 | 32 |
| `eval` | Answer evaluation | 119.8 MB | 16 | 32 |

Base model: `Qwen/Qwen2.5-3B-Instruct`. Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

## Are they used?

They are loaded, but by default the system writes questions, answers and marks with the base model (`generation_backend = "base"`, `judge_with_base = True`), because the base model produced better questions on the test document. Set `CFG["generation_backend"] = "adapter"` in the engine to switch question generation to the adapters.
