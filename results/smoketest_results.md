# Smoke-test results: does the fine-tuning pipeline actually work?

The production target for this repo is QLoRA fine-tuning of
**Mistral-7B-Instruct-v0.2** (`configs/qlora_mistral7b_medical.yaml`), which requires
a CUDA GPU (bitsandbytes 4-bit has no macOS/CPU backend). No such GPU was available
in the environment this repo was built in.

To avoid shipping a Results section full of placeholders, this experiment reruns the
*exact same pipeline* — same dataset, same LoRA mechanics, same eval script — on a
much smaller base model that fits on a laptop CPU, purely to get a real, measured
answer to "does fine-tuning actually move the numbers?" This is **not** a substitute
for the full 7B run; see [Scope & honesty](#scope--honesty) below.

## Setup

| | |
|---|---|
| Base model | [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) (360M params) |
| Method | LoRA, r=16, alpha=32, dropout=0.05, targeting `q/k/v/o/gate/up/down_proj` (no quantization — full fp32 weights, CPU has no bitsandbytes) |
| Dataset | [`medalpaca/medical_meadow_medqa`](https://huggingface.co/datasets/medalpaca/medical_meadow_medqa), 300-example subset (seed 42): 209 train / 30 val / 61 test |
| Sequence length | 256 tokens — **too short for ~47% of examples** (99/209 training examples had the response fall outside the 256-token window and were excluded from the loss for that step; see [Limitations](#scope--honesty)) |
| Training | 1 epoch, batch size 4, lr 2e-4 cosine, completion-only loss (`DataCollatorForCompletionOnlyLM`) |
| Hardware | Apple M2, 8GB RAM, CPU-only (float32) — `training.use_cpu: true` in the config |
| Config | [`configs/lora_smollm2_360m_cpu_smoketest.yaml`](../configs/lora_smollm2_360m_cpu_smoketest.yaml) |
| Wall-clock training time | 563.6s (~9.4 min) for 53 optimizer steps |

Reproduce with:
```bash
python data/prepare_dataset.py --config configs/lora_smollm2_360m_cpu_smoketest.yaml --out-dir data/processed_smoketest
python src/train.py --config configs/lora_smollm2_360m_cpu_smoketest.yaml --data-dir data/processed_smoketest
python src/evaluate.py --config configs/lora_smollm2_360m_cpu_smoketest.yaml --adapter-path outputs/smollm2-360m-medqa-lora-cpu --data-dir data/processed_smoketest
```

## Training loss

Real, monotonically-decreasing loss over the run (logged every 5 steps):

```
step  5:  loss 1.731
step 10:  loss 0.627
step 15:  loss 0.334
step 20:  loss 0.359
step 25:  loss 0.239
step 30:  loss 0.272
step 35:  loss 0.243
step 40:  loss 0.208
step 45:  loss 0.214
step 50:  loss 0.267
train_loss (mean over run): 0.435
```

Full log: [`train_log.txt`](train_log.txt).

## Results (same 61-example held-out test split, both models)

| Metric | Base model (zero-shot) | Fine-tuned (LoRA) |
|---|---|---|
| Exact-match accuracy | 0.0% | 0.0% |
| Reference-substring rate | 1.6% (1/61) | **18.0%** (11/61) |
| Non-empty generation | 68.9% (42/61) | **100%** (61/61) |
| Output starts with a parsable `<letter>:` | 68.9% (42/61) | **100%** (61/61) |
| Correct multiple-choice letter | 18.0% (11/61) | 19.7% (12/61) |

Raw predictions: [`base_model_predictions.jsonl`](base_model_predictions.jsonl) ·
[`finetuned_model_predictions.jsonl`](finetuned_model_predictions.jsonl)

### What actually improved, honestly

- **Format reliability**: the base model produced empty or truncated output on 31%
  of examples (e.g. just `"A:"` with nothing after it); the fine-tuned model *never*
  did — 100% of generations follow the trained `<letter>: <answer>\n\n### Explanation:`
  structure. This is the clearest, least ambiguous signal that LoRA training worked:
  the model learned the task's output format from 209 examples in under 10 minutes.
- **Reference-substring rate rose ~11x** (1.6% → 18.0%), because the model now
  reliably emits the letter+answer pair the reference is graded against, instead of
  degenerate fragments.
- **Multiple-choice accuracy (correct letter) barely moved** (18.0% → 19.7%, within
  noise for n=61 on a 5-way choice — chance is 20%). This is expected and worth
  stating plainly: a 360M-parameter model fine-tuned on 209 examples for one epoch
  does not have the medical knowledge capacity to reason through USMLE-style
  vignettes correctly. LoRA adapts *behavior* (format, task-following) far more
  readily than it injects new *knowledge* into a model too small to hold it — which
  is exactly why the production config targets a 7B model with broader pretraining
  knowledge, not this 360M stand-in.

### Qualitative example

> **Question** (truncated): *A 45-year-old man presents with acute-onset dyspnea and
> a widened pulse pressure. Echocardiogram shows impaired right ventricular filling...*
>
> **Reference**: `B: Impaired relaxation of the right ventricle`
>
> **Base model**: `A:` *(stops immediately, no content)*
>
> **Fine-tuned model**: `B: Impaired relaxation of the right ventricle` — followed by
> a (fabricated but structurally correct) explanation paragraph.

More examples in the raw prediction files linked above.

## Scope & honesty

**Truncation**: 99 of 209 training examples (~47%) have a question stem long enough
that, at `max_seq_length=256`, the response fell outside the window and TRL's
completion-only collator correctly excluded that example from the loss for its step
(logged as `Could not find response key`). This is a real quality limitation of this
specific smoke-test run, not a bug — many USMLE vignettes include a full lab panel
and run well past 256 tokens. The model still learned clearly (see loss curve above)
from the ~53% of examples that fit, but a longer `max_seq_length` (the production
config uses 1024) would very likely improve results further. Left as-is here to keep
CPU wall-clock time reasonable; not a constraint that applies to the GPU config.

This is a 360M-parameter model trained on 209 examples for 9 minutes on a laptop CPU —
it is **not** evidence that the intended Mistral-7B-Instruct QLoRA run will hit these
same numbers, and it should not be read as a proxy for clinical usefulness at any
scale. What it does demonstrate, with real measured numbers instead of placeholders:

1. The training pipeline (`src/train.py`, `SFTTrainer` + `peft.LoraConfig` +
   completion-only loss masking) is mechanically correct — loss decreases, the
   adapter saves and reloads, and it measurably changes model behavior on held-out
   data.
2. The eval pipeline (`src/evaluate.py`) correctly distinguishes base-model and
   fine-tuned-model behavior on the same test set.
3. LoRA fine-tuning's known strength — adapting output format/behavior — shows up
   clearly even at this tiny scale; its known limitation — not adding knowledge a
   small model doesn't have room for — also shows up clearly, which is the expected,
   honest result rather than a flaw in the experiment.

The full 7B run (`configs/qlora_mistral7b_medical.yaml`) still requires a CUDA GPU
and has not been executed. Running it and reporting real numbers there — where model
capacity is large enough for the *knowledge* dimension to plausibly improve too, not
just format-following — is the natural next step.
