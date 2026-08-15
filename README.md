# Medical LLM Fine-Tuning (QLoRA)

Parameter-efficient fine-tuning of **Mistral-7B-Instruct-v0.2** on medical instruction
data (MedQA, reformatted for instruction-tuning), using **LoRA/QLoRA** so the full
pipeline runs on a single consumer/cloud GPU instead of a multi-GPU cluster.

> **Not a medical device.** This project is for educational and research purposes only.
> The resulting model is **not validated for clinical use** and must never be used to
> diagnose, treat, or make decisions about real patients. Always defer to qualified
> healthcare professionals.

## Why this project

Full fine-tuning a 7B-parameter model means updating ~7 billion weights and holding
optimizer state for all of them — well beyond what a free-tier or single consumer GPU
can hold in memory. This project demonstrates two techniques that make domain
adaptation tractable on a limited hardware budget:

- **LoRA** (Low-Rank Adaptation): freezes the base model and injects small trainable
  rank-decomposition matrices into attention/MLP projection layers, cutting trainable
  parameters by ~99%.
- **QLoRA**: loads the frozen base model in 4-bit (NF4) precision via `bitsandbytes`,
  then trains LoRA adapters on top in bf16 — combining quantization with LoRA to fit a
  7B model's fine-tuning run in ~8-10GB of VRAM.

The result: a domain-adapted 7B model trainable on a single 16GB+ GPU (e.g. a free
Colab T4/A100, or one RTX 3090/4090) in a few hours, instead of a multi-node cluster.

## Architecture

```
                     ┌─────────────────────────────┐
 medalpaca/medical_  │  data/prepare_dataset.py     │  train/val/test JSONL
 meadow_medqa  ─────▶│  (HF datasets, 90/5/5 split) │─────────────┐
 (HF Hub)             └─────────────────────────────┘              │
                                                                     ▼
 mistralai/Mistral-   ┌─────────────────────────────┐   ┌──────────────────────┐
 7B-Instruct-v0.2 ───▶│ src/train.py                │◀──│ configs/*.yaml       │
 (4-bit NF4 via       │  - BitsAndBytesConfig(4bit)  │   │ (model/LoRA/train    │
 bitsandbytes)        │  - LoraConfig (PEFT)         │   │  hyperparameters)    │
                       │  - trl.SFTTrainer            │   └──────────────────────┘
                       │    + completion-only loss    │
                       └───────────────┬───────────────┘
                                        ▼
                         outputs/mistral7b-medqa-qlora/
                          (LoRA adapter weights + tokenizer)
                                        │
                     ┌──────────────────┴──────────────────┐
                     ▼                                      ▼
          src/inference.py                         src/evaluate.py
        (single-prompt generation,           (exact-match / substring accuracy
         optional adapter merge)              on held-out test split)
```

## Tech stack

Python · Hugging Face `transformers` · `datasets` · `peft` (LoRA) · `bitsandbytes`
(4-bit QLoRA) · `trl` (`SFTTrainer`, completion-only data collator) · PyTorch

## Dataset

[`medalpaca/medical_meadow_medqa`](https://huggingface.co/datasets/medalpaca/medical_meadow_medqa) —
MedQA (US Medical Licensing Exam style questions) reformatted into Alpaca-style
`instruction` / `input` / `output` triples, purpose-built for instruction fine-tuning.
Swap `dataset.name` in the config to try alternatives such as `medalpaca/medical_meadow_medical_flashcards`
or `openlifescienceai/pubmedqa` (adjust `data/prepare_dataset.py`'s column mapping if the
schema differs from the Alpaca format).

## Repo layout

```
configs/qlora_mistral7b_medical.yaml           Production target: Mistral-7B QLoRA hyperparameters (needs CUDA GPU)
configs/lora_smollm2_360m_cpu_smoketest.yaml   CPU-runnable small-model config used to produce real Results numbers
data/prepare_dataset.py                        Downloads + splits the dataset into JSONL
src/prompt_utils.py                            Alpaca-style prompt formatting (unit tested, no GPU needed)
src/train.py                                   LoRA/QLoRA fine-tuning entry point (SFTTrainer)
src/inference.py                               Generate from base model + trained adapter
src/evaluate.py                                Exact-match / substring accuracy on held-out test set
scripts/run_train.sh                           prepare_dataset.py + train.py in one command
scripts/run_inference.sh                       Quick sanity-check generation
tests/test_prompt_utils.py                     Pure-Python tests for prompt formatting + config loading
results/smoketest_results.md                   Full writeup of the CPU smoke-test experiment + real numbers
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The full Mistral-7B QLoRA config requires a CUDA GPU with `bitsandbytes` support
(Linux + NVIDIA; needs roughly 8-10GB VRAM, e.g. a free Colab T4/A100, or a single
RTX 3090/4090). `src/prompt_utils.py` and its tests have no GPU dependency and run
anywhere. `configs/lora_smollm2_360m_cpu_smoketest.yaml` runs the same
train/eval code on CPU (no bitsandbytes, plain LoRA) with a much smaller model —
that's what produced the numbers in [Results](#results) below.

## Usage

```bash
# 1. Download and split the dataset
python data/prepare_dataset.py --config configs/qlora_mistral7b_medical.yaml

# 2. Fine-tune (QLoRA)
python src/train.py --config configs/qlora_mistral7b_medical.yaml
# equivalently: ./scripts/run_train.sh

# 3. Generate from the fine-tuned adapter
python src/inference.py \
    --config configs/qlora_mistral7b_medical.yaml \
    --adapter-path outputs/mistral7b-medqa-qlora \
    --instruction "A 60-year-old smoker presents with hemoptysis and weight loss. What is the most likely diagnosis?"

# 4. Evaluate on the held-out test split
python src/evaluate.py \
    --config configs/qlora_mistral7b_medical.yaml \
    --adapter-path outputs/mistral7b-medqa-qlora \
    --max-examples 200
```

## Design notes

- **Completion-only loss.** Training loss is computed only on the response span
  (`trl.DataCollatorForCompletionOnlyLM`), not the instruction/context tokens — the
  model is scored on what it generates, not on reproducing the question.
- **Config-driven.** All hyperparameters (LoRA rank/alpha/target modules, 4-bit
  quant settings, training schedule) live in `configs/*.yaml`, not hardcoded in
  `train.py`, so a new experiment is a config diff, not a code change.
- **CPU-testable core logic.** Prompt construction and config loading are isolated
  in `src/prompt_utils.py` with no torch/CUDA dependency, so they're covered by
  fast unit tests (`pytest tests/`) that run in CI without a GPU.

## Results

The full **Mistral-7B-Instruct QLoRA** run above needs a CUDA GPU (bitsandbytes has
no macOS/CPU backend), which wasn't available while building this repo — so rather
than leave this section full of placeholders, the same pipeline (same dataset, same
LoRA training/eval code) was actually run end-to-end on a smaller model
(`HuggingFaceTB/SmolLM2-360M-Instruct`) on a laptop CPU, to get real, measured
before/after numbers instead of guessing at the 7B result.

| Metric (61-example held-out test split) | Base model (zero-shot) | Fine-tuned (LoRA) |
|---|---|---|
| Exact-match accuracy | 0.0% | 0.0% |
| Reference-substring rate | 1.6% | **18.0%** |
| Non-empty / correctly-formatted output | 68.9% | **100%** |
| Correct multiple-choice letter | 18.0% | 19.7% (~chance, n=61) |

**Takeaway**: fine-tuning reliably taught the model the task's output *format*
(zero empty/degenerate generations after training, vs. 31% before) and roughly
11x'd the substring-match rate — but barely moved multiple-choice *accuracy*,
because a 360M-parameter model trained on 209 examples for 9 minutes doesn't have
the medical knowledge capacity to reason through USMLE-style questions correctly.
That's the expected, honest result: LoRA adapts behavior far more readily than it
injects new knowledge into a model too small to hold it — which is exactly why the
production config above targets a 7B model instead.

Full writeup, training loss curve, qualitative examples, and reproduction steps:
[`results/smoketest_results.md`](results/smoketest_results.md). Raw predictions:
[`results/base_model_predictions.jsonl`](results/base_model_predictions.jsonl) ·
[`results/finetuned_model_predictions.jsonl`](results/finetuned_model_predictions.jsonl).

Running the real Mistral-7B-Instruct QLoRA config on an actual CUDA GPU and
reporting those numbers here is the natural next step.

## Limitations & future work

- Exact-match/substring metrics are a coarse proxy for answer quality on open-ended
  medical QA; a stronger eval would use an LLM-as-judge rubric or clinician review.
- MedQA is exam-style (USMLE) text, which does not fully represent real clinical
  documentation or conversational patient queries.
- No RLHF/DPO alignment pass — this is supervised instruction fine-tuning only.
- The model has not been evaluated for bias, hallucination rate, or safety, and is
  not intended to be deployed as-is.

## License

MIT — see [LICENSE](LICENSE). The base model and dataset carry their own licenses;
check [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
and [medical_meadow_medqa](https://huggingface.co/datasets/medalpaca/medical_meadow_medqa)
before commercial use.
