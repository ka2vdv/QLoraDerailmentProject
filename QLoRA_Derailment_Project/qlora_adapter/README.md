---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
tags:
- base_model:adapter:Qwen/Qwen2.5-1.5B-Instruct
- lora
- qlora
- transformers
- conversation-derailment
- content-moderation
datasets:
- convokit/conversations-gone-awry-cmv-corpus
metrics:
- accuracy
- precision
- recall
- f1
- roc_auc
---

# Model Card for qwen-cga-qlora

A 4-bit QLoRA adapter for `Qwen/Qwen2.5-1.5B-Instruct` that forecasts whether a Reddit ChangeMyView (CMV) conversation will **derail**, i.e. whether the next comment will be removed by moderators for a personal attack (CMV Rule 2). Given the conversation so far, the model answers `yes` or `no`; the reported score is the relative probability of the `yes` token versus the `no` token.

## Model Details

### Model Description

This adapter is the QLoRA counterpart of an FP16 LoRA run on the same task. Data, preprocessing, training IDs, prompt, adapter settings, hyperparameters and evaluation protocol are identical to the LoRA run; the only differences are the ones that define QLoRA:

- the frozen base model is loaded in **4-bit NF4 with double quantisation** (`bitsandbytes`), compute dtype FP16 (the T4 GPU has no bfloat16);
- the quantised model is prepared with `prepare_model_for_kbit_training` before the LoRA adapter is attached;
- training uses the **paged 8-bit AdamW** optimiser (`paged_adamw_8bit`).

- **Developed by:** Katoo van de Ven, individual project, CoreTopicsAI
- **Funded by [optional]:** Not applicable
- **Shared by [optional]:** Not applicable
- **Model type:** QLoRA adapter (PEFT) on a 4-bit quantised decoder-only causal language model, used as a binary classifier via `yes`/`no` token probabilities
- **Language(s) (NLP):** English
- **License:** Apache 2.0 (inherited from the base model, Qwen2.5-1.5B-Instruct). Users must also respect the terms of the CGA-CMV corpus and Reddit content.
- **Finetuned from model [optional]:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

### Model Sources [optional]

- **Repository:** https://github.com/ka2vdv/QLoraDerailmentProject
- **Paper [optional]:** No dedicated paper. Method: Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*. Dataset: Chang & Danescu-Niculescu-Mizil (2019), *Trouble on the Horizon: Forecasting the Derailment of Online Conversations as they Develop*.
- **Demo [optional]:** Not available

## Uses

### Direct Use

Research and coursework on **conversation derailment forecasting**: given the anonymised history of a CMV discussion thread (all comments except the last), produce a score for whether the next comment will contain a personal attack. The intended application is a **text-only moderation assistant** that flags conversations for human moderators to review.

### Downstream Use [optional]

- A risk-flagging component in a human-in-the-loop moderation tool: the model screens discussions, a human moderator examines flagged context, decides whether and how to intervene, records decisions and handles appeals.
- A baseline for comparing LoRA vs QLoRA, prompt variants, or early-warning context lengths on CGA-CMV.

### Out-of-Scope Use

- **Automatic deletion, banning or sanctioning** of users without human review.
- Use as a general-purpose toxicity, hate-speech or emotion detector. The label is a CMV-specific **moderation outcome proxy** (removal under Rule 2), not a verified judgement of toxicity.
- Use on platforms, languages or communities outside Reddit CMV without re-validation.
- Treating the score as a **calibrated probability** of derailment. It is a two-token relative probability.
- Any use that profiles or targets individual users.

## Bias, Risks, and Limitations

- **Modest performance.** Test accuracy is about 63% and ROC-AUC about 0.68; roughly 4 in 10 derailing conversations are missed and about a third of non-derailing ones are flagged.
- **False positives** may discourage legitimate strong disagreement; **false negatives** miss harmful interactions.
- **Label bias.** Labels reflect CMV moderators' enforcement of CMV-specific rules and inherit their linguistic and cultural biases.
- **Task framing.** The `all_but_last` horizon predicts the outcome of the final comment given all earlier ones; earlier comments may already contain hostility or `[deleted]` text, so this is not guaranteed early warning. With only the first 1–3 comments, performance drops sharply (see Results).
- **No base-model baseline.** No controlled, same-protocol, un-fine-tuned Qwen baseline was run, so no claim of improvement over the base model can be made.
- **Privacy.** Conversation records may contain personal information; speaker IDs are replaced with placeholders, but comment text is not otherwise scrubbed.

### Recommendations

Use only as a decision-support signal reviewed by human moderators, with transparency to users about automated screening, a path for appeals, and periodic re-evaluation on the target community. Tune the decision threshold for the deployment's own cost of false positives versus false negatives, and do not present the score as a calibrated probability.

## How to Get Started with the Model

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "path/to/qlora_adapter"   # e.g. MyDrive/QLoRA_Project/qlora_adapter
THRESHOLD = 0.5                     # selected on the validation set

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb_config, dtype=torch.float16, device_map="auto"
)
model = PeftModel.from_pretrained(base, ADAPTER).eval()

SYSTEM_PROMPT = (
    "You are a moderation assistant for an online discussion forum. "
    "Read the conversation so far and forecast whether the NEXT comment "
    "will contain a personal attack (the conversation derails). "
    "Answer only 'yes' or 'no'."
)
YES_ID = tokenizer.encode("yes", add_special_tokens=False)[0]
NO_ID = tokenizer.encode("no", add_special_tokens=False)[0]

@torch.no_grad()
def derail_prob(context: str) -> float:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Conversation so far:\n{context}\n\nWill this conversation derail?"},
    ]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt",
        truncation=True, max_length=1024,
    ).to(model.device)
    logits = model(input_ids=ids).logits[0, -1, [YES_ID, NO_ID]].float()
    return torch.softmax(logits, dim=0)[0].item()

context = "Speaker 1: I think your argument ignores the evidence.\nSpeaker 2: Which evidence?"
p = derail_prob(context)
print(f"score={p:.3f}  flag={p >= THRESHOLD}")
```

Format the context the same way as in training: one line per comment, `Speaker N: text`, speakers numbered in order of first appearance, whitespace collapsed, each comment clipped to 600 characters, final comment excluded.

## Training Details

### Training Data

[Conversations Gone Awry — CMV](https://convokit.cornell.edu/documentation/awry_cmv.html) (`conversations-gone-awry-cmv-corpus`, Cornell ConvoKit). Label: `has_removed_comment` (the final comment was removed by moderators for violating CMV Rule 2, "no personal attacks").

- Official split: 4,106 train / 1,368 validation / 1,368 test conversations (6,842 total). Paired conversations stay within their official split (checked: 0 leaks).
- Training subsample: seed 42, 1,500 IDs drawn from the sorted training IDs, plus each one's paired conversation, deduplicated → **2,464 conversations, perfectly balanced (1,232 derailed / 1,232 not)**. Same `shared_train_ids.csv` as the LoRA run.

### Training Procedure

#### Preprocessing [optional]

- Context = every comment **except the last**, in chronological order (`all_but_last` horizon).
- Speaker IDs replaced with `Speaker 1`, `Speaker 2`, … in order of first appearance.
- Whitespace collapsed; each comment clipped to 600 characters.
- Prompt–completion chat format: system prompt (above) + user turn `Conversation so far:\n{context}\n\nWill this conversation derail?`; assistant completion `yes` (label 1) or `no` (label 0). Loss on completion tokens only.

#### Training Hyperparameters

- **Training regime:** 4-bit NF4 base weights with double quantisation, FP16 mixed-precision compute, FP32 LoRA (trainable) weights
- **LoRA:** r = 16, alpha = 32, dropout = 0.05, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, bias `none`
- **Trainable parameters:** 4,358,144 of 1,548,072,448 (0.2815%)
- **Epochs:** 1
- **Batch size:** 1 per device, gradient accumulation 16 (effective batch 16)
- **Learning rate:** 2e-4
- **Optimiser:** `paged_adamw_8bit`
- **Max sequence length:** 1024 tokens
- **Loss:** completion-only
- **Gradient checkpointing:** on (`use_reentrant=False`)
- **Seed:** 42

#### Speeds, Sizes, Times [optional]

- **Training time:** 23.7 min on one Tesla T4 (FP16 LoRA reference: ~16 min 36 s, 154 optimiser steps)
- **GPU memory:** 4.35 GB allocated after model loading; peak during training reported as 4.35 GB
- **Checkpoint size:** adapter weights only (~17 MB for 4.36M FP32 parameters); must be loaded on top of the 4-bit base model

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The official CGA-CMV **test split: 1,368 conversations** (684 derailed / 684 not). The decision threshold was selected on the official **validation split** (1,368 conversations).

#### Factors

- **Context length (early warning):** the same model evaluated with only the first 1, 2 or 3 comments versus the full `all_but_last` context.
- **Prompt wording:** original moderation prompt versus a social-signal-aware prompt, on three hand-picked test conversations.
- **Quantisation:** QLoRA (4-bit) compared with the FP16 LoRA reference run.

#### Metrics

Score = softmax over the next-token logits for `yes` and `no` → P(`yes`). The threshold maximising **validation accuracy** over {0.05, 0.10, …, 0.95} is fixed and applied to the test set. Reported: accuracy, precision, recall, F1 (positive class = derailed), ROC-AUC (on raw scores) and the confusion matrix. Accuracy is meaningful because the test set is balanced; ROC-AUC is threshold-independent.

### Results

**Full-context test results (all_but_last, threshold 0.5):**

| Metric | QLoRA (4-bit) | LoRA (FP16) reference |
|---|---:|---:|
| Validation threshold | 0.50 | 0.55 |
| Accuracy | 0.6316 | 0.6345 |
| Precision | 0.6393 | 0.6570 |
| Recall | 0.6038 | 0.5629 |
| F1 | 0.6211 | 0.6063 |
| ROC-AUC | 0.6752 | 0.6696 |
| Confusion matrix | TN 451, FP 233, FN 271, TP 413 | TN 483, FP 201, FN 299, TP 385 |
| Training time (T4) | 23.7 min | ~16 min 36 s |

**Early-warning sensitivity** (same model, full-context threshold 0.5 kept fixed, not recalibrated per horizon):

| Context provided | Accuracy | F1 |
|---|---:|---:|
| First 1 comment | 0.5161 | 0.2100 |
| First 2 comments | 0.5497 | 0.4008 |
| First 3 comments | 0.5746 | 0.4611 |
| All but last (full context) | 0.6316 | 0.6211 |

**Prompt comparison on three test conversations** (selected post hoc from LoRA errors; not a population-level result):

| Conversation | Case (LoRA) | Original prompt score | Social-signal prompt score | Prediction (orig / new) | Actual |
|---|---|---:|---:|:---:|:---:|
| `cus26gy` | true positive | 0.8245 | 0.9019 | 1 / 1 | 1 |
| `cux4rse` | false positive | 0.5467 | 0.5813 | 1 / 1 | 0 |
| `cusxft0` | false negative | 0.2628 | 0.3242 | 0 / 0 | 1 |

#### Summary

The 4-bit QLoRA adapter performs on par with the FP16 LoRA adapter: accuracy is within 0.3 points, ROC-AUC is slightly higher (0.675 vs 0.670), and at its lower threshold (0.50 vs 0.55) it trades some precision for higher recall, giving a slightly higher F1. Training took about 40% longer because weights are de-quantised on the fly. Performance falls steeply when only the first few comments are available (F1 0.21 with one comment), so the model is far from a reliable early-warning system. The social-signal prompt raised all three scores but changed none of the three predictions.

## Model Examination [optional]

No interpretability analysis was performed beyond the three-case prompt comparison above.

## Environmental Impact

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** 1 × NVIDIA Tesla T4 (16 GB)
- **Hours used:** ~0.4 h training (23.7 min), plus inference over 1,368 validation + 4 × 1,368 test passes
- **Cloud Provider:** Google Colab (Google Cloud)
- **Compute Region:** Not recorded
- **Carbon Emitted:** Not measured. At the T4's 70 W TDP, training used roughly 0.03 kWh of GPU energy.

## Technical Specifications [optional]

### Model Architecture and Objective

Qwen2.5-1.5B-Instruct (decoder-only transformer, ~1.5B parameters) with base weights frozen in 4-bit NF4 and rank-16 LoRA adapters on the attention projections. Objective: causal-LM cross-entropy on the single-token completion (`yes`/`no`), used at inference as a binary classifier through the relative `yes`/`no` token probability.

### Compute Infrastructure

Google Colab GPU runtime.

#### Hardware

1 × NVIDIA Tesla T4 (compute capability 7.5, no native bfloat16).

#### Software

- PEFT 0.21.2
- transformers, TRL (`SFTTrainer` / `SFTConfig`), accelerate, bitsandbytes, datasets
- ConvoKit (corpus download), scikit-learn (metrics), pandas, PyTorch with CUDA

## Citation [optional]

No paper accompanies this adapter. Please cite the method and dataset:

**BibTeX:**

```bibtex
@inproceedings{dettmers2023qlora,
  title     = {QLoRA: Efficient Finetuning of Quantized LLMs},
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2023}
}

@inproceedings{chang2019trouble,
  title     = {Trouble on the Horizon: Forecasting the Derailment of Online Conversations as they Develop},
  author    = {Chang, Jonathan P. and Danescu-Niculescu-Mizil, Cristian},
  booktitle = {Proceedings of EMNLP-IJCNLP},
  year      = {2019}
}
```

**APA:**

Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *Advances in Neural Information Processing Systems, 36*.

Chang, J. P., & Danescu-Niculescu-Mizil, C. (2019). Trouble on the horizon: Forecasting the derailment of online conversations as they develop. In *Proceedings of EMNLP-IJCNLP 2019*.

## Glossary [optional]

- **Derailment:** a civil conversation turning into one where a comment is removed for a personal attack (CMV Rule 2).
- **all_but_last:** input horizon that includes every comment except the final (labelled) one.
- **QLoRA:** LoRA fine-tuning on top of a base model frozen in 4-bit precision.
- **NF4:** 4-bit NormalFloat, a quantisation data type designed for normally distributed weights.
- **Two-token relative probability:** softmax over only the `yes` and `no` logits; not a calibrated probability.

