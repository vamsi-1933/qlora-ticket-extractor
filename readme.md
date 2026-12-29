<div align="center">

# 🎫 QLoRA Ticket Extractor

### Fine-Tuning Mistral-7B with QLoRA for Strict JSON Customer-Support Extraction

[![Hugging Face](https://img.shields.io/badge/🤗_Model-vamsi1933/mistral--7b--ticket--extractor--lora-FFD21E?style=for-the-badge)](https://huggingface.co/vamsi1933/mistral-7b-ticket-extractor-lora)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![Unsloth](https://img.shields.io/badge/Unsloth-2x_Faster-8B5CF6?style=for-the-badge)](https://github.com/unslothai/unsloth)
[![Colab](https://img.shields.io/badge/Colab-T4_GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com)

</div>

---

## 📖 Overview

**QLoRA Ticket Extractor** is a domain-specific fine-tuned LLM that converts messy customer-support messages into **strict, validated JSON** with 6 fields:

```json
{
  "intent": "refund_request",
  "order_id": "O-1042",
  "priority": "high",
  "needs_human": true,
  "sentiment": "negative",
  "summary": "Damaged order O-1042, requests refund"
}
```

Built as **Project 2** alongside [Greedy Router](https://github.com/vamsi-1933/greedy-router), it proves that a **7B open model fine-tuned with QLoRA** can beat a frontier API model on **strict format conformance, cost, and latency** for a narrow structured task.

---

## ✨ Why This Project Matters

| Concern | Frontier API (Gemini Flash) | QLoRA Fine-tuned 7B |
|---|---|---|
| Valid JSON | 100% | **100%** |
| Exact all-fields match | 0% (on 30-sample subset) | **76%** (on full 100) |
| Intent accuracy | 20% | **95%** |
| Order ID accuracy | 96.7% | **100%** |
| Priority accuracy | 73.3% | **93%** |
| Needs-human accuracy | 76.7% | **93%** |
| Sentiment accuracy | 83.3% | **99%** |
| Summary accuracy | 56.7% | **88%** |
| Cost per 1K requests | ~$0.02 | **$0 (self-hosted)** |
| Avg latency | 2331 ms | **~2100 ms** |

**Key insight:** The API model produces valid JSON but does **not** follow the exact domain conventions (priority levels, when to flag `needs_human`, intent taxonomy) unless fine-tuned. QLoRA adapts a 7B model to our schema with only ~0.5% trainable parameters.

---

## 🧭 Pipeline Architecture

```mermaid
flowchart TD
    A[Support Ticket Message] --> B[System Prompt: Strict JSON Extractor]
    B --> C[QLoRA Fine-tuned Mistral-7B]
    C --> D[Raw JSON Output]
    D --> E{Pydantic Validation}
    E -->|Valid| F[Final Structured Ticket]
    E -->|Invalid| G[Reject / Fallback]

    H[Dataset Generation] --> I[Layer A: Templates 300]
    H --> J[Layer B: Gemini Variations 500]
    H --> K[Layer C: Edge Cases 200]
    I --> L[Merge + Shuffle 1000]
    J --> L
    K --> L
    L --> M[Split: 800 train / 100 val / 100 test]
    M --> N[QLoRA Training on T4]
    N --> O[LoRA Adapter pushed to HF Hub]
    O --> C
```

---

## 📦 Dataset Design

Total: **1,000 examples** in chat format (`messages` array), split **800 / 100 / 100**.

| Layer | Count | Source | Purpose |
|---|---:|---|---|
| A — Templates | 300 | Python templates + slot filling | Guarantees clean labels & base coverage |
| B — Gemini Variations | 500 | Gemini-generated customer messages + validated labels | Adds natural language diversity |
| C — Edge Cases | 200 | Hand-crafted tricky inputs | Robustness: single-word, ALL CAPS, mixed intents, missing IDs, PII-adjacent |

### Output Schema (validated with Pydantic)

| Field | Type | Allowed Values |
|---|---|---|
| `intent` | string | `refund_request`, `order_status`, `cancel_order`, `shipping_issue`, `product_question`, `complaint`, `other` |
| `order_id` | string or null | `O-####` or `null` |
| `priority` | string | `low`, `medium`, `high` |
| `needs_human` | boolean | `true` / `false` |
| `sentiment` | string | `positive`, `neutral`, `negative` |
| `summary` | string | max 15 words |

---

## 🏋️ Training Details (QLoRA)

| Parameter | Value |
|---|---|
| Base model | `unsloth/mistral-7b-instruct-v0.2-bnb-4bit` |
| Quantization | 4-bit (QLoRA) |
| LoRA rank `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Trainable params | ~0.5% of base |
| Epochs | 3 |
| Effective batch size | 16 (`batch=2 × grad_accum=8`) |
| Learning rate | 2e-4 (linear scheduler, warmup 0.03) |
| Optimizer | `adamw_8bit` |
| Max seq len | 1024 |
| GPU | Google Colab T4 (16 GB) |
| Framework | Unsloth + TRL `SFTTrainer` + PEFT |
| Adapter pushed to | [vamsi1933/mistral-7b-ticket-extractor-lora](https://huggingface.co/vamsi1933/mistral-7b-ticket-extractor-lora) |

---

## 📊 Evaluation Results

Evaluated on **100 held-out test examples** (never seen in training).

### Base vs Fine-tuned

| Metric | Base Mistral-7B | QLoRA Fine-tuned 7B |
|---|---:|---:|
| Parse failures | 3 | **0** |
| Valid JSON rate | 97.0% | **100.0%** |
| Exact all-fields match | 0.0% | **76.0%** |
| `intent` accuracy | 6.0% | **95.0%** |
| `order_id` accuracy | 78.0% | **100.0%** |
| `priority` accuracy | 30.0% | **93.0%** |
| `needs_human` accuracy | 52.0% | **93.0%** |
| `sentiment` accuracy | 47.0% | **99.0%** |
| `summary` accuracy | 39.0% | **88.0%** |

### API Baseline (Gemini 3.5 Flash Lite, 30-example subset)

| Metric | Gemini API |
|---|---:|
| Parse failures | 0 |
| Valid JSON rate | 100.0% |
| Exact all-fields match | 0.0% |
| `intent` accuracy | 20.0% |
| `order_id` accuracy | 96.7% |
| `priority` accuracy | 73.3% |
| `needs_human` accuracy | 76.7% |
| `sentiment` accuracy | 83.3% |
| `summary` accuracy | 56.7% |
| Avg latency | 2331 ms |
| Estimated cost/1K | ~$0.02 |

**Why QLoRA beats Gemini here:** fine-tuning teaches the exact taxonomy, priority rules, and `needs_human` convention—not just JSON structure. The API model knows JSON but not *our* schema semantics.

---

## 🚀 Quick Inference

### Load adapter from HF Hub

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "mistralai/Mistral-7B-Instruct-v0.2"
adapter = "vamsi1933/mistral-7b-ticket-extractor-lora"

tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, load_in_4bit=True)
model = PeftModel.from_pretrained(model, adapter)
model.eval()
```

### Run inference

```python
SYSTEM = "You are a strict JSON extractor. Output ONLY valid JSON with keys: intent, order_id, priority, needs_human, sentiment, summary. No markdown, no explanation."

def predict(user_msg: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}]
    inputs = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=inputs, max_new_tokens=128, temperature=0.0)
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

print(predict("My order O-1042 arrived damaged, refund please!"))
```

Expected:
```json
{"intent":"refund_request","order_id":"O-1042","priority":"high","needs_human":true,"sentiment":"negative","summary":"Damaged order O-1042, requests refund"}
```

---

## 📁 Project Structure

```text
qlora-ticket-extractor/
├── data/
│   ├── train.jsonl        # 800 examples
│   ├── val.jsonl          # 100 examples
│   └── test.jsonl         # 100 examples
├── scripts/
│   ├── generate_dataset.py   # 3-layer dataset generator (Templates + Gemini + Edge cases)
│   └── eval_api.py           # Gemini Flash baseline eval on test.jsonl
├── notebooks/
│   └── train_colab.ipynb     # QLoRA training + eval on T4
├── .env                      # GEMINI_API_KEY for dataset generation & API eval
├── requirements.txt
└── README.md
```

---

## 💻 Reproduce Locally

### 1. Clone & install

```bash
git clone https://github.com/vamsi-1933/qlora-ticket-extractor.git
cd qlora-ticket-extractor
uv venv
uv pip install -r requirements.txt
```

### 2. Set `.env`

```env
GEMINI_API_KEY=your_gemini_key
```

### 3. Generate dataset

```bash
uv run python scripts/generate_dataset.py
```

Outputs `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl`.

### 4. Train on Colab (T4 GPU)

- Upload `train.jsonl`, `val.jsonl`, `test.jsonl` to Colab.
- Install: `unsloth`, `trl`, `peft`, `accelerate`, `bitsandbytes`, `datasets`, `xformers`.
- Run training script (see `notebooks/train_colab.ipynb`).
- Push adapter to HF Hub.

### 5. Evaluate API baseline

```bash
uv run python scripts/eval_api.py
```

---

## 🔗 Relation to Greedy Router (Project 1)

This project directly strengthens [Greedy Router](https://github.com/vamsi-1933/greedy-router):

- The fine-tuned 7B becomes the **`CHEAP_MODEL`** in Greedy Router's Tier 2 routing.
- Structured support-ticket messages can now be routed to the **self-hosted fine-tuned model at $0 cost**.
- Cost vs Accuracy evaluation proves **fine-tuned cheap models can match or beat API models** for narrow structured tasks.

Portfolio story:
> *"I fine-tuned Mistral-7B with QLoRA on a 1,000-example support-ticket dataset, pushed the adapter to Hugging Face, and proved 100% valid JSON with 95% intent accuracy at $0 inference cost—then plugged it into my cost-aware Greedy Router as the cheap model."*

---

## 🛠️ Troubleshooting

| Issue | Fix |
|---|---|
| `No module named 'google'` | `uv pip install google-genai` |
| `429 RESOURCE_EXHAUSTED` | Free-tier 15 RPM; script paces 4.5s/req + retries |
| `503 UNAVAILABLE` | Transient Gemini overload; retry after wait |
| `nvidia-smi: command not found` | Colab → Runtime → Change runtime → T4 GPU |
| `max_new_tokens` warning | Harmless transformers warning |
| CUDA out of memory | Reduce `batch_size`, `max_seq_len`, or `grad_accum` |
| Parse failures on base model | Expected — base model hallucinates schema; fine-tuned fixes it |

---

## 📌 Limitations & Notes

- Gemini free tier: 15 RPM; API eval used 30-example subset for that reason.
- Summary grading is fuzzy (word overlap ≥ 0.5) due to wording differences.
- Base and fine-tuned metrics are on full 100 test examples.
- Adapter is `LoRA` (not merged); load with `peft.PeftModel.from_pretrained`.
- Fine-tuned model should be merged + served via vLLM/Ollama for production.

---

<div align="center">

**Built to demonstrate QLoRA fine-tuning, dataset design, structured extraction, and honest evaluation against base and API models.**

⭐ Star this repo if you find it useful!

</div>