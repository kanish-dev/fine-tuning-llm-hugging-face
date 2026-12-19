
# Fine-Tuning LLMs with Hugging Face

A hands-on Google Colab walkthrough for fine-tuning a Large Language Model (LLM) using the Hugging Face ecosystem—covering quantization, LoRA adapters, prompt formatting, and supervised fine-tuning (SFT).

## 📌 Overview

Fine-tuning a full LLM on consumer or free-tier GPUs (like Google Colab's T4) isn't feasible due to VRAM constraints. This repository demonstrates how to efficiently fine-tune a pre-trained model using **Parameter-Efficient Fine-Tuning (PEFT)** and **4-bit quantization (QLoRA)**.

### What You'll Learn / Workflow
1. **Model Loading & Quantization:** Load a pre-trained base model in 4-bit precision using `bitsandbytes` to drastically reduce memory usage.
2. **LoRA Configuration:** Attach trainable Low-Rank Adaptation (`LoRA`) adapters via `peft` while keeping the base model weights frozen.
3. **Dataset & Prompt Formatting:** Load a dataset from Hugging Face Hub and format inputs using chat templates.
4. **Supervised Fine-Tuning:** Train the adapter layers using `SFTTrainer` from the `trl` library.
5. **Inference & Evaluation:** Test the fine-tuned model by generating responses and comparing outputs.

## 🛠️ Tech Stack

- **Transformers:** Loading pre-trained LLMs and tokenizers
- **PEFT (LoRA):** Memory-efficient adapter fine-tuning
- **bitsandbytes:** 4-bit NF4 quantization
- **TRL (`SFTTrainer`):** Streamlined supervised fine-tuning loop
- **Datasets:** Fetching and preprocessing training data
- **Accelerate:** Managing device placement and mixed-precision training

## 📂 Repository Structure

```text
fine-tuning-llm-hugging-face/
├── fine_tuning_llm_hugging_face.ipynb   # Main Colab notebook with step-by-step code
└── README.md                            # Project documentation
