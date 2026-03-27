#!/bin/bash
set -e

echo "=== [1/5] Installing Unsloth + deps ==="
pip install -q unsloth "trl>=0.18" datasets transformers accelerate peft huggingface_hub 2>&1 | tail -3

echo "=== [2/5] Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

echo "=== [3/5] HuggingFace login ==="
huggingface-cli login --token YOUR_HF_TOKEN --add-to-git-credential

echo "=== [4/5] Downloading dataset + starting training ==="
python3 << 'PYEOF'
import os, json
from datasets import load_dataset, Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth.chat_templates import get_chat_template

HF_TOKEN = "YOUR_HF_TOKEN"
HF_REPO = "codex-mission-control/qwen35-swe-agent-sft"
MAX_SAMPLES = 15000
MAX_SEQ = 32768

# Load Nemotron SWE dataset
print("Loading nvidia/Nemotron-SWE-v1...")
ds = load_dataset("nvidia/Nemotron-SWE-v1", split="train")
print(f"Loaded {len(ds)} examples. Columns: {ds.column_names}")

# Prepare SFT pairs
sft_data = []
for i, ex in enumerate(ds):
    if i >= MAX_SAMPLES: break
    messages = ex.get("messages", [])
    if not messages: continue
    instruction, response = "", ""
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(c.get("text","") for c in content if isinstance(c, dict))
        content = str(content)
        if role == "user" and not instruction:
            instruction = content[:6000]
        elif role == "assistant":
            response += content[:12000] + "\n"
    if instruction and len(response) > 50:
        sft_data.append({"instruction": instruction, "response": response[:16000]})
    if i % 3000 == 0 and i > 0:
        print(f"  Processed {i}... ({len(sft_data)} valid)")

print(f"Prepared {len(sft_data)} SFT examples")
sft_ds = Dataset.from_list(sft_data)

# Load model
print("\nLoading Qwen3.5-0.8B...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3.5-0.8B",
    max_seq_length=MAX_SEQ,
    load_in_4bit=True,
)
tokenizer = get_chat_template(tokenizer, chat_template="chatml")
model = FastLanguageModel.get_peft_model(
    model, r=32,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_alpha=32, lora_dropout=0, bias="none",
    use_gradient_checkpointing="unsloth",
)

# Format for chat
def fmt(ex):
    msgs = [
        {"role": "system", "content": "You are an expert software engineering agent. You solve coding tasks step-by-step: reason about the problem, run commands to explore, read and edit files, run tests, and iterate until the task is complete. Always explain your reasoning before each action."},
        {"role": "user", "content": ex["instruction"]},
        {"role": "assistant", "content": ex["response"]},
    ]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

print("Formatting dataset...")
formatted = sft_ds.map(fmt, num_proc=4)

# Train
print(f"\nStarting SFT training on {len(formatted)} examples...")
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=formatted,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ,
    args=TrainingArguments(
        output_dir="/workspace/sft_output",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=5e-6,
        bf16=True,
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        seed=42,
        report_to="none",
    ),
)

trainer.train()
print("\nSFT training complete!")

# Push to HuggingFace
print("Pushing to HuggingFace...")
model.save_pretrained_merged("/workspace/sft_final", tokenizer, save_method="merged_16bit")
model.push_to_hub_merged(HF_REPO, tokenizer, save_method="merged_16bit", token=HF_TOKEN)
print(f"\nModel pushed to https://huggingface.co/{HF_REPO}")
print("DONE!")
PYEOF

echo "=== [5/5] TRAINING COMPLETE ==="
echo "Check: https://huggingface.co/codex-mission-control/qwen35-swe-agent-sft"
