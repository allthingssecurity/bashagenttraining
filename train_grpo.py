import os, json, shlex
os.environ["HF_HOME"] = "/workspace/.hf_cache"
os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN"

# Fix llm_blender compatibility
import transformers.utils.hub
if not hasattr(transformers.utils.hub, "TRANSFORMERS_CACHE"):
    transformers.utils.hub.TRANSFORMERS_CACHE = "/workspace/.hf_cache/hub"

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
# Skip LoRA — 0.5B is small enough for full fine-tune with GRPO
from trl import GRPOTrainer, GRPOConfig
from huggingface_hub import login

login(token=os.environ["HF_TOKEN"])

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
HF_REPO = "smjain/qwen25-coder-bash-agent-grpo"
MAX_SEQ = 2048

print("=== Bash Agent GRPO (no Unsloth, plain TRL) ===")

# Load data
with open("/workspace/bash_train_data.jsonl") as f:
    data = [json.loads(l) for l in f if l.strip()]
print(f"Loaded {len(data)} seed examples")
data = data * 5  # 970 total
grpo_ds = Dataset.from_list([{"prompt": d["request"], "expected_command": d["command"]} for d in data])

# Load model with plain transformers
print(f"Loading {MODEL}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir="/workspace/.hf_cache", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="auto",
    cache_dir="/workspace/.hf_cache", trust_remote_code=True,
)
# Fix TRL compatibility: add missing attribute
if not hasattr(model, "warnings_issued"):
    model.warnings_issued = {}

# Full fine-tune — no LoRA needed for 0.5B

# Ensure pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

# Format prompts
def format_prompt(ex):
    msgs = [
        {"role": "system", "content": "You are a bash command-line agent. Given a task description, output ONLY the exact bash command. No explanation, no markdown, no commentary. Just the command."},
        {"role": "user", "content": ex["prompt"]},
    ]
    return {"prompt": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)}

formatted = grpo_ds.map(format_prompt)

# Reward function
def reward_fn(completions, expected_command=None, **kwargs):
    rewards = []
    for i, completion in enumerate(completions):
        output = completion.strip().split("\n")[0].strip()
        expected = expected_command[i] if expected_command and i < len(expected_command) else None
        if not output:
            rewards.append(-1.0); continue
        if any(output.lower().startswith(p) for p in ["sure","here","the ","i ","to ","you ","this ","```","let","note"]):
            rewards.append(-1.0); continue
        try:
            first_part = output.split("|")[0].split("&&")[0].strip()
            if first_part: shlex.split(first_part)
        except ValueError:
            rewards.append(-1.0); continue
        if expected:
            if output.strip() == expected.strip():
                rewards.append(1.0); continue
            model_cmd = output.split()[0] if output.split() else ""
            expected_cmd = expected.split()[0] if expected.split() else ""
            if model_cmd == expected_cmd:
                ef = set(expected.split()) - {expected_cmd}
                mf = set(output.split()) - {model_cmd}
                overlap = len(ef & mf)
                total = max(len(ef), 1)
                rewards.append(0.3 + 0.7 * (overlap / total)); continue
            rewards.append(-0.5)
        else:
            rewards.append(0.0)
    return rewards

print(f"Starting GRPO: {len(formatted)} prompts x 4 generations")

config = GRPOConfig(
    output_dir="/workspace/bash_grpo_ckpt",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    num_train_epochs=2,
    learning_rate=5e-7,
    bf16=True,
    logging_steps=5,
    save_steps=50,
    save_total_limit=3,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",
    seed=42,
    report_to="none",
    num_generations=4,
    max_completion_length=256,
    push_to_hub=True,
    hub_model_id=HF_REPO,
    hub_token=os.environ["HF_TOKEN"],
    hub_strategy="checkpoint",
)

trainer = GRPOTrainer(
    model=model, processing_class=tokenizer,
    train_dataset=formatted,
    reward_funcs=reward_fn,
    args=config,
)
trainer.train()
print("GRPO done!")

model.save_pretrained("/workspace/bash_grpo_final")
tokenizer.save_pretrained("/workspace/bash_grpo_final")
model.push_to_hub(HF_REPO, token=os.environ["HF_TOKEN"])
tokenizer.push_to_hub(HF_REPO, token=os.environ["HF_TOKEN"])
print(f"DONE! https://huggingface.co/{HF_REPO}")
