---
name: runpod-finetune
description: Fine-tune any HuggingFace model on any dataset using RunPod GPU pods with Unsloth. Supports SFT and GRPO training phases, HuggingFace checkpoint pushing, disk management, and inference testing. Use when the user asks to fine-tune, train, GRPO, SFT, LoRA, or distill a model on a GPU.
metadata:
  short-description: Fine-tune models on RunPod GPUs
  hermes:
    tags: [training, fine-tuning, runpod, gpu, unsloth, grpo, sft]
    category: ml-training
required_environment_variables:
  - RUNPOD_API_KEY
  - HF_TOKEN
---

# RunPod Fine-Tuning Skill

Fine-tune any HuggingFace model on any dataset using RunPod GPU pods with Unsloth for efficient LoRA training. Supports SFT (supervised fine-tuning) and GRPO (group relative policy optimization) phases.

## When to Use

- User asks to fine-tune, train, or distill a model
- User wants to run GRPO/SFT/LoRA training
- User mentions RunPod, GPU training, or cloud training
- User wants to train on SWE traces, coding datasets, or agent trajectories

## Quick Reference

- **Pod creation**: `runpod.create_pod()` with `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`
- **SSH**: `ssh -tt {pod_id}-{user_hash}@ssh.runpod.io -i ~/.ssh/id_ed25519`
- **GPU preference order** (cheapest first): L40S ($0.79/hr) → A40 → RTX A6000 → RTX 4090 → A100
- **Unsloth install**: `pip install -q unsloth "trl>=0.18" datasets transformers accelerate peft huggingface_hub`
- **Always use** `python3 -u` (unbuffered) and `nohup` for background training
- **Always set** `HF_HOME=/workspace/.hf_cache` to use the volume (80GB) not container disk (30GB)

## Procedure

### 1. Set Up RunPod Pod

```python
import runpod
runpod.api_key = "<RUNPOD_API_KEY>"

# Try GPUs in cost order
gpu_preferences = ["NVIDIA L40S", "NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA GeForce RTX 4090", "NVIDIA A100 80GB PCIe"]

for gpu in gpu_preferences:
    try:
        pod = runpod.create_pod(
            name="finetune-job",
            image_name="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
            gpu_type_id=gpu,
            gpu_count=1,
            volume_in_gb=80,
            container_disk_in_gb=30,
            cloud_type="COMMUNITY",
            env={"HF_TOKEN": "<HF_TOKEN>"},
            ports="8888/http,22/tcp",
            support_public_ip=True,
        )
        break
    except: continue
```

### 2. SSH Connection

RunPod SSH uses a proxy format. The user must have an SSH key registered in RunPod settings (https://www.runpod.io/console/user/settings).

```bash
ssh -tt -o StrictHostKeyChecking=no {pod_id}-{user_hash}@ssh.runpod.io -i ~/.ssh/id_ed25519
```

To find the user hash: check RunPod console URL or use the pod's SSH command shown in the UI.

**Important**: RunPod SSH proxy requires `-tt` for PTY. Commands must be passed via heredoc, not as arguments:

```bash
ssh -tt ... << 'EOF'
your commands here
exit
EOF
```

### 3. Install Dependencies on Pod

```bash
export HF_HOME=/workspace/.hf_cache
export PYTHONUNBUFFERED=1
pip install -q unsloth "trl>=0.18" datasets transformers accelerate peft huggingface_hub
huggingface-cli login --token <HF_TOKEN> --add-to-git-credential
```

### 4. SFT Training Script Template

```python
import os
os.environ["HF_HOME"] = "/workspace/.hf_cache"
os.environ["HF_TOKEN"] = "<HF_TOKEN>"

from datasets import load_dataset, Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth.chat_templates import get_chat_template
from huggingface_hub import login

login(token="<HF_TOKEN>")

# === CONFIGURE THESE ===
MODEL = "unsloth/<model-name>"        # e.g. "unsloth/Qwen3.5-0.8B"
DATASET = "<dataset>"                  # e.g. "nvidia/Nemotron-SWE-v1"
DATASET_SPLIT = "<split>"             # e.g. "r2e_gym" or "train"
HF_REPO = "<username>/<repo-name>"    # e.g. "smjain/qwen35-swe-agent-sft"
MAX_SAMPLES = 10000
MAX_SEQ = 32768
# ========================

# Load dataset (streaming to save disk)
ds = load_dataset(DATASET, split=DATASET_SPLIT, streaming=True)

# Prepare SFT pairs — adapt this to the dataset schema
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

sft_ds = Dataset.from_list(sft_data)

# Load model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL, max_seq_length=MAX_SEQ, load_in_4bit=True,
)
tokenizer = get_chat_template(tokenizer, chat_template="chatml")
model = FastLanguageModel.get_peft_model(
    model, r=32,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_alpha=32, lora_dropout=0, bias="none",
    use_gradient_checkpointing="unsloth",
)

# Format — adapt system prompt to your use case
def fmt(ex):
    msgs = [
        {"role": "system", "content": "<your system prompt>"},
        {"role": "user", "content": ex["instruction"]},
        {"role": "assistant", "content": ex["response"]},
    ]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

formatted = sft_ds.map(fmt, num_proc=4)

# Train with HF checkpointing
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=formatted,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ,
    args=TrainingArguments(
        output_dir="/workspace/sft_ckpt",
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
        hub_model_id=HF_REPO,
        hub_token=os.environ["HF_TOKEN"],
        hub_strategy="checkpoint",
        push_to_hub=True,
    ),
)
trainer.train()

# Push final merged model
model.save_pretrained_merged("/workspace/sft_final", tokenizer, save_method="merged_16bit")
model.push_to_hub_merged(HF_REPO, tokenizer, save_method="merged_16bit", token=os.environ["HF_TOKEN"])
```

### 5. GRPO Training Script Template (Phase 2, after SFT)

```python
from trl import GRPOTrainer, GRPOConfig

# Load SFT checkpoint as base
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="<HF_REPO>-sft",  # or local "/workspace/sft_final"
    max_seq_length=MAX_SEQ, load_in_4bit=True,
)

# Define reward function
def reward_fn(completions, prompts=None, **kwargs):
    rewards = []
    for completion in completions:
        # Score based on: correct tool use, step-by-step reasoning, test pass signals
        score = 0.0
        if "```" in completion: score += 0.3          # code blocks
        if "step" in completion.lower(): score += 0.2  # step-by-step
        if "test" in completion.lower(): score += 0.2  # testing
        if "error" in completion.lower(): score -= 0.1  # errors
        rewards.append(score)
    return rewards

config = GRPOConfig(
    output_dir="/workspace/grpo_ckpt",
    num_generations=4,
    max_completion_length=4096,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-7,  # lower than SFT
    bf16=True,
    save_steps=100,
    push_to_hub=True,
    hub_model_id="<HF_REPO>-grpo",
    hub_token=os.environ["HF_TOKEN"],
)

trainer = GRPOTrainer(model=model, tokenizer=tokenizer, reward_funcs=reward_fn, args=config, train_dataset=grpo_dataset)
trainer.train()
```

### 6. Inference Test Template

For multimodal models like Qwen3.5 that have vision components, use `transformers + PEFT` directly instead of Unsloth for inference:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

tokenizer = AutoTokenizer.from_pretrained("/workspace/sft_ckpt")
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-0.8B", torch_dtype=torch.bfloat16,
    device_map="auto", cache_dir="/workspace/.hf_cache", trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, "/workspace/sft_ckpt")
model.eval()

prompt = "<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=400, temperature=0.7, do_sample=True)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 7. Disk Management

Container disk is only 30GB. Volume is 80GB. Critical rules:

- **Always** set `HF_HOME=/workspace/.hf_cache` so model/dataset caches go to volume
- **Use streaming** for large datasets: `load_dataset(..., streaming=True)`
- **Clean caches** periodically: `rm -rf /root/.cache/huggingface /root/.cache/pip`
- **Delete old checkpoints** after they're pushed to HF: `rm -rf /workspace/sft_ckpt/checkpoint-N`
- **Monitor**: `df -h /` and `du -sh /root/.cache/* /workspace/*`

### 8. Pod Lifecycle

```python
import runpod
runpod.api_key = "<KEY>"

# Stop (preserves volume, stops billing GPU)
runpod.stop_pod("<pod_id>")

# Resume (restarts with same volume)
runpod.resume_pod("<pod_id>")

# Terminate (destroys everything)
runpod.terminate_pod("<pod_id>")
```

### 9. Monitoring Training

```bash
# Check latest step
grep -oP "\d+/\d+" /workspace/train.log | tail -1

# Check loss curve
grep "'loss'" /workspace/train.log | tail -10

# Check GPU utilization
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader

# Check disk
df -h / /workspace
```

## Pitfalls

- **Docker image**: Use `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`. The `py3.12` variant does NOT exist.
- **Dataset splits**: Always check `load_dataset(name, split=?)` — Nemotron-SWE uses `r2e_gym`, not `train`.
- **Multimodal models**: Qwen3.5 is vision-language. Unsloth loads the full multimodal processor. For text-only inference, use `transformers + PEFT` directly.
- **SSH key**: Must be registered in RunPod account settings BEFORE creating the pod. Existing pods won't pick up new keys.
- **Output buffering**: Always use `python3 -u` (unbuffered) or `PYTHONUNBUFFERED=1` with nohup, or you'll see empty logs.
- **Disk full**: The #1 failure mode. Default container is 30GB. Large datasets + model weights + checkpoints fill it fast. Use volume and streaming.
- **approvalsReviewer**: For Codex app-server, valid values are `"user"` or `"guardian_subagent"`. NOT `"auto"`.

## Verification

1. Pod created: check `https://www.runpod.io/console/pods/<pod_id>`
2. SSH works: `ssh -tt <pod_id>-<hash>@ssh.runpod.io -i ~/.ssh/id_ed25519 << 'EOF'\nnvidia-smi\nexit\nEOF`
3. Training started: loss values appearing in log, decreasing over time
4. Checkpoints pushing: check `https://huggingface.co/<repo>` for new commits
5. Inference test: model generates domain-appropriate responses (not generic chat)

## Known Good Configurations

| Model | Dataset | GPU | Steps | Time | Cost |
|-------|---------|-----|-------|------|------|
| Qwen3.5-0.8B | nvidia/Nemotron-SWE-v1 (10K) | L40S 48GB | 2500 | ~3.5hr | ~$2.80 |
| Qwen3.5-0.8B | Kwai-Klear/SWE-smith-66k (15K) | L40S 48GB | 3750 | ~5hr | ~$4.00 |

## Available SWE Trace Datasets

| Dataset | Size | Split | Format |
|---------|------|-------|--------|
| nvidia/Nemotron-SWE-v1 | 59K | r2e_gym | messages |
| nebius/SWE-agent-trajectories | 80K | train | trajectories |
| Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k | 66K | train | trajectories |
| GAIR/OpenSWE | 13K | train | trajectories |
| ernie-research/MEnvData-SWE-Trajectory | 3.8K | train | trajectories |
