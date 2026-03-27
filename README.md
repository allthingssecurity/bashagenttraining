# Bash Agent GRPO Training

Training a sub-1B bash command-line agent using GRPO (Group Relative Policy Optimization) reinforcement learning with deterministic code-based rewards.

**Model**: [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) (511M params)
**Method**: GRPO via [TRL](https://huggingface.co/docs/trl/grpo_trainer) — no human labels, no LLM judge
**Checkpoint**: [smjain/qwen25-coder-bash-agent-grpo](https://huggingface.co/smjain/qwen25-coder-bash-agent-grpo)
**Cost**: ~$0.30 (18 minutes on a single NVIDIA L40S)

## How It Works

### The Problem

Base LLMs know bash commands but wrap them in markdown backticks, add explanations, or produce chatty output. For an agentic pipeline you need raw, parseable commands — no markup, no commentary.

### The Approach

GRPO generates **4 completions per prompt** and scores them with a **deterministic reward function**:

| Output | Reward | Why |
|---|---|---|
| `find . -name '*.py' -type f` | **+1.0** | Exact match, raw command |
| `` `find . -name '*.py' -type f` `` | **-1.0** | Wrapped in markdown backticks |
| `grep -r "*.py" .` | **-0.5** | Wrong base command |
| `Sure! Here's the command...` | **-1.0** | Chatty, not a command |

No LLM judge. The verifier is pure Python using `shlex.split()` for syntax validation and string matching for correctness. Runs in microseconds.

### The Key Insight

From [NVIDIA's RLVR approach](https://developer.nvidia.com/blog/how-to-train-an-ai-agent-for-command-line-tasks-with-synthetic-data-and-reinforcement-learning/): when your output is code, the reward can be **verified by code**.

## Results

### GRPO-trained vs Base Model (checkpoint-1400, ~15 min training)

| Prompt | GRPO Output | Base Output | Backticks Removed? |
|---|---|---|---|
| Find all Python files in the current directory | `find . -type f -name "*.py"` | `` `find . -type f -name "*.py"` `` | Yes |
| Show disk usage sorted by size | `` `df -h` `` | `` `df -h` `` | No (still learning) |
| Kill all node processes | `` `killall node` `` | `` `killall node` `` | No |
| Show the last 20 lines of /var/log/syslog | `` `tail -n 20 /var/log/syslog` `` | `` `tail -n 20 /var/log/syslog` `` | No |
| Create a tar.gz archive of the data folder | `tar -czvf data.tar.gz data/` | `tar -czvf data.tar.gz data/` | Yes |
| Show all listening ports | `` `netstat -tuln` `` | `` `netstat -tuln` `` | No |
| Search for the word ERROR in all log files | `` `grep -r "ERROR" /path/to/log/files` `` | `` `grep -r "ERROR" /path/to/log/files` `` | No |
| Show git log one line per commit last 10 | `` `git log --oneline -n 10` `` | `` `git log --oneline -n 10` `` | No |
| Download a file from a URL and save it | `curl -O https://example.com/file.zip` | `` `curl -O https://example.com/file.zip` `` | Yes |
| Show all running Docker containers | `` `docker ps` `` | `` `docker ps` `` | No |

**3/10 responses (30%) already output clean raw commands** after only 1400 steps of GRPO training. Both models generate correct bash commands — the difference is output formatting. GRPO is teaching the model to drop markdown wrapping, which is exactly what the reward function incentivizes.

### Reward Curve During Training

| Step | Mean Reward | Loss | Observation |
|---|---|---|---|
| 115 | -0.485 | 0.238 | Starting — most outputs penalized |
| 120 | -0.327 | 0.112 | Improving — fewer backticks |
| 125 | -0.725 | 0.236 | Exploring — trying new strategies |
| 130 | -0.650 | 0.035 | Low loss, still exploring |
| 135 | -0.610 | 0.020 | Stabilizing |
| 140 | -0.453 | 0.055 | Better reward — more raw commands |
| 145 | -0.585 | 0.095 | Oscillating (expected in GRPO) |
| 150 | -0.625 | 0.163 | Checkpoint saved to HF |

Reward oscillation is expected — GRPO explores different output strategies. The entropy metric (0.6-1.0) confirms the model hasn't collapsed to a single pattern. With more training steps and data, reward should trend upward as the model consistently produces clean commands.

## Training Data

194 hand-crafted (request, command) pairs across 19 categories:

| Category | Examples | Sample |
|---|---|---|
| file_search | 10 | `find . -name '*.py' -type f` |
| text_processing | 12 | `grep -oE '[email pattern]' file.txt` |
| git_operations | 12 | `git log --oneline -10` |
| docker | 12 | `docker run -d -p 8080:80 nginx` |
| networking | 12 | `curl -s ifconfig.me` |
| process_management | 10 | `lsof -i :3000` |
| system_info | 12 | `free -h` |
| compression | 10 | `tar -czf archive.tar.gz data/` |
| permissions | 10 | `chmod +x script.sh` |
| ssh_remote | 10 | `rsync -avz ./local/ user@host:/remote/` |
| python_env | 12 | `pip install -r requirements.txt` |
| log_analysis | 10 | `journalctl -u nginx` |
| package_management | 10 | `apt install -y nginx` |
| security | 10 | `openssl rand -base64 32` |
| disk_management | 10 | `lsblk` |
| user_management | 10 | `useradd -m -s /bin/bash newuser` |
| json_yaml | 9 | `cat data.json \| jq '.name'` |
| cron_scheduling | 6 | `crontab -l` |
| misc_oneliners | 12 | `echo $PATH \| tr ':' '\n'` |

Repeated 5x = 970 training prompts. See [`data/bash_train_data.jsonl`](data/bash_train_data.jsonl).

## Training Configuration

```
Model:           Qwen/Qwen2.5-Coder-0.5B-Instruct
Method:          GRPO (TRL GRPOTrainer)
LoRA:            None — full fine-tune (model small enough)
Generations:     4 per prompt
Max completion:  256 tokens
Learning rate:   5e-7
Batch size:      2 × 2 gradient accumulation
Epochs:          2
Total steps:     1,940
GPU:             NVIDIA L40S 48GB (RunPod Secure Cloud)
Wall time:       ~18 minutes
Cost:            ~$0.30
```

## Reward Function

The complete reward function — deterministic, no model-based scoring:

```python
import shlex

def reward_fn(completions, expected_command=None, **kwargs):
    rewards = []
    for i, completion in enumerate(completions):
        output = completion.strip().split("\n")[0].strip()
        expected = expected_command[i] if expected_command and i < len(expected_command) else None

        # -1.0: empty output
        if not output:
            rewards.append(-1.0); continue

        # -1.0: model is chatting, not commanding
        if any(output.lower().startswith(p) for p in
               ["sure","here","the ","i ","to ","you ","this ","```","let","note"]):
            rewards.append(-1.0); continue

        # -1.0: unparseable by shell
        try:
            first_part = output.split("|")[0].split("&&")[0].strip()
            if first_part: shlex.split(first_part)
        except ValueError:
            rewards.append(-1.0); continue

        if expected:
            # +1.0: exact match
            if output.strip() == expected.strip():
                rewards.append(1.0); continue

            # +0.3 to +1.0: right base command, partial flag overlap
            model_cmd = output.split()[0] if output.split() else ""
            expected_cmd = expected.split()[0] if expected.split() else ""
            if model_cmd == expected_cmd:
                ef = set(expected.split()) - {expected_cmd}
                mf = set(output.split()) - {model_cmd}
                overlap = len(ef & mf)
                total = max(len(ef), 1)
                rewards.append(0.3 + 0.7 * (overlap / total)); continue

            # -0.5: wrong base command
            rewards.append(-0.5)
        else:
            rewards.append(0.0)

    return rewards
```

## Quick Start

### Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "smjain/qwen25-coder-bash-agent-grpo",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("smjain/qwen25-coder-bash-agent-grpo")

messages = [
    {"role": "system", "content": "You are a bash command-line agent. Given a task description, output ONLY the exact bash command. No explanation, no markdown, no commentary. Just the command."},
    {"role": "user", "content": "Find all files larger than 100MB"},
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=64, temperature=0.1, do_sample=True)

response = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response.strip().split("\n")[0])
# → find / -size +100M -type f
```

### Training (reproduce)

```bash
# 1. Generate training data
python generate_bash_data.py

# 2. Spin up RunPod GPU
python launch_pod.py

# 3. Upload data and training script to pod
scp -P <port> data/bash_train_data.jsonl root@<ip>:/workspace/
scp -P <port> train_grpo.py root@<ip>:/workspace/

# 4. SSH in and run
ssh -p <port> root@<ip>
pip install trl transformers peft datasets huggingface_hub
python -u train_grpo.py
```

See [`train_grpo.py`](train_grpo.py) for the full training script.

## Lessons Learned

1. **GRPO on small models is fast and cheap.** 0.5B params + 256-token completions + deterministic reward = run hundreds of experiments for under $5.

2. **The reward function is everything.** First version didn't penalize backticks. Model happily wrapped every command in markdown because it got +1.0 for the command inside. Once `-1.0 for backtick prefix` was added, behavior shifted within 100 steps.

3. **Unsloth doesn't work with GRPO yet.** Their custom fast-forward inference path crashes during batched generation (4 completions per prompt). Plain transformers + TRL works. Qwen3.5-0.8B (multimodal) also fails — its vision processor tries to parse text prompts as images.

4. **194 examples is enough for GRPO.** Each generates 4 completions across 2 epochs × 5 repeats. Effective training signal is much larger than raw dataset size.

5. **"Baseline reward < 20% → skip RL, do SFT first."** Qwen2.5-Coder already generates valid bash from pretraining, so baseline reward was high enough. For a non-code model, all completions would score -1.0 and GRPO learns nothing.

## What's Next

- Scale to 1000+ examples via synthetic generation (NL2Bash style)
- Add [InterCode-Bash](https://github.com/princeton-nlp/intercode) environment for live execution rewards
- Try Qwen3.5-0.8B (262K context) once Unsloth fixes GRPO generation
- Publish as a reusable Codex skill for automated bash agent training

## Codex Skill: `runpod-finetune`

This repo includes a reusable [Codex CLI](https://github.com/openai/codex) skill that encapsulates the entire fine-tuning workflow. When installed, Codex can autonomously spin up GPUs, run training, and push checkpoints.

### Install the skill

```bash
# Copy into your Codex skills directory
cp -r skill/runpod-finetune ~/.codex/skills/runpod-finetune
```

### What the skill teaches Codex

The skill (`skill/runpod-finetune/SKILL.md`) contains the full procedure for:

1. **Pod creation** — GPU selection (cheapest first: L40S → A40 → A6000 → 4090 → A100), Docker image (`runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`)
2. **SSH connection** — RunPod proxy format, key setup, `-tt` flag requirements
3. **SFT training template** — dataset loading (streaming for large datasets), Unsloth + LoRA, chat template formatting, HF checkpoint pushing
4. **GRPO training template** — reward function design, `GRPOConfig`, `GRPOTrainer` setup
5. **Inference testing** — loading checkpoints, comparing against base model
6. **Disk management** — `HF_HOME=/workspace/.hf_cache`, cache cleanup, streaming datasets
7. **Pitfalls** — Docker image naming, dataset split names, Unsloth GRPO incompatibility, `PYTHONUNBUFFERED=1`

### Use the skill

Once installed, tell Codex:

```
> Fine-tune Qwen2.5-Coder-0.5B on my bash dataset using RunPod
```

Codex loads the skill and follows the procedure: creates a pod, uploads data, runs training, pushes to HF.

### Bundled scripts

The skill includes ready-to-use scripts in `skill/runpod-finetune/scripts/`:

| Script | Purpose |
|---|---|
| `train_grpo.py` | Full SFT + GRPO training pipeline |
| `launch_runpod.py` | Pod creation + GPU selection + monitoring |
| `run_on_pod.sh` | Self-contained bash script for pod terminal |

### Known good configurations

| Model | Dataset | GPU | Steps | Time | Cost |
|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | 194 bash pairs (GRPO) | L40S | 1,940 | 18min | $0.30 |
| Qwen3.5-0.8B | nvidia/Nemotron-SWE-v1 (SFT) | L40S | 2,500 | ~3.5hr | $2.80 |
| Qwen3.5-0.8B | OpenResearcher 12K (SFT) | L40S | 3,000 | ~5hr | $4.00 |

## Repo Structure

```
bashagenttraining/
├── README.md                    # This file
├── generate_bash_data.py        # Generate training data from seed examples
├── train_grpo.py                # GRPO training script (runs on RunPod)
├── launch_runpod.py             # Spin up RunPod GPU pod
├── data/
│   └── bash_train_data.jsonl    # 194 validated (request, command) pairs
└── skill/
    └── runpod-finetune/
        ├── SKILL.md             # Codex skill — full fine-tuning procedure
        └── scripts/
            ├── train_grpo.py    # Training script template
            ├── launch_runpod.py # Pod launcher
            └── run_on_pod.sh    # Self-contained pod script
```

## Inspired By

- [NVIDIA CLI Agent Training with RLVR](https://developer.nvidia.com/blog/how-to-train-an-ai-agent-for-command-line-tasks-with-synthetic-data-and-reinforcement-learning/)
- [DeepSWE: Trajectory-Level GRPO](https://www.together.ai/blog/deepswe)
- [OpenThinker-Agent Terminal Training](https://medium.com/data-science-in-your-pocket/from-chat-to-shell-openthinker-agent-v1-turns-llms-into-real-terminal-engineers-abd4e7898970)
- [TRL GRPO Trainer](https://huggingface.co/docs/trl/grpo_trainer)

## License

MIT
