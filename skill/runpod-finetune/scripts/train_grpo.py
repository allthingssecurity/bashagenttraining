"""
GRPO Training Script for Qwen3.5-0.8B on SWE Agent Traces
==========================================================
Uses Unsloth for efficient fine-tuning with GRPO on RunPod.
Checkpoints pushed to HuggingFace periodically.

Usage:
  python train_grpo.py --hf_token <token> --dataset nvidia/Nemotron-SWE-v1

Environment:
  RunPod A100/L40S with 48GB+ VRAM
  Docker image: runpod/pytorch:2.6.0-py3.12-cuda12.8.1-cudnn-devel-ubuntu22.04
"""

import argparse
import json
import os
import sys
from pathlib import Path

def install_deps():
    """Install dependencies if not present."""
    try:
        import unsloth
    except ImportError:
        print("Installing Unsloth + dependencies...")
        os.system("pip install -q unsloth 'trl>=0.18' datasets transformers accelerate peft")
        os.system("pip install -q huggingface_hub")

def parse_args():
    p = argparse.ArgumentParser(description="GRPO training for SWE agent")
    p.add_argument("--model", default="unsloth/Qwen3.5-0.8B", help="Base model")
    p.add_argument("--dataset", default="nvidia/Nemotron-SWE-v1", help="HF dataset with trajectories")
    p.add_argument("--local_traces", default=None, help="Path to local traces.jsonl from Mission Control")
    p.add_argument("--hf_token", required=True, help="HuggingFace token for checkpoints")
    p.add_argument("--hf_repo", default="codex-mission-control/qwen35-swe-agent", help="HF repo for checkpoints")
    p.add_argument("--max_seq_length", type=int, default=32768, help="Max sequence length")
    p.add_argument("--num_train_epochs", type=int, default=1, help="Training epochs")
    p.add_argument("--batch_size", type=int, default=1, help="Per-device batch size")
    p.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    p.add_argument("--save_steps", type=int, default=100, help="Save checkpoint every N steps")
    p.add_argument("--num_generations", type=int, default=4, help="GRPO: generations per prompt")
    p.add_argument("--max_samples", type=int, default=20000, help="Max training samples")
    p.add_argument("--resume_from", default=None, help="Resume from HF checkpoint")
    p.add_argument("--phase", default="sft", choices=["sft", "grpo"], help="Training phase")
    return p.parse_args()


# ─── Dataset preparation ────────────────────────────────────────

def prepare_nemotron_dataset(dataset_name, max_samples, local_traces=None):
    """Load and format Nemotron-SWE or similar trajectory dataset for training."""
    from datasets import load_dataset, Dataset

    print(f"Loading dataset: {dataset_name}")
    ds = load_dataset(dataset_name, split="train")
    print(f"  Raw size: {len(ds)} examples")

    # Inspect first example to understand schema
    sample = ds[0]
    print(f"  Columns: {list(sample.keys())}")

    # Format for SFT: extract instruction-response pairs from trajectories
    sft_data = []
    grpo_data = []

    for i, ex in enumerate(ds):
        if i >= max_samples:
            break

        # Handle different dataset formats
        # Nemotron-SWE format: messages list with tool calls
        messages = ex.get("messages", ex.get("conversations", []))
        if not messages:
            continue

        # Extract the trajectory as instruction-response
        # First user message = instruction, rest = trajectory
        instruction = ""
        trajectory = ""
        reward = 1.0  # Default positive for successful traces

        if isinstance(messages, list) and len(messages) >= 2:
            # Find first user message as instruction
            for msg in messages:
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
                if role in ("user", "human") and not instruction:
                    instruction = content if isinstance(content, str) else json.dumps(content)
                elif role in ("assistant", "gpt", "model"):
                    traj_content = content if isinstance(content, str) else json.dumps(content)
                    trajectory += traj_content + "\n"

        if not instruction or not trajectory:
            continue

        # Check for success/failure signals
        if ex.get("resolved", None) is False or ex.get("success", None) is False:
            reward = -1.0
        elif ex.get("resolved", None) is True or ex.get("success", None) is True:
            reward = 1.0

        sft_data.append({
            "instruction": instruction[:8000],  # Cap instruction length
            "response": trajectory[:24000],  # Cap trajectory length
        })

        grpo_data.append({
            "prompt": instruction[:8000],
            "completion": trajectory[:24000],
            "reward": reward,
        })

        if i % 5000 == 0 and i > 0:
            print(f"  Processed {i} examples...")

    # Add local Mission Control traces if provided
    if local_traces and Path(local_traces).exists():
        print(f"Adding local traces from {local_traces}")
        with open(local_traces) as f:
            for line in f:
                try:
                    trace = json.loads(line.strip())
                    if trace.get("intent") and trace.get("lesson"):
                        instruction = trace["intent"]
                        response = f"Actions: {trace.get('actions', '?')}\nFiles: {', '.join(trace.get('filesChanged', []))}\nOutcome: {trace.get('outcome', '?')}\nLesson: {trace.get('lesson', '')}"
                        reward = trace.get("score", 0.5) * 2 - 1  # Scale 0-1 to -1..1
                        sft_data.append({"instruction": instruction, "response": response})
                        grpo_data.append({"prompt": instruction, "completion": response, "reward": reward})
                except:
                    continue
        print(f"  Added {len(sft_data)} total examples with local traces")

    print(f"\nPrepared {len(sft_data)} SFT examples, {len(grpo_data)} GRPO examples")

    sft_dataset = Dataset.from_list(sft_data)
    grpo_dataset = Dataset.from_list(grpo_data)
    return sft_dataset, grpo_dataset


# ─── SFT Phase ──────────────────────────────────────────────────

def run_sft(args, sft_dataset):
    """Supervised fine-tuning on successful trajectories."""
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth.chat_templates import get_chat_template

    print("\n═══ Phase 1: SFT ═══")
    print(f"Model: {args.model}")
    print(f"Dataset: {len(sft_dataset)} examples")
    print(f"Max seq length: {args.max_seq_length}")

    model_name = args.resume_from or args.model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # Format dataset for chat template
    def format_sft(example):
        messages = [
            {"role": "system", "content": "You are an expert software engineering agent. You solve coding tasks by reasoning step-by-step, running commands, reading files, and making edits. Explain your reasoning before each action."},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    formatted = sft_dataset.map(format_sft)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        args=TrainingArguments(
            output_dir="./sft_output",
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.lr,
            fp16=False,
            bf16=True,
            logging_steps=10,
            save_steps=args.save_steps,
            save_total_limit=3,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            seed=42,
            report_to="none",
            push_to_hub=True,
            hub_model_id=f"{args.hf_repo}-sft",
            hub_token=args.hf_token,
            hub_strategy="checkpoint",
        ),
    )

    print("Starting SFT training...")
    trainer.train()

    # Save final model
    print("Saving SFT model...")
    model.save_pretrained_merged(
        "./sft_final",
        tokenizer,
        save_method="merged_16bit",
    )
    model.push_to_hub_merged(
        f"{args.hf_repo}-sft",
        tokenizer,
        save_method="merged_16bit",
        token=args.hf_token,
    )
    print(f"SFT model pushed to {args.hf_repo}-sft")
    return model, tokenizer


# ─── GRPO Phase ─────────────────────────────────────────────────

def run_grpo(args, grpo_dataset):
    """GRPO reinforcement learning on trajectory rewards."""
    from unsloth import FastLanguageModel
    from trl import GRPOTrainer, GRPOConfig
    from unsloth.chat_templates import get_chat_template

    print("\n═══ Phase 2: GRPO ═══")

    # Load the SFT model as base
    sft_model = args.resume_from or f"{args.hf_repo}-sft"
    print(f"Loading SFT base: {sft_model}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=sft_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # Format prompts for GRPO
    def format_prompt(example):
        messages = [
            {"role": "system", "content": "You are an expert software engineering agent. Solve the task step-by-step."},
            {"role": "user", "content": example["prompt"]},
        ]
        return {"prompt": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)}

    formatted = grpo_dataset.map(format_prompt)

    # Reward function using pre-computed rewards
    reward_map = {ex["prompt"][:200]: ex["reward"] for ex in grpo_dataset}

    def reward_fn(completions, prompts=None, **kwargs):
        """Return pre-computed rewards for each completion."""
        rewards = []
        for i, completion in enumerate(completions):
            # Use pre-computed reward if available, else score based on length/quality heuristics
            prompt_key = prompts[i][:200] if prompts and i < len(prompts) else ""
            r = reward_map.get(prompt_key, 0.0)
            rewards.append(float(r))
        return rewards

    config = GRPOConfig(
        output_dir="./grpo_output",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.lr * 0.1,  # Lower LR for GRPO
        bf16=True,
        logging_steps=5,
        save_steps=args.save_steps,
        save_total_limit=3,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        seed=42,
        report_to="none",
        num_generations=args.num_generations,
        max_completion_length=4096,
        push_to_hub=True,
        hub_model_id=f"{args.hf_repo}-grpo",
        hub_token=args.hf_token,
        hub_strategy="checkpoint",
    )

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted,
        reward_funcs=reward_fn,
        args=config,
    )

    print("Starting GRPO training...")
    trainer.train()

    # Save final
    print("Saving GRPO model...")
    model.save_pretrained_merged("./grpo_final", tokenizer, save_method="merged_16bit")
    model.push_to_hub_merged(f"{args.hf_repo}-grpo", tokenizer, save_method="merged_16bit", token=args.hf_token)
    print(f"GRPO model pushed to {args.hf_repo}-grpo")


# ─── Main ───────────────────────────────────────────────────────

def main():
    args = parse_args()
    install_deps()

    # Login to HF
    from huggingface_hub import login
    login(token=args.hf_token)

    # Prepare dataset
    sft_dataset, grpo_dataset = prepare_nemotron_dataset(
        args.dataset, args.max_samples, args.local_traces
    )

    if args.phase == "sft":
        run_sft(args, sft_dataset)
        print("\n✓ SFT complete. Run with --phase grpo to continue with GRPO.")
    elif args.phase == "grpo":
        run_grpo(args, grpo_dataset)
        print("\n✓ GRPO complete.")

if __name__ == "__main__":
    main()
