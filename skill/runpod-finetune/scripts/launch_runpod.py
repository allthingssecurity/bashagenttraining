"""
Launch RunPod GPU pod for GRPO training.
Spins up an A100/L40S, runs training, pushes checkpoints to HF.
"""

import runpod
import time
import sys

RUNPOD_API_KEY = "YOUR_RUNPOD_API_KEY"
HF_TOKEN = "YOUR_HF_TOKEN"
HF_REPO = "smjain/qwen35-swe-agent"

# Training script to run on the pod
TRAIN_SCRIPT = """#!/bin/bash
set -e

echo "=== Setting up training environment ==="
apt-get update -qq && apt-get install -y -qq git > /dev/null 2>&1

echo "=== Installing Python packages ==="
pip install -q unsloth "trl>=0.18" datasets transformers accelerate peft huggingface_hub

echo "=== Downloading training script ==="
cat > /workspace/train_grpo.py << 'TRAINEOF'
{train_script_content}
TRAINEOF

echo "=== Starting SFT Phase ==="
python /workspace/train_grpo.py \\
    --model "unsloth/Qwen3.5-0.8B" \\
    --dataset "nvidia/Nemotron-SWE-v1" \\
    --hf_token "{hf_token}" \\
    --hf_repo "{hf_repo}" \\
    --max_seq_length 32768 \\
    --batch_size 1 \\
    --grad_accum 4 \\
    --lr 5e-6 \\
    --save_steps 100 \\
    --max_samples 20000 \\
    --phase sft \\
    --num_train_epochs 1

echo "=== Starting GRPO Phase ==="
python /workspace/train_grpo.py \\
    --model "unsloth/Qwen3.5-0.8B" \\
    --dataset "nvidia/Nemotron-SWE-v1" \\
    --hf_token "{hf_token}" \\
    --hf_repo "{hf_repo}" \\
    --max_seq_length 32768 \\
    --batch_size 1 \\
    --grad_accum 4 \\
    --lr 5e-7 \\
    --save_steps 100 \\
    --max_samples 20000 \\
    --phase grpo \\
    --num_train_epochs 1

echo "=== TRAINING COMPLETE ==="
echo "Models pushed to:"
echo "  SFT:  https://huggingface.co/{hf_repo}-sft"
echo "  GRPO: https://huggingface.co/{hf_repo}-grpo"
"""


def read_train_script():
    """Read the training script content."""
    import os
    script_path = os.path.join(os.path.dirname(__file__), "train_grpo.py")
    with open(script_path) as f:
        return f.read()


def find_best_gpu():
    """Find cheapest available GPU with >= 40GB VRAM."""
    gpus = runpod.get_gpus()
    # Preference order: L40S, A40, A100 80GB, RTX 4090 (24GB might be tight)
    preferred = [
        "NVIDIA L40S",
        "NVIDIA A40",
        "NVIDIA A100 80GB PCIe",
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA RTX A6000",
        "NVIDIA GeForce RTX 4090",
    ]
    available = {g["id"]: g for g in gpus}
    for pref in preferred:
        if pref in available:
            return pref
    # Fallback: any GPU with >= 40GB
    for g in gpus:
        if g.get("memoryInGb", 0) >= 40:
            return g["id"]
    # Last resort
    return "NVIDIA GeForce RTX 4090"


def launch():
    runpod.api_key = RUNPOD_API_KEY

    train_content = read_train_script()
    # Escape for bash heredoc
    train_content_escaped = train_content.replace("'", "'\\''")

    script = TRAIN_SCRIPT.format(
        train_script_content=train_content_escaped,
        hf_token=HF_TOKEN,
        hf_repo=HF_REPO,
    )

    gpu_type = find_best_gpu()
    print(f"Selected GPU: {gpu_type}")
    print(f"HF Repo: {HF_REPO}")
    print(f"Dataset: nvidia/Nemotron-SWE-v1")
    print()

    print("Creating RunPod pod...")
    pod = runpod.create_pod(
        name="qwen35-grpo-training",
        image_name="runpod/pytorch:2.6.0-py3.12-cuda12.8.1-cudnn-devel-ubuntu22.04",
        gpu_type_id=gpu_type,
        gpu_count=1,
        volume_in_gb=50,
        container_disk_in_gb=20,
        min_vcpu_count=4,
        min_memory_in_gb=32,
        docker_args=f'bash -c "{script.replace(chr(10), " && ")}"',
        # Use spot/community for cheaper pricing
        cloud_type="COMMUNITY",
    )

    pod_id = pod["id"]
    print(f"\nPod created: {pod_id}")
    print(f"  GPU: {gpu_type}")
    print(f"  Status: {pod.get('desiredStatus', '?')}")
    print(f"\nMonitor at: https://www.runpod.io/console/pods/{pod_id}")
    print(f"Checkpoints at: https://huggingface.co/{HF_REPO}-sft")
    print()

    # Monitor status
    print("Monitoring pod status (Ctrl+C to stop monitoring, pod keeps running)...")
    try:
        while True:
            time.sleep(30)
            status = runpod.get_pod(pod_id)
            runtime = status.get("runtime", {})
            uptime = runtime.get("uptimeInSeconds", 0)
            gpu_util = runtime.get("gpus", [{}])[0].get("gpuUtilPerc", "?")
            cost = status.get("costPerHr", "?")
            print(f"  [{uptime//60}min] GPU: {gpu_util}% | Cost: ${cost}/hr | Status: {status.get('desiredStatus','?')}")
    except KeyboardInterrupt:
        print("\nStopped monitoring. Pod still running.")
        print(f"To stop: python -c \"import runpod; runpod.api_key='{RUNPOD_API_KEY}'; runpod.stop_pod('{pod_id}')\"")
        print(f"To terminate: python -c \"import runpod; runpod.api_key='{RUNPOD_API_KEY}'; runpod.terminate_pod('{pod_id}')\"")


if __name__ == "__main__":
    launch()
