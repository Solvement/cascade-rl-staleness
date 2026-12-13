"""No-update teardown check inside the single isolated twin allocation."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from cascade import train
from cascade.v0_cleanup import close_engine


if __name__ == "__main__":
    train.configure_vllm()
    base = Path(sys.argv[1])
    train.require_pinned_source(base, train.model_fingerprint(base))
    args = SimpleNamespace(per_device_train_batch_size=2, seed=100, vllm_gpu_memory_utilization=0.30)
    owner = SimpleNamespace(args=args, max_prompt_length=1024, max_completion_length=2048, accumulation=32)
    torch.cuda.set_device(0)
    torch.distributed.init_process_group(backend="nccl")
    owner.llm = train.CascadeTrainer._make_vllm(owner, str(base))
    close_engine(owner)
    if torch.distributed.is_initialized():
        raise RuntimeError("Unexpected live process group")
