"""Record actual interpreter and device execution separately from Slurm allocation."""
import sys
from datetime import datetime, timezone


def mark(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def main():
    mark(f"Python started version={sys.version.split()[0]}")
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("G0 requires one visible CUDA device")
    device = torch.cuda.get_device_properties(0)
    mark(f"CUDA device={device.name} bytes={device.total_memory} torch={torch.__version__}")
    if "A100" not in device.name or not 38 <= device.total_memory / 2**30 <= 42:
        raise RuntimeError("Expected the course A100 40 GB")
    # .item() synchronizes the GPU result. This is not an optimizer step.
    value = torch.ones(1, device="cuda:0").add_(1).item()
    if value != 2:
        raise RuntimeError("CUDA probe returned an unexpected value")
    mark("CUDA probe passed")


if __name__ == "__main__":
    main()
