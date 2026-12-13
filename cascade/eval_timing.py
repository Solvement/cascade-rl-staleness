"""Shared timing and allocator telemetry for offline evaluation processes."""
from time import perf_counter


class Phase:
    """Report shared startup and per-domain allocation high water separately."""
    def __init__(self, device):
        import torch
        self.gpu = device if str(device).startswith("cuda") and torch.cuda.is_available() else None
        if self.gpu:
            torch.cuda.synchronize(self.gpu)
            torch.cuda.reset_peak_memory_stats(self.gpu)
        self.start = perf_counter()

    def end(self, tokens=None):
        import torch
        if self.gpu:
            torch.cuda.synchronize(self.gpu)
        seconds = perf_counter() - self.start
        free, total = torch.cuda.mem_get_info(self.gpu) if self.gpu else (0, 0)
        return dict(seconds=seconds, active_tokens=tokens,
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.gpu) if self.gpu else None,
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.gpu) if self.gpu else None,
                    device_used_end_bytes=total - free if self.gpu else None)
