"""e454 deterministic comparison. Two fresh processes, one frozen input archive."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from hpc import fixed_backward as fixed
from hpc.backward_compare import assess, read
from hpc.fixed_backward import need, state_hash, file_sha256

ORIGINAL = Path("../fixed-grad-1/runs/backward-76564")
OUT = Path("runs/control-76564")
FROZEN = OUT/"frozen-old.pt"
CODE = "8b2ff1d0de82002a7884e4f21207bbe71d84de7537a4efaff67c66ee3cb474b0"


def record(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


class Audit:
    """Read-only checks after each backward, before the next microbatch."""
    def begin(self, indices):
        self.indices = list(indices)
        self.seen, self.total, self.by_batch = [], {}, []
        self.per_token, self.dapo = [], None

    def forward(self, model, batch):
        # Inspect the operator the model actually dispatched. No extra forward pass.
        with torch.autograd.profiler.profile(use_cuda=False, record_shapes=False) as trace:
            result = fixed.token_logps(model, batch, entropy=True)
        self.attention_ops = sorted({evt.name for evt in trace.function_events
                                     if "scaled_dot_product" in evt.name})
        need("aten::_scaled_dot_product_attention_math" in self.attention_ops,
             f"Expected SDPA math, observed {self.attention_ops}")
        return result

    @torch.no_grad()
    def observe(self, batch, current, num, loss, incoming, params):
        i = self.indices[len(self.seen)]
        D = batch["dapo_tokens"]
        need(batch["exposure_ids"] == [192+2*i, 193+2*i] and D > 0
             and self.dapo in (None, D) and batch["reference"] is None
             and torch.equal(batch["old"], batch["sampling"]), "Control input drift")
        self.dapo = D
        self.seen.append(i)
        self.by_batch.append(loss.item())
        # Independent beta=0, unit correction calculation in FP64, using
        # the observed log probabilities, without calling token_objective.
        delta = current.double()-batch["old"].double()
        ratio, adv = delta.exp(), batch["advantages"].double()
        reference = -torch.minimum(ratio*adv, torch.clamp(ratio, 0.8, 1.2)*adv)
        need(reference.numel() == num.numel() and torch.isfinite(reference).all(), "Token coverage")
        self.per_token.extend(reference.cpu().tolist())
        differences = []
        for name, param in params.items():
            part = incoming[name]
            need(part.dtype == param.grad.dtype and part.shape == param.grad.shape, "Gradient metadata")
            if name not in self.total:
                self.total[name] = part.clone()
            else:
                self.total[name].add_(part)
            if state_hash(self.total[name]) != state_hash(param.grad):
                differences.append(name)
        return dict(attention_ops=self.attention_ops,
                    manual=dict(changed_parameters=sorted(differences), count=len(params),
                                numerator_hash=state_hash(num), reference_hash=state_hash(reference)))

    def finish(self):
        need(self.indices == self.seen, "Wrong accumulation order")
        if len(self.indices) > 1:
            need(self.indices == list(range(32)) and len(self.per_token) == self.dapo, "Missing token")
        ref = math.fsum(self.per_token)/self.dapo
        observed = math.fsum(self.by_batch)
        summary = dict(order=self.seen, tokens=len(self.per_token), denominator=self.dapo,
                       reference=ref, observed=observed, delta=observed-ref,
                       dtypes=sorted({str(v.dtype) for v in self.total.values()}),
                       manual_gradient=state_hash({k: state_hash(v) for k, v in self.total.items()}))
        self.total.clear()
        return dict(audit=summary)


def check_reference(digest):
    need(file_sha256(ORIGINAL/"report.json") == digest, "Wrong A0 manifest")
    ref, rows = read(ORIGINAL)
    need(ref["job"] == "77127" and ref["code_sha256"] == CODE and ref["source_sha256"] == fixed.PINS
         and ref["torch"] == torch.__version__ and ref["attention"] == "sdpa", "A0 stack")
    changes = assess(ORIGINAL)
    need(changes["within"] or changes["reduction_instability"], "A0 identical. Stop for review")
    for item in changes["within"] + changes["single_vs_ordered"]:
        need(not any(k in ("inputs", "rng_before", "rng_after", "forward", "loss_hash")
                     for k in item["changes"]), "A0 controls or forward differed")
    return ref, rows


def run(action, digest):
    ref, rows = check_reference(digest)
    if action == "capture":
        OUT.mkdir(exist_ok=False)
        need(not torch.are_deterministic_algorithms_enabled(), "Capture requires original settings")
    else:
        need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Missing CUBLAS configuration")
        torch.use_deterministic_algorithms(True, warn_only=False)
    model, batches, rng, policy = fixed.load_experiment()
    need(model.config._attn_implementation == ref["attention"] and policy == ref["frozen"]["policy"]
         and torch.cuda.get_device_name(0) == ref["device"], "Model or hardware changed")
    if action == "capture":
        fixed.freeze_old(model, batches)
    else:
        seal = json.loads((OUT/"capture.json").read_bytes())
        need(seal["sha256"] == file_sha256(FROZEN) and seal["A0"] == digest, "Wrong input archive")
        old = torch.load(FROZEN, map_location="cpu", weights_only=True)
        for b, x in zip(batches, old, strict=True):
            b.update(old=x, sampling=x.clone())
    observed = state_hash(batches)
    print("A0 inputs", ref["frozen"]["inputs"], "observed", observed, flush=True)
    need(observed == ref["frozen"]["inputs"] and all(
        state_hash(b) == rows["ordered", 1][i]["inputs"] for i, b in enumerate(batches)),
        "Old, sampling or other inputs changed")
    if action == "capture":
        with FROZEN.open("xb") as f:
            torch.save([b["old"] for b in batches], f)
        record(OUT/"capture.json", dict(sha256=file_sha256(FROZEN), A0=digest, inputs=observed))
        return
    with sdpa_kernel(SDPBackend.MATH):
        flags = {name: getattr(torch.backends.cuda, name+"_sdp_enabled")()
                 for name in ("math", "flash", "mem_efficient", "cudnn")}
        need(flags == dict(math=True, flash=False, mem_efficient=False, cudnn=False),
             "Unexpected SDPA dispatch")
        record(OUT/"settings.json", dict(backend=flags, deterministic=torch.are_deterministic_algorithms_enabled(),
               workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"], torch=torch.__version__, cuda=torch.version.cuda,
               implementation=model.config._attn_implementation, A0=digest, code=file_sha256(Path(__file__)),
               observer=file_sha256(Path(fixed.__file__)), job=os.environ["SLURM_JOB_ID"]))
        result = fixed.experiment(model, batches, rng, OUT, policy, observer=Audit())
    need(result["frozen"] == ref["frozen"], "Different initial state")
    result.update(tokens=batches[0]["dapo_tokens"], job=os.environ["SLURM_JOB_ID"],
                  source_sha256=fixed.PINS, device=torch.cuda.get_device_name(0),
                  max_allocated=torch.cuda.max_memory_allocated(), max_reserved=torch.cuda.max_memory_reserved())
    record(OUT/"report.json", result)
    record(OUT/"comparison.json", assess(OUT, ORIGINAL))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "control"))
    parser.add_argument("reference_sha256")
    args = parser.parse_args()
    try:
        run(args.action, args.reference_sha256)
    except Exception as error:
        if OUT.is_dir():
            record(OUT/(args.action+"-error.json"), dict(error=type(error).__name__, message=str(error)))
        raise
