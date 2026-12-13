"""Isolated matched 16-step prefixes under the production 96-update schedule."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import TrainerCallback

from cascade import train


def state_hash(value):
    """Include tensor names, dtype, shape and CPU bytes, independently of storage addresses."""
    digest = hashlib.sha256()

    def add(tag, payload=b""):
        digest.update(tag.encode() + b":" + str(len(payload)).encode() + b":")
        digest.update(payload)

    def visit(x):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            add(f"{t.dtype}:{list(t.shape)}", t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            add(f"{x.dtype}:{list(x.shape)}", x.tobytes())
        elif isinstance(x, dict):
            add("dict", str(len(x)).encode())
            for k in sorted(x, key=repr):
                visit(k)
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            add(type(x).__name__, str(len(x)).encode())
            for y in x:
                visit(y)
        else:
            add(type(x).__name__, repr(x).encode())
    visit(value)
    return digest.hexdigest()


def snapshot(trainer, checkpoint):
    def pair(live, saved):
        return {"loaded": state_hash(live), "saved": state_hash(saved)}

    # Capture live RNG before disk reads. These are private checkpoints from
    # the same isolated job, never a user-supplied pickle or the S1 directory.
    live = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state())
    if torch.cuda.is_available():
        live["cuda"] = torch.cuda.get_rng_state_all()
    saved = torch.load(checkpoint / "rng_state.pth", map_location="cpu", weights_only=False)
    if set(live) != set(saved):
        raise ValueError("Unexpected RNG generators")
    if isinstance(saved.get("cuda"), torch.Tensor):
        live["cuda"], = live["cuda"]
    report = {name: pair(live[name], saved[name]) for name in live}
    report["adapter"] = pair(get_peft_model_state_dict(trainer.model, save_embedding_layers=False),
                             load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu"))
    for name, obj in (("optimizer", trainer.optimizer), ("scheduler", trainer.lr_scheduler)):
        report[name] = pair(obj.state_dict(), torch.load(checkpoint / f"{name}.pt",
                                                        map_location="cpu", weights_only=True))
    step, offset = divmod(trainer._step, trainer.accumulation)
    if offset or step != 8 or trainer.cycle_steps != 1:
        raise ValueError("Not at the step-8 rollout boundary")
    # k=1 discards the previous minibatch. Compare the resumable state, not
    # the unused Python scratch buffer left over on a continuous trajectory.
    saved_wave = train.read_rollout_state(checkpoint, trainer.run_spec, 1)
    report["rollout"] = pair(dict(spec=trainer.run_spec, step=step, buffer=None), saved_wave)
    return report


class StopAt16(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 16:
            control.should_save = True
            control.should_training_stop = True
        return control


class ProbeTrainer(train.CascadeTrainer):
    def __init__(self, *args, **kwargs):
        config = kwargs["args"]
        if config.max_steps != 16 or config.save_steps != 8:
            raise ValueError("Expected prefix length 16, save interval 8")
        config.max_steps = 96
        super().__init__(*args, **kwargs)
        self.add_callback(StopAt16())

    def record_request_seeds(self, seeds):
        self.actual_seeds = seeds

    def _sample_rollout(self, prompt_ids):
        path = Path(self.args.output_dir)
        t = self.state.global_step
        if (not 0 <= t < 16 or self.state.max_steps != 96 or self.args.seed != 100
                or self.run_spec["stage"] != "S1" or self.run_spec["k"] != 1 or len(prompt_ids) != 64):
            raise ValueError("Expected isolated S1 prefix")
        if t == 8:
            report = snapshot(self, path / "checkpoint-8")
            with (path / "before-rollout.json").open("x") as f:
                json.dump(dict(step=8, state=report, prompt_tokens_sha256=state_hash(prompt_ids),
                               policy=state_hash(self.model.state_dict())), f, sort_keys=True)
            print("Pre-step-9 equality", {k: v["loaded"] == v["saved"] for k, v in report.items()}, flush=True)
        self.actual_seeds = None
        result = super()._sample_rollout(prompt_ids)
        first = 100_000_300 + 64*t
        if self.actual_seeds != list(range(first, first + 64)):
            raise ValueError("Unexpected request seeds")
        with (path / f"requests-{t+1}.jsonl").open("x") as f:
            for i, (seed, ids, sample) in enumerate(zip(self.actual_seeds, prompt_ids, result[0], strict=True)):
                f.write(json.dumps(dict(exposure_id=64*t+i, request_seed=seed, prompt_sha256=state_hash(ids),
                                        token_ids=sample.token_ids, truncated=sample.truncated)) + "\n")
        return result


if __name__ == "__main__":
    train.CascadeTrainer = ProbeTrainer
    train.main()
