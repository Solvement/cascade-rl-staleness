"""Host inventory before guard creation. Container preflight rehashes frozen inputs."""
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

from . import artifacts, replay
from .guard import bounded
from .policy import ACCOUNT, CPU, SKEW, Refused, require


@dataclass(frozen=True)
class Layout:
    code: Path
    scratch: Path
    image: Path
    overlay: Path

    def model(self):
        spec = json.loads((self.code / "cascade/qwen3.json").read_bytes())
        return (self.scratch / ".cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots"
                / spec["revision"])

    def paths(self):
        for path in (self.code, self.scratch, self.image, self.overlay):
            require(path.is_absolute() and path.resolve(strict=True) == path
                    and not any(s in str(path)[len(path.drive):] for s in (":", ",", "\n")),
                    "Unsafe bind path")
        require(not (self.scratch.is_relative_to(self.code) or self.code.is_relative_to(self.scratch)),
                "Separate code from working data")
        yield self.image
        yield self.overlay
        for line in (self.code / "hpc/data.sha256").read_text().splitlines():
            _, name = line.split()
            require(name.startswith("data/") and ".." not in Path(name).parts, "Invalid data file")
            yield self.scratch / name
        model = self.model()
        names = json.loads((self.code / "cascade/qwen3.json").read_bytes())["sha256"]
        require(not (model / "adapter_config.json").exists()
                and not {p.name for p in model.iterdir()
                         if p.name.endswith((".json", ".bin", ".safetensors", ".jinja"))} - names.keys(),
                "Unpinned model metadata or weights")
        for name in sorted(names):
            require(Path(name).name == name, "Invalid weight path")
            yield model / name

    def metadata(self):
        identities = {}
        for path in self.paths():
            st = path.stat()
            identities[str(path)] = (str(path.resolve(strict=True)), st.st_dev, st.st_ino,
                                     st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        return identities

    def argv(self, fd):
        # A dedicated fresh scratch root. Never place mutable outputs in verify_tree().
        # Keep the audited working-directory layout for the frozen trainer.
        require(type(fd) is int and fd > 2, "Missing publisher socket")
        args = ["singularity", "exec", "--nv", "--pwd", str(self.scratch),
                "--bind", str(self.scratch), "--bind", f"{self.code}:{self.code}:ro"]
        for name in ("hpc", "cascade", "data", ".cache/huggingface/hub"):
            src = self.code if name in ("hpc", "cascade") else self.scratch
            args.extend(("--bind", f"{src/name}:{self.scratch/name}:ro"))
        return (*args, "--overlay", f"{self.overlay}:ro", str(self.image), "bash", "-ec",
                'source /ext3/env.sh; exec "$@"', "bash", "python", "-B", "-m",
                "hpc.if8_window.worker", str(fd))

    def environment(self):
        root = self.scratch
        cache = root / ".cache"
        # No inherited PYTHONPATH, overlay or bind overrides.
        keep = {"PATH", "HOME", "LANG", "USER", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID",
                "SLURM_JOB_PARTITION", "SLURM_RESTART_COUNT", "SLURM_JOB_ACCOUNT"}
        return dict({k: v for k, v in os.environ.items() if k in keep},
                    SCRATCH_DIR=str(root), XDG_CACHE_HOME=str(cache), TMPDIR=str(root/"tmp"),
                    NLTK_DATA=str(root/"nltk_data"), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                    PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", VLLM_USE_V1="0",
                    HF_HUB_DISABLE_XET="1", HF_HOME=str(cache/"huggingface"),
                    TORCH_HOME=str(cache/"torch"), PIP_CACHE_DIR=str(cache/"pip"),
                    TRITON_CACHE_DIR=str(cache/"triton"), HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")


@dataclass(frozen=True)
class Inventory:
    layout: Layout
    archive: str
    pins: dict
    identities: dict
    finished: float
    portal: tuple

    def _window(self, window):
        require(self.archive == window.package_sha and math.isfinite(self.finished)
                and 0 < self.finished + SKEW < window.t0, "Hashing not completed before guard")
        owner, jid, submitted = self.portal
        require(owner == window.cpu.user and int(jid) < int(window.cpu.jid)
                and 0 < submitted < window.t0, "Changed portal registration")

    def check_host(self, window):
        self._window(window)
        require(self.layout.metadata() == self.identities, "Mount or input changed")

    def check_container(self, window):
        # No host inode, device number, .sif or overlay lookup here. The
        # original batch preflight and trainer must still read the actual bytes.
        self._window(window)
        root = self.layout.scratch
        require(Path.cwd() == root, "Unexpected container directory")
        for path in (self.layout.code, root/"hpc", root/"cascade", root/"data",
                     root/".cache/huggingface/hub", self.layout.model()):
            require(path.is_dir() and not path.is_symlink() and
                    os.statvfs(path).f_flag & os.ST_RDONLY, "Missing read-only container mount")


def _portal_records():
    # Must come from an independent registration and fresh controller reads.
    # In particular, an environment and a caller-supplied job ID are not proof.
    raise Refused("DENIED: no trusted portal registration and live queue")


def _current_portal():
    registration, measured, queue, control = bounded(_portal_records)
    owner, jid, submitted = registration
    now = time.time()
    require(owner and jid.isdigit() and int(jid) > 0 and type(submitted) is int
            and 0 <= now - measured <= 30 and replay.personal_queue(queue, owner) == (jid,),
            "Expected exactly one freshly verified registered portal")
    job = replay.job(control, require_alloc=True)
    require(job.user == owner and job.jid == jid and job.submit == submitted
            and job.account == ACCOUNT and job.partition == CPU and job.name == "ood-jupyter"
            and job.nodes == 1 and job.gpus == job.restart == 0 and job.phase == "RUNNING"
            and 0 < job.submit <= job.start <= now + SKEW and now + SKEW < job.end,
            "Unexpected portal identity, resources or state")
    env = os.environ
    require(env.get("SLURM_JOB_ID") == env.get("SLURM_JOBID", jid) == jid
            and env.get("SLURM_JOB_ACCOUNT") == ACCOUNT and env.get("SLURM_JOB_PARTITION") == CPU
            and env.get("SLURM_JOB_NAME") == job.name and env.get("SLURM_JOB_USER") == owner
            and env.get("SLURM_RESTART_COUNT", "0") == "0" and not env.get("SLURM_JOB_GPUS")
            and env.get("SLURM_GPUS_ON_NODE", "0") == "0", "Wrong portal process")
    return registration, job.start


def before_window(layout, report, trusted):
    portal = _current_portal()
    before = layout.metadata()
    pins = artifacts.inspect(layout.code, report, layout.scratch, layout.image, layout.overlay, trusted)
    require(before == layout.metadata(), "Changed while hashing")
    require(_current_portal() == portal, "Portal changed during hashing")
    return Inventory(layout, report["tar_sha256"], pins, before, time.time(), portal[0])


def site_inputs():
    # Only a site-protected immutable inventory and confirmed read-only mounts
    # could back this interface. Do not accept user-written JSON, env or a flag.
    raise Refused("DENIED: no verified immutable site inventory or mounts")


if __name__ == "__main__":
    raise SystemExit("DENIED: no site inventory entry")
