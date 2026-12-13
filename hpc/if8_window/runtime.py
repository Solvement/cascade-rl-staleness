"""Container/worker boundary wired exclusively to an offline recording transport."""
import re
import time
from collections import deque
from dataclasses import dataclass

from .guard import bounded
from .journal import Publisher
from .policy import require
from .telemetry import CAP, GAP_NS, Observation
from .watch import Watch

DEVICE_TIMEOUT = 3
DEVICE = ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
CONTAINER = ("bash", "hpc/container.sh", "gpu", "python", "-B", "-m", "hpc.if8_window.runtime")
PROBE = ("python", "-u", "hpc/probe_cuda.py")


@dataclass(frozen=True)
class Frame:
    raw: str
    elapsed: float = 0
    status: int = 0


def mib(frame):
    require(type(frame) is Frame and frame.status == 0 and 0 <= frame.elapsed < DEVICE_TIMEOUT,
            "Device query failed or timed out")
    require(re.fullmatch(r"[1-9]\d*\r?\n?", frame.raw) and int(frame.raw) <= CAP,
            "Expected one positive device reading in MiB")
    return int(frame.raw)


class FixtureIO:
    """Record argv for review. There is intentionally no way to execute an argv."""
    def __init__(self, samples):
        self.frames = deque(samples)
        self.calls = []
        self.stopped = False

    def record(self, argv):
        require(not self.stopped, "Already stopped")
        self.calls.append(tuple(argv))

    def device(self):
        self.record(DEVICE)
        require(self.frames, "Missing device sample")
        return self.frames.popleft()


class ContainerDriver:
    """The host owns shutdown. The injected producer writes synthetic metrics only.

    A future transport must launch the worker in the existing private process group,
    observe exit and synchronize a fresh read with each trace update. Recording
    the arguments here cannot launch a container or model.
    """
    simulated = True

    def __init__(self, host, producer, io):
        require(type(io) is FixtureIO and producer.simulated is True and
                host.job.user == "alice" and host.job.jid == "101", "Local fixture only")
        self.host, self.producer, self.io = host, producer, io
        self.publisher = Publisher(host.store, host.key)
        self.batch = producer.batch
        self.trace = None
        self.model = None

    def gate(self):
        h = self.host
        Watch(h.w, h.job, h.store, h.now).inspect()

    def enter(self, stage):
        self.gate()
        self.producer.enter(stage)
        if stage != "sealed":
            self.publisher.publish(stage)

    def container(self):
        self.io.record(CONTAINER)
        self.producer.container()

    def probe(self):
        self.io.record(PROBE)
        self.producer.probe()

    def observe(self, seq):
        self.gate()
        start = time.perf_counter_ns()
        frame = bounded(self.io.device, timeout=DEVICE_TIMEOUT)
        stamp = time.perf_counter_ns()
        require(stamp - start < DEVICE_TIMEOUT * 10**9 < GAP_NS, "Slow device query")
        value = mib(frame)
        self.gate()
        return Observation(seq, stamp, value)

    def training(self, args):
        self.gate()
        require(args[:5] == ["torchrun", "--standalone", "--nproc_per_node=1", "-m", "cascade.train"]
                and args == self.batch.command(self.trace.out, self.model), "Unexpected worker argv")
        self.io.record(args)
        try:
            # For each injected poll, the local writer advances file contents. Its
            # own simulated measurement is ignored. Read the independent device tape.
            for seq, _ in enumerate(self.producer.training(args), 1):
                yield self.observe(seq)
            require(not self.io.frames, "Unconsumed device observations")
        except BaseException:
            self.io.stopped = True
            raise

    def seal(self, result):
        self.gate()
        self.publisher.publish("sealed", result)
        self.gate()


def inside(host, producer, io, code, report, out):
    from .payload import exercise
    driver = ContainerDriver(host, producer, io)
    try:
        result = exercise(driver, host, code, report, out)
        driver.seal(result)
        return result
    except BaseException:
        io.stopped = True
        if driver.trace is not None:
            (out / "draft.json").unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit("DENIED: no runtime transport")
