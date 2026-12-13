"""Exclusive progress journal. Native publishers additionally bind kernel credentials."""
import os
import threading

from .policy import require
from .watch import STAGES, Group


class Publisher:
    def __init__(self, store, key):
        self.store, self.key, self.index = store, key, 0

    def publish(self, stage, result=None):
        require(self.index < len(STAGES) and stage == STAGES[self.index]
                and (result is not None) == (stage == "sealed"), "Out-of-order progress")
        row = dict(seq=self.index, stage=stage, key=self.key, pid=os.getpid(), result=result)
        self.store.put(f"progress-{self.index}", row)
        self.index += 1
        return row


class JournalChild:
    """The starter is an injected, local fixture. Only the owner can stop its own handle.

    start() may finish after the supervisor timed out. In that case the late
    handle must be stopped by the starter thread before it can be published.
    """
    def __init__(self, store, key, fixture):
        require(getattr(fixture, "simulated", False) is True, "Only offline fixtures")
        self._initialize(store, key, fixture)

    def _initialize(self, store, key, fixture):
        self.store, self.key, self.fixture = store, key, fixture
        self.lock = threading.Lock()
        self.group = None
        self.started = self.stopped = False
        self.index = 0

    def start(self):
        with self.lock:
            require(not self.started and not self.stopped, "Repeated or cancelled start")
            self.started = True
        # POSIX uses a private session. Windows fixture is one leaf with no descendants.
        leader = self.fixture.spawn()
        try:
            group = Group(leader) if os.name == "posix" else self.fixture.leaf(leader)
        except BaseException:
            leader.kill()
            leader.wait(timeout=1)
            raise
        with self.lock:
            if not self.stopped:
                self.group = group
                return
        group.stop()

    def authenticate(self, data):
        require(data["pid"] == self.group.leader.pid, "Unexpected fixture PID")

    def progress(self):
        events = []
        while self.index < len(STAGES):
            try:
                data = self.store.read(f"progress-{self.index}")
            except FileNotFoundError:
                break
            stage = STAGES[self.index]
            require(data["key"] == self.key and
                    data["seq"] == self.index and data["stage"] == stage and
                    (data["result"] is not None) == (stage == "sealed"), "Journal mismatch")
            self.authenticate(data)
            self.index += 1
            events.append((stage, data["result"]))
        return events

    def poll(self):
        return self.group.poll()

    def stop(self):
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            group = self.group
        if group is not None:
            group.stop()
