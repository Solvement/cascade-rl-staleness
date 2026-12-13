"""Linux-only progress channel. No PID inferred from a writable file or namespace."""
import json
import os
import select
import socket
import struct
import sys
import time
from pathlib import Path

from .guard import digest
from .journal import JournalChild, Publisher
from .native import _spawn
from .policy import require
from .watch import STAGES

UCRED = struct.Struct("3i")


def sender(ancillary, flags):
    require(not flags and len(ancillary) == 1, "Missing or truncated peer credentials")
    level, kind, raw = ancillary[0]
    require(level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS and
            len(raw) == UCRED.size, "Unexpected control message")
    return UCRED.unpack(raw)


def process_identity(peer, inner, pgid):
    """SCM_CREDENTIALS is translated by the kernel into the receiver's PID namespace."""
    pid, uid, gid = peer
    require(pid > 1 and type(inner) is int and inner > 0 and
            (uid, gid) == (os.getuid(), os.getgid()), "Unexpected sender")
    proc = Path("/proc") / str(pid)

    def birth():
        # /proc/PID/stat field 22, after the last ')' of the comm field.
        return int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])

    ticks = birth()
    status = (proc / "status").read_text().splitlines()
    line, = (line for line in status if line.startswith("NSpid:"))
    ns = [int(n) for n in line.split()[1:]]
    require(ns and ns[0] == pid and ns[-1] == inner and
            pgid > 1 and pgid != os.getpgrp() and os.getpgid(pid) == os.getsid(pid) == pgid
            and ticks > 0 and birth() == ticks, "Publisher outside private session or PID reused")
    return pid, ticks, inner, uid, gid, pgid


class BoundPublisher(Publisher):
    def __init__(self, store, key, channel):
        super().__init__(store, key)
        self.channel = channel
        channel.set_inheritable(False)  # no probe or torchrun descendant gets a copy
        channel.settimeout(5)

    def publish(self, stage, result=None):
        row = super().publish(stage, result)
        packet = digest(row).encode("ascii")
        require(self.channel.send(packet) == len(packet) and self.channel.recv(65) == packet,
                "Host absent or progress not acknowledged")


class Container(JournalChild):
    """Private process group. The socketpair must survive the exact exec chain."""
    def __init__(self, host, layout, hello):
        self._initialize(host.store, host.key, self)
        self.layout = layout
        self.hello = json.dumps(hello, allow_nan=False).encode()
        require(0 < len(self.hello) < 65536, "Invalid startup record")
        self.bound_peer = self.channel = None
        self.receipts = []

    def spawn(self):
        require(sys.platform == "linux" and hasattr(socket, "SCM_CREDENTIALS"),
                "Linux sender verification unavailable")
        self.channel, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with writer:
            self.channel.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
            self.channel.settimeout(0.5)
            fd = writer.fileno()
            require(self.channel.send(self.hello) == len(self.hello), "Startup channel")
            return _spawn(self.layout.argv(fd), pass_fds=(fd,), start_new_session=True,
                          cwd=self.layout.scratch, env=self.layout.environment())

    def wait(self, delay):
        if self.channel is None:  # still waiting for first RUNNING, no group yet
            time.sleep(delay)
        else:
            select.select([self.channel], [], [], delay)

    def poll(self):
        status = super().poll()
        if status == 0:
            try:
                os.killpg(self.group.pgid, 0)
            except ProcessLookupError:
                return 0
            raise RuntimeError("Container exited with remaining group members")
        return status

    def authenticate(self, data):
        raw, ancillary, flags, _ = self.channel.recvmsg(65, socket.CMSG_SPACE(UCRED.size))
        require(raw == digest(data).encode("ascii"), "Unbound journal record")
        current = process_identity(sender(ancillary, flags), data["pid"], self.group.pgid)
        if self.bound_peer is None:
            self.bound_peer = current
        require(current == self.bound_peer, "Changed journal writer")
        receipt = dict(key=self.key, process=current, digest=raw.decode())
        self.store.put(f"peer-{self.index}", receipt)
        self.receipts.append(receipt)
        require(self.channel.send(raw) == len(raw), "Acknowledgement failed")

    def progress(self):
        # Don't assume the NFS record becomes visible at the instant of send.
        # The peer remains alive until ACK, so the next outer tick can retry a cache miss.
        if self.index == len(STAGES) or not select.select([self.channel], [], [], 0)[0]:
            return []
        events = super().progress()
        if not events:
            time.sleep(.05)  # readable socket and stale NFS negative lookup
        elif events[-1][0] == "sealed":
            # Only the host can add the observed peer transcript to the candidate.
            # The CPU's terminal countersignature covers its digest via pending.
            stage, result = events[-1]
            require("peer_chain" not in result and len(self.receipts) == len(STAGES),
                    "Missing or injected peer evidence")
            events[-1] = stage, dict(result, peer_chain=digest(self.receipts))
        return events

    def close(self):
        if self.channel is not None:
            self.channel.close()


def verify_chain(store, key, result):
    """Reconcile after terminal states. The ephemeral socket is not an approval token."""
    peer, rows, receipts = None, [], []
    for index, stage in enumerate(STAGES):
        row, auth = store.record(f"progress-{index}"), store.record(f"peer-{index}")
        peer = peer or auth["process"]
        require(auth["key"] == row["key"] == key and auth["digest"] == digest(row)
                and auth["process"] == peer and len(peer) == 6 and row["pid"] == peer[2]
                and row["seq"] == index and row["stage"] == stage, "Progress peer mismatch")
        rows.append(row)
        receipts.append(auth)
    require(all(row["result"] is None for row in rows[:-1]) and
            "peer_chain" not in rows[-1]["result"] and
            dict(rows[-1]["result"], peer_chain=digest(receipts)) == result, "Changed container result")


if __name__ == "__main__":
    raise SystemExit("DENIED: no container entry")
