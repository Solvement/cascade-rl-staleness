"""Offline. No subprocess reaches a scheduler."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hpc import g0_segment as g


class SegmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        g.ROOT.parent.mkdir()
        model = Path("runs/diagnostic-merged")
        model.mkdir(parents=True)
        (model / "merge.json").write_text("{}")
        self.clock = 1800000000
        self.deadline = self.clock + 10800
        self.end = self.clock + 14400
        self.eligible = self.clock + 240
        self.calls = []
        self.run = iter([])
        self.other = ""
        self.wrong = False
        self.plan = dict(created=self.clock, deadline=self.deadline, jupyter="74903", exclude="b-19-[85,91]",
                         estimate="to start at " + g.stamp(self.eligible))
        g.PLAN.write_text(json.dumps(self.plan))
        for p in (patch.dict(os.environ, USER="example", SLURM_JOB_ID="80"),
                  patch.object(g, "call", self.command), patch.object(g, "now", lambda: self.clock),
                  patch.object(g.time, "sleep", self.tick)):
            p.start()
            self.addCleanup(p.stop)

    def tick(self, seconds):
        self.clock += seconds

    def command(self, tool, *args):
        self.calls.append((tool, *args))
        if tool == "squeue":
            return "80|n2c48m24|E0-guard|R\n74903|n2c48m24|ood-jupyter|R" + self.other
        if tool == "sbatch":
            return "81;slurm-cloud"
        if tool == "scancel":
            self.assertEqual(args[-1], "81")
            self.assertIn("--state=PENDING", args)
            self.assertIn("--ctld", args)
            return ""
        if tool == "sacct":
            return "81|c12m85-a100-1|E0-diagnostics|REQUEUED"
        if tool != "scontrol":
            self.fail(f"Unexpected command {tool}")
        jid = args[2]
        common = f"JobId={jid} UserId=example(5) Account={g.ACCOUNT}"
        if jid == "80":
            return (f"{common} JobName=E0-guard Partition={g.CPU} JobState=RUNNING Restarts=0 "
                    f"EndTime={g.stamp(self.end)}")
        self.assertEqual(jid, "81")
        state = next(self.run)
        if state == "ERROR":
            raise subprocess.CalledProcessError(1, tool)
        if state == "SIGNAL":
            raise InterruptedError()
        if state == "EXPIRED":
            self.clock = self.deadline - g.WALL
            state = "PENDING"
        if state == "RUNNING":
            Path("logs/81.out").write_text("first line, keep guarding")
        restarts = int(state == "RETRY")
        if restarts:
            state = "PENDING"
        if self.wrong:
            common = common.replace("JobId=81", "JobId=79")
        return (f"{common} JobName=E0-diagnostics Partition={g.PART} JobState={state} Restarts={restarts} "
                f"Deadline={g.stamp(self.deadline)} EligibleTime={g.stamp(self.eligible)} "
                f"StartTime={g.stamp(self.eligible)} EndTime={g.stamp(self.eligible + 3600)} TimeLimit=01:00:00")

    def count(self, name):
        return sum(row[0] == name for row in self.calls)

    def test_first_log_keeps_running_then_terminal(self):
        self.run = iter(["PENDING", "CONFIGURING", "RUNNING", "ERROR", "RUNNING", "COMPLETED"])
        g.guard_once()
        self.assertEqual(self.count("scontrol"), 7)
        self.assertEqual(self.count("scancel"), 0)
        self.assertFalse((g.ROOT / "lease").exists())
        with self.assertRaises(FileExistsError):
            g.guard_once()
        self.assertEqual(self.count("sbatch"), 1)
        cmd = next(row for row in self.calls if row[0] == "sbatch")
        self.assertEqual(list(cmd[2:]), g.request(self.plan))
        self.assertIn("--time=01:00:00", cmd)
        self.assertNotIn("filter", cmd)

    def test_restart_after_log_withdraws_only_pending(self):
        self.run = iter(["PENDING", "RUNNING", "RETRY", "CANCELLED"])
        g.guard_once()
        self.assertEqual(self.count("scancel"), 1)
        self.assertEqual(self.count("sbatch"), 1)

    def test_deadline_withdrawal(self):
        self.run = iter(["PENDING", "EXPIRED", "DEADLINE"])
        g.guard_once()
        self.assertEqual(self.count("scancel"), 1)

    def test_short_guard_or_existing_gpu_rejected(self):
        self.end = self.deadline + 30
        with self.assertRaisesRegex(ValueError, "coverage"):
            g.guard_once()
        self.other = "\n79|c12m85-a100-1|E0-diagnostics|PD"
        with self.assertRaisesRegex(ValueError, "Unexpected work"):
            g.guard_once()
        self.assertEqual(self.count("sbatch") + self.count("scancel"), 0)

    def test_old_job_identity_never_cancelled(self):
        self.run = iter(["PENDING"])
        self.wrong = True
        with self.assertRaises(g.WrongJob):
            g.guard_once()
        self.assertEqual(self.count("scancel"), 0)

    def test_loss_of_queries_fails_closed(self):
        self.run = iter(["PENDING", "ERROR", "ERROR", "ERROR", "CANCELLED"])
        g.guard_once()
        self.assertEqual(self.count("scancel"), 1)
        self.assertFalse((g.ROOT / "lease").exists())

    def test_signal_withdraws_pending_only(self):
        self.run = iter(["PENDING", "SIGNAL"])
        with self.assertRaises(InterruptedError):
            g.guard_once()
        self.assertEqual(self.count("scancel"), 1)

    def test_gate_rejects_wrong_id_stale_heartbeat_or_restart(self):
        g.ROOT.mkdir()
        (g.ROOT / "ids").write_text("81 80")
        g.heartbeat("81", "80")
        self.run = iter(["RUNNING", "RUNNING"])
        with self.assertRaisesRegex(ValueError, "Unbound"):
            g.gate()
        with patch.dict(os.environ, SLURM_JOB_ID="81", SLURM_RESTART_COUNT="1"):
            with self.assertRaisesRegex(ValueError, "Unbound"):
                g.gate()
        with patch.dict(os.environ, SLURM_JOB_ID="81"):
            g.gate()
            self.tick(80)
            with self.assertRaisesRegex(ValueError, "heartbeat"):
                g.gate()

    def test_no_longer_pending_at_bind_time(self):
        self.run = iter(["RUNNING"])
        with self.assertRaisesRegex(ValueError, "binding"):
            g.guard_once()
        self.assertEqual(self.count("scancel"), 1)

    def test_login_may_end_after_guard_submission(self):
        with patch.object(g, "call", return_value="80|n2c48m24|E0-guard|R"):
            g.check_queue("80", "74903")

    def test_cold_plan_rejects_transitions_and_bad_hosts_but_keeps_other_cloud_nodes(self):
        self.run = iter([])
        only = {"b-19-1", "b-19-2"}

        def snapshot(tool, *args):
            if tool == "sinfo":
                states = {"b-19-3": "drain#", "b-19-4": "idle%"}
                return "\n".join(n + "|" + ("alloc" if n in only else states.get(n, "idle~")) for n in g.POOL)
            if tool == "sacct":
                return g.PART + "|REQUEUED|b-19-85"
            if tool == "squeue":
                return "\n".join(f"{n}|RUNNING|{g.stamp(self.clock-80)}|1|gres/gpu:1" for n in only)
            if tool == "scontrol" and args[0] == "-o":
                return "\n".join(f"NodeName={n} State=" +
                                 ("ALLOCATED+CLOUD" if n in only else "IDLE+CLOUD+POWERED_DOWN") +
                                 f" Gres=gpu:a100:1 Partitions={g.PART} BootTime={g.stamp(self.clock-120)}"
                                 f" SlurmdStartTime={g.stamp(self.clock-90)}" for n in g.POOL)
            self.assertEqual((tool, *args), ("scontrol", "show", "hostnames", "b-19-[3-4,85]"))
            return "b-19-3\nb-19-4\nb-19-85"

        with patch.object(g, "call", snapshot):
            plan = g.capacity()
            self.assertEqual(plan["cold"], 395)
            self.assertEqual(plan["rejected"], 3)
            self.assertEqual(set(plan["recent"]), only)
            only.remove("b-19-2")
            with self.assertRaisesRegex(ValueError, "fresh starts"):
                g.capacity()

    def test_late_test_only_cannot_arm(self):
        g.PLAN.unlink()
        estimate = f"to start at {g.stamp(self.deadline-3300)} on nodes b-19-1 in partition {g.PART}"
        with patch.object(g, "check_queue", return_value="74903"), \
                patch.object(g, "capacity", return_value={"exclude": "b-19-[85]"}), \
                patch.object(g, "call", side_effect=[estimate, "b-19-85"]) as cli:
            with self.assertRaisesRegex(ValueError, "outside"):
                g.plan_once()
            self.assertEqual(cli.call_args_list[0].args[:2], ("sbatch", "--test-only"))
            self.assertFalse(g.PLAN.exists())

    def test_purged_controller_record_requires_terminal_accounting(self):
        self.run = iter(["PENDING", "RUNNING", "ERROR", "ERROR"])
        with patch.object(g, "accounted_terminal", return_value="COMPLETED"):
            g.guard_once()
        self.assertEqual(self.count("scancel"), 0)
