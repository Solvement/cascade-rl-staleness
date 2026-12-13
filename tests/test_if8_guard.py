import json
import subprocess

import pytest

from hpc import if8_guard as g

T = 1800000000


def attempt(i=0, duration=115, start=240, status="REQUEUED", key="81"):
    return (f"{key}|{100+i}|{i}|{g.sl.PART}|{status}|{duration}|{g.sl.stamp(T+start)}|"
            f"{g.sl.stamp(T+start+duration)}|b-19-3|{g.sl.stamp(T+start-30)}")


def state(n, phase, start=240):
    return dict(JobState=phase, Restarts=str(n), StartTime=g.sl.stamp(T+start),
                EligibleTime=g.sl.stamp(T+240), TimeLimit="01:00:00", Deadline=g.sl.stamp(T+25020))


def test_collapsed_allocation_duplicates_and_late_batch_do_not_reset_clock():
    bill = g.Ledger(T, 7200)
    bill.observe("81", state(0, "CONFIGURING"), attempt(0, 0, status="RUNNING"), T+330)
    collapsed = attempt(0, 0)
    history = "\n".join([collapsed, collapsed, attempt(0, 12, start=-600),
                         attempt(1, 500, key="79")])
    bill.observe("81", state(1, "PENDING"), history, T+360)
    assert bill.charge() == 120
    assert not bill.stop("PENDING", T+400)
    assert bill.stop("PENDING", T+g.WAIT-g.MARGIN)
    bill.observe("81", state(1, "CONFIGURING", 500), history, T+540)
    assert bill.charge() == 160
    live = attempt(1, 60, 500, "RUNNING")
    bill.observe("81", state(1, "RUNNING"), history+"\n"+live+"\n"+live.replace("81|", "81.batch|"), T+560)
    assert bill.charge() == 120
    assert not bill.stop("RUNNING", T+g.WAIT+3000)
    assert bill.batch == 1


def test_accounting_interval_reserve_and_global_ceiling():
    bill = g.Ledger(T, 7200)
    bill.observe("81", state(0, "CONFIGURING"), "", T+240+7020)
    assert bill.stop("CONFIGURING", T+7300)
    assert g.costs(6459, 17147, 5312) == 7200
    assert g.costs(6459, 17147, 71500) == 500
    assert g.costs(6459, 750, 6000) == 750
    with pytest.raises(ValueError):
        g.costs(15200, 17147, 5312)
    with pytest.raises(ValueError):
        g.costs(6459, 90, 5312)


@pytest.fixture
def watcher(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USER", "fixture")
    g.ROOT.mkdir(parents=True)
    clock, actions = [T], []
    monkeypatch.setattr(g, "NOW", lambda: clock[0])
    monkeypatch.setattr(g.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0]+seconds))
    monkeypatch.setattr(g.sl, "withdraw", lambda jid: actions.append(("pending", jid)))
    monkeypatch.setattr(g.sl, "accounted_terminal", lambda jid: None)
    monkeypatch.setattr(g.sl, "call", lambda *args: actions.append(args))
    monkeypatch.setattr(g, "history", lambda *args: "")

    def simulate(sequence):
        it = iter(sequence)

        def observe(jid):
            assert jid == "81"
            item = next(it)
            if item == "ERR":
                raise subprocess.TimeoutExpired("scontrol", 15)
            if item == "BATCH":
                assert g.claim()
                (g.ROOT / "entered").write_text("0")
                return state(0, "RUNNING")
            return state(*item, start=0)

        monkeypatch.setattr(g.sl, "job", observe)
        g.monitor("81", "80", T, dict(config_cap=7200, deadline=T+25020), T+28800)
        return actions
    return simulate


def test_healthy_and_transient_recovery(watcher):
    assert watcher([(0, "PENDING"), "ERR", (0, "CONFIGURING"), (1, "PENDING"),
                    (1, "CONFIGURING"), (1, "RUNNING"), (1, "COMPLETED")]) == []
    assert json.loads(g.LEASE.read_text())["first"] == T


def test_repeated_query_failure_closes_single_job(watcher):
    actions = watcher([(0, "PENDING"), "ERR", "ERR", "ERR", (0, "CANCELLED")])
    assert g.BARRIER.exists() and not g.LEASE.exists()
    assert len(actions) == 1 and actions[0][0] == "scancel" and actions[0][-1] == "81"


@pytest.mark.parametrize("final", ["FAILED", "OUT_OF_MEMORY", "COMPLETED"])
def test_code_error_or_success_never_resubmitted(watcher, final):
    assert watcher([(0, "PENDING"), "BATCH", (0, final)]) == []
    assert not g.claim()


def test_controller_retry_after_batch_never_reexecutes(watcher):
    actions = watcher([(0, "PENDING"), "BATCH", (1, "PENDING"), (1, "CANCELLED")])
    assert actions == [("pending", "81")]
    assert not g.claim()


def test_lease_loss_during_training_never_kills_active_work(watcher):
    actions = watcher([(0, "PENDING"), "BATCH", "ERR", "ERR", "ERR", (0, "COMPLETED")])
    assert actions == [("pending", "81")]


def test_command_is_single_node_and_has_controller_bound():
    args = g.request({"exclude": "b-19-[85]", "deadline": T+25020})
    assert {"--nodes=1", "--time=01:00:00", "--gres=gpu:1", "--requeue",
            "--deadline="+g.sl.stamp(T+25020)} <= set(args)
    assert args[-1] == "hpc/if8.sbatch"
