"""Verify the archived paper results offline. Requires only NumPy and Python."""
from pathlib import Path
import os
import sys
import json
import subprocess

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("+ python", *args, flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUTF8="1")
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env, check=True)


def check_paper():
    import numpy as np
    from evaluate import load_arrays, margin

    expected = {"visible": ["56.64", "1.33", "0.00"], "hidden": ["61.06", "19.98", "18.73"]}
    for mode, losses in expected.items():
        data = json.loads((ROOT / "scores" / (mode + ".json")).read_bytes())
        arms = data["arms"]
        assert [f"{100 * arms[k]['G']['avg']:.2f}" for k in ("plain", "shield", "binary")] == losses
        diff = data["dominance"]["shield_vs_hard"]
        assert sum(diff["G_gained"]) == 0 and sum(diff["B_lost"]) == 0
        assert (sum(diff["G_lost"]), sum(diff["B_gained"])) == (
            (8, 0) if mode == "visible" else (7, 1))
        print(f"{mode} G loss (%) for Plain, Shield and Binary", *losses)
    sweep = data["frontier"]["shared"]
    assert sweep["threshold_count"] == 7337 and sweep["passes"]["AB"] == 0
    assert abs(sweep["min_sum_drop_pp"] - 8.25) < 1e-8
    s = load_arrays(ROOT / "scores" / "visible.npz")
    j = 369
    assert s["y"][j] == 0
    for name, pair in (("a", [2.434, 0.083]), ("shield", [2.006, -0.164])):
        np.testing.assert_array_equal(np.round(margin(s[name], s["y"])[0, j], 3), pair)
    np.testing.assert_allclose(s["gate_shield"][0, j] * 100, 3.05, atol=0.005)
    assert s["shield"][0, j, 1].argmax() == 2
    assert (margin(s["hard"], s["y"])[0, j] > 0).all()
    print("Verified the figure values, paired counts, hidden bound and page 5 example.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please run with Python assertions enabled.")
    run("-m", "unittest", "test_evaluate")
    run("evaluate.py", "--verify")
    run("train/cpu_summary.py", "--verify")
    run("control/analyze.py")
    run("control/crosscheck.py")
    check_paper()
