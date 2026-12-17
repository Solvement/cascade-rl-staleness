"""Build the NeurIPS-format course preprint with Tectonic and vector charts."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

from figures import draw_loss, draw_frontier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STYLE = "neurips_2026.sty"
STYLE_SHA = "c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a"


def read(name):
    return json.loads((ROOT / name).read_bytes())


def pct(number):
    return "0.125" if number == 1 / 800 else f"{100 * number:.2f}"


def tabulate(work, panels):
    policies = [
        ("base", "Frozen"), ("a", "After A"), ("b", "B only"),
        ("plain", "Plain continuation"), ("uniform", "Uniform replay"),
        ("gain", "Gain replay"), ("cross", "Reversal projection"),
        ("squash", "Compressed gate"), ("line", "Linear mixture"),
        ("shield", r"\textbf{Shield}"), ("hard", "Hard"),
        ("binary", "Binary"), ("oracle", "True product switch")]
    rows = []
    for key, label in policies:
        if key in ("plain", "line", "oracle"):
            rows.append(r"\midrule")
        cells = [label]
        for panel in panels.values():
            arm = panel["arms"][key]
            loss = "--" if key in ("base", "a", "b") else pct(arm["G"]["avg"])
            if key == "binary":
                loss = r"\textbf{" + loss + "}"
            cells.extend([pct(arm[x]["accuracy"]) for x in ("old", "new")] + [loss])
        rows.append(" & ".join(cells) + r" \\")
    (work / "policies.tex").write_text("\n".join(rows) + "\n", encoding="utf8")
    cpu = read("control/results.json")
    rows = []
    for how, name in (("visible", "Named"), ("hidden", "Hidden")):
        if how == "hidden":
            rows.append(r"\midrule")
        for j, objective in enumerate(("pg_pg", "pg_ce", "ce_pg", "ce_ce")):
            data = cpu[how][objective]["mean"]
            ab = objective.upper().split("_")
            cells = [name if j == 0 else "", *ab]
            cells.extend(pct(data[k]) for k in ("a_at_a", "b_at_a", "a_at_b", "b_at_b", "g_loss"))
            rows.append(" & ".join(cells) + r" \\")
    (work / "cpu.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


def build(work, output):
    style = HERE / STYLE
    if hashlib.sha256(style.read_bytes()).hexdigest() != STYLE_SHA:
        raise ValueError("Expected the original NeurIPS 2026 style file.")
    for src in (style, HERE / "main.tex"):
        shutil.copyfile(src, work / src.name)
    panels = {mode: read(f"scores/{mode}.json") for mode in ("visible", "hidden")}
    tabulate(work, panels)
    draw_loss(work / "loss.pdf", panels)
    draw_frontier(work / "threshold.pdf", ROOT / "scores")
    subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=work, check=True)
    log = (work / "main.log").read_text(encoding="utf8", errors="replace")
    issues = [s for s in log.splitlines() if any(k in s for k in
              ("Overfull", "undefined references", "undefined citations", "Missing character:"))]
    if issues:
        raise RuntimeError("\n".join(issues))
    output.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(work / "main.pdf", output)
    print("Wrote", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "Project3.pdf")
    cli.add_argument("--work", type=Path, help="Keep generated TeX, plots and logs for inspection.")
    args = cli.parse_args()
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        build(args.work.resolve(), args.out.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="paper-") as temp:
            build(Path(temp), args.out.resolve())
