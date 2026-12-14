"""Rebuild a report from the supplied pilot directory, including partial exports."""

from pathlib import Path

from .common import (
    BASE,
    PILOT,
    POOL,
    RECIPE,
    Invalid,
    check,
    clean,
    device,
    digest,
    file_hash,
    hashed,
    identity,
    match,
    number,
    protocol,
    read,
)
from .effects import effects, gate
from .panels import kl, panel
from .training import checkpoint, journal, training


def costs(path):
    if not path:
        return {}
    data = read(path)
    match(data, dict(unit="USD"))
    values = data["by_attempt"]
    check(
        isinstance(values, dict)
        and all(k and (v is None or number(v) and v >= 0) for k, v in values.items()),
        "invalid USD cost per attempt",
    )
    return values


def terminal(root, directory, ident, required):
    record = read(directory / "terminal.json")
    clean(record)
    match(record, dict(ident, status="complete", returncode=0))
    check(
        number(record["elapsed_seconds"]) and record["elapsed_seconds"] >= 0,
        "invalid wall time",
    )
    hashes = record["files"]
    check(
        isinstance(hashes, dict) and all(hashed(h) for h in hashes.values()),
        "invalid terminal inventory",
    )
    for name in required:
        check(
            hashes.get(name) == file_hash(directory / name),
            f"terminal digest mismatch for {name}",
        )
    if not ident["synthetic"]:
        relative = directory.relative_to(root)
        proof = root / "evidence" / relative
        registration = read(proof / "registration.json")
        match(
            registration, dict(attempt_id=ident["attempt_id"], path=relative.as_posix())
        )
        expected = dict(ident, adapter_id=ident.get("adapter_id"))
        if relative.as_posix() == "merged":  # registration precedes the reload
            expected.update(model_id=BASE, s1_source_id=None)
        match(registration["binding"], expected)
        if relative.parts[0] == "eval":
            phases = ["panel"] if ident["stage"] == "base" else ["panel", "kl"]
        else:
            phases = [
                {"runs": "train", "merged": "merge", "bank": "bank"}[relative.parts[0]]
            ]
        match(registration, dict(phases=phases))
        for phase in phases:
            device(read(proof / f"{phase}-device.json"))
        check(
            digest(registration) == record["registration_id"]
            and record["evidence"]
            == {p.name: file_hash(p) for p in proof.iterdir() if p.is_file()},
            "changed registration or process evidence",
        )
    return record


def merge(root, plan, run, term):
    merged = read(root / "merged" / "merge.json")
    clean(merged)
    source = merged["s1_source"]
    source_id, model = merged["s1_source_id"], merged["model_id"]
    check(
        hashed(model)
        and model != plan["base_model_id"]
        and digest(source) == source_id,
        "S1 source or model mismatch",
    )
    match(
        source,
        dict(
            protocol_id=plan["protocol_id"],
            attempt_id=run["attempt_id"],
            model_id=model,
            base_model_id=plan["base_model_id"],
            terminal_sha256=file_hash(root / "runs" / "S1" / "terminal.json"),
        ),
    )
    checksum, adapter = checkpoint(term, 96)
    check(
        checksum == source["checkpoint_sha256"]
        and adapter == merged["adapter_id"]
        and digest(merged["model_sha256"]) == model,
        "S1 checkpoint or model inventory mismatch",
    )
    binding = dict(run, model_id=model, s1_source_id=source_id)
    match(merged, dict(binding, examples=8))
    for key in ("merged_to_reload_max_abs", "repeat_max_abs"):
        check(number(merged[key]) and 0 <= merged[key] <= 0.001, "failed merge reload")
    receipt = terminal(root, root / "merged", binding, ["merge.json"])
    if not plan["synthetic"]:
        check(
            all(
                receipt["files"].get(f) == h for f, h in merged["model_sha256"].items()
            ),
            "merged model inventory mismatch",
        )
    return model, source_id


class Archive:
    def __init__(self, root, synthetic, prices):
        self.root = root
        self.plan = protocol(root, synthetic)
        self.steps = self.plan["eval_steps"][1:]  # step 0 is the shared S1 panel
        self.prices = prices
        self.issues = []
        self.runs = {}
        self.attempts = {self.plan["protocol_id"]}
        self.orders = {}
        self.adapters = {}
        self.bank = None
        self.base = None
        self.unstarted = []
        self.previous_start = self.plan.get("frozen_at_ns", 0)

    def record(self, label, fn, *args):
        """Retain independently verified components. Never copy raw error data."""
        try:
            return fn(*args)
        except Invalid as exc:
            reason = str(exc)
        except FileNotFoundError as exc:
            reason = f"missing {Path(exc.filename).name}"
        except (
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            ValueError,
            OverflowError,
        ):
            reason = "unreadable or malformed evidence"
        self.issues.append(dict(component=label, reason=reason))
        return None

    def train(self, name, stage, k, seed, model, source):
        path = self.root / "runs" / name
        steps = 96 if stage == "S1" else 144
        run = read(path / "run.json")
        clean(run)
        ident = identity(self.plan, stage, k, seed, model, source, run["attempt_id"])
        match(run, dict(ident, batch=8, steps=steps))
        match(run, dict(resume=None, repeat=False, learning_rate=1e-5))
        if not self.plan["synthetic"]:
            data_id = (
                POOL["pool_sha256"]
                if stage == "I1"
                else "514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02"
            )
            match(
                run,
                dict(
                    RECIPE,
                    domain="math" if stage == "I1" else "if",
                    data_sha256=data_id,
                    reference_model_id=model,
                    stage1_id=model,
                    adapter_id=None,
                ),
            )
            check(
                digest(run["model_sha256"]) == model,
                "training model inventory mismatch",
            )
        if stage == "I1":
            check(run["math_pool"] == self.plan["math_pool"], "training pool mismatch")
        attempt = ident["attempt_id"]
        check(attempt not in self.attempts, "reused attempt identity")
        self.attempts.add(attempt)
        summary = self.runs[name]
        summary.update(attempt_id=attempt, cost_usd=self.prices.get(attempt))
        result = self.record(name + "/training", training, path, ident, steps)
        if result:
            stats, order = result
            summary.update(stats)
            if stage == "I1":
                self.orders[k, seed] = order
        execution = read(path / "execution.json")
        clean(execution)
        match(execution, ident, optional=True)
        match(
            execution,
            dict(steps=steps, status="complete", resume=None, attempt_id=attempt),
        )
        term = terminal(
            self.root,
            path,
            ident,
            (
                "run.json",
                "execution.json",
                "events.jsonl",
                "metrics.jsonl",
                "reward_samples.jsonl",
            ),
        )
        summary["elapsed_seconds"] = term["elapsed_seconds"]
        if result:
            journal(path, run, execution, term)
            if not self.plan["synthetic"]:
                registration = read(
                    self.root / "evidence/runs" / name / "registration.json"
                )
                t = registration["registered_ns"]
                check(
                    type(t) is int
                    and self.previous_start
                    < t
                    <= execution["started_ns"]
                    <= execution["ended_ns"]
                    <= term["ended_ns"],
                    "training order or time mismatch",
                )
                self.previous_start = t
            summary["training_verified"] = True
            if stage == "I1":
                for step in self.steps:
                    self.adapters[name, step] = checkpoint(term, step)[1]
            return ident, term
        return None

    def check_grid(self, name, steps):
        """Only registration or output at a planned evaluation step is valid."""
        expected = {f"{s:03d}" for s in steps}
        for tree in ("eval", "evidence/eval"):
            for path in (self.root / tree / name).glob("*"):
                if not path.is_dir() or path.name not in expected:
                    self.issues.append(
                        dict(
                            component=name,
                            reason=f"unplanned evaluation step in {tree}",
                        )
                    )
                    break

    def evaluate(self, name, ident, step):
        path = self.root / "eval" / name / f"{step:03d}"
        measured = panel(path, self.plan, ident, step, self.base)
        if step:
            check(
                self.adapters[name, step] == measured.adapter,
                "checkpoint/evaluation adapter mismatch",
            )
        item = dict(step=step, verified=False, **measured.public())
        self.runs[name]["evaluations"].append(item)
        required = ["summary.json", "traces.jsonl", "ifeval_protocol.json"]
        if name != "base":
            required.append("kl.json")
            if not ident["synthetic"]:
                required.append("kl/traces.jsonl")
            item["kl"] = kl(path, ident, step, measured.adapter, self.bank)
            if step == 0:
                bank_files = ["reference.json"]
                if not ident["synthetic"]:
                    bank_files.extend(
                        ["samples/reference.json", "samples/responses.jsonl"]
                    )
                terminal(self.root, self.root / "bank", ident, bank_files)
                required.append("gate.json")
                self.bank = item["kl"]
        term = terminal(
            self.root,
            path,
            dict(ident, step=step, adapter_id=measured.adapter),
            required,
        )
        item["elapsed_seconds"] = term["elapsed_seconds"]
        item["verified"] = True
        return measured

    def stage1(self):
        plan = self.plan
        for name in ("base", "S1"):
            self.check_grid(name, [0])
        base_id = plan["base_model_id"]
        base = identity(plan, "base", None, None, base_id, None, plan["protocol_id"])
        self.runs["base"] = dict(
            attempt_id=plan["protocol_id"],
            cost_usd=self.prices.get(plan["protocol_id"]),
            evaluations=[],
        )
        self.base = self.record("base/000", self.evaluate, "base", base, 0)
        self.runs["S1"] = dict(evaluations=[])
        run = self.record("S1", self.train, "S1", "S1", 1, 100, base_id, None)
        if not run:
            return None
        ident, term = run
        ids = self.record("merged", merge, self.root, plan, ident, term)
        if not ids:
            return None
        model, source = ids
        s1 = self.record(
            "S1/000",
            self.evaluate,
            "S1",
            dict(ident, model_id=model, s1_source_id=source),
            0,
        )
        if not s1 or not self.base or self.issues:
            return None
        decision = self.record(
            "S1/gate",
            gate,
            self.base,
            s1,
            self.root / "eval" / "S1" / "000" / "gate.json",
            plan,
            source,
        )
        if not decision:
            return None
        return s1, dict(
            decision,
            model_id=model,
            s1_source_id=source,
            attempt_id=ident["attempt_id"],
        )

    def stage2(self, s1, decision):
        endpoints = {}
        expected = {
            f"I1-k{k}-s{s}" for k in self.plan["ks"] for s in self.plan["seeds"]
        }
        directories = ("runs", "eval", "evidence/runs", "evidence/eval")
        for directory in directories:
            allowed = expected | (
                {"base", "S1"} if directory.endswith("eval") else {"S1"}
            )
            for path in (self.root / directory).glob("*"):
                if not path.is_dir() or path.name not in allowed:
                    self.issues.append(
                        dict(component=directory, reason="unplanned I1 cell")
                    )
        # e486 fixes the execution order separately from the protocol's ks list.
        for seed in self.plan["seeds"]:
            for k in (4, 1):
                name = f"I1-k{k}-s{seed}"
                self.runs[name] = dict(evaluations=[], step0="S1/000", complete=False)
                if not any((self.root / d / name).exists() for d in directories):
                    self.unstarted.append(name)
                    self.issues.append(
                        dict(component=name, reason="not started in this export")
                    )
                    continue
                if self.unstarted:
                    self.issues.append(
                        dict(component=name, reason="gap before started cell")
                    )
                before = len(self.issues)
                self.check_grid(name, self.steps)
                run = self.record(
                    name,
                    self.train,
                    name,
                    "I1",
                    k,
                    seed,
                    decision["model_id"],
                    decision["s1_source_id"],
                )
                if run:
                    ident, _ = run
                    for step in self.steps:
                        point = self.record(
                            f"{name}/{step:03d}", self.evaluate, name, ident, step
                        )
                        if point and step == 144:
                            endpoints[k, seed] = point
                self.runs[name]["complete"] = before == len(self.issues)
            if (
                (1, seed) in self.orders
                and (4, seed) in self.orders
                and self.orders[1, seed] != self.orders[4, seed]
            ):
                self.issues.append(
                    dict(
                        component=f"I1/s{seed}", reason="different ordered math prompts"
                    )
                )
        # Any damaged/started cell, gap, or inconsistent identity suppresses even
        # partial contrasts. A clean half-pair can only contribute its own run.
        if len(self.issues) == len(self.unstarted):
            seeds = [
                s
                for s in self.plan["seeds"]
                if (1, s) in endpoints and (4, s) in endpoints
            ]
            if seeds:
                return effects(s1, endpoints, seeds)


def analyze(root, *, gate_only=False, synthetic=False, costs_path=None):
    archive = Archive(root, synthetic, costs(costs_path))
    plan = archive.plan
    report = dict(
        schema="pilot06-analysis-v1",
        pilot=PILOT,
        synthetic=synthetic,
        kind="SYNTHETIC" if synthetic else "DIAGNOSTIC",
        mode="gate" if gate_only else "study",
        status="diagnostic",
        passed=None,
        protocol_id=plan["protocol_id"],
        ifeval_protocol_id=plan["ifeval_protocol_id"],
        seeds=plan["seeds"],
        execution_order=plan["execution_order"],
        eval_steps=plan["eval_steps"],
        runs=archive.runs,
        issues=archive.issues,
        letters=dict(primary=["t", "v"], combinations=676, literal=["#", "!"]),
    )
    if "schedule" in plan:
        report["schedule"] = plan["schedule"]
    result = archive.stage1()
    if result:
        s1, decision = result
        report["gate"] = decision
        if not gate_only and decision["passed"]:
            paired = archive.stage2(s1, decision)
            report["completed_pairs"] = []
            if paired:
                report["completed_pairs"] = [p["seed"] for p in paired["pairs"]]
                report["partial_effects" if archive.issues else "effects"] = paired
        if not archive.issues:
            report["status"] = "complete" if decision["passed"] else "gate_failed"
            if gate_only:
                report.update(decision)
                if synthetic:
                    report["passed"] = None
            if not synthetic:
                report["kind"] = "EXPERIMENT"
    return report
