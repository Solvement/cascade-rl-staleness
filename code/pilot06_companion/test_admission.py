"""SYNTHETIC controller prefixes. Expected charges use forward wall-time sums."""

from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

from pilot06_analysis.effects import effects
from pilot06_analysis.common import Invalid, digest
from .forecast import verify_prefix
from .transitions import Panel, part, contrast


PILOT = "pilot-0.6B"
RATE = (0.59 + 240 * 0.1 / 672) / 3600
PRIOR = 1.3293662187
IDENTITIES = {
    key: digest("SYNTHETIC " + key)
    for key in (
        "input_sha256",
        "base_snapshot_sha256",
        "base_traces_sha256",
        "s1_source_id",
        "weights_sha256",
    )
}


def bind(data, decision=None):
    """Synthetic trust fixture only. Real pins must come from a separate record."""
    record = dict(
        seed=data["seed"], pins=data["pins"], decision=decision, identities=IDENTITIES
    )
    anchor = sha256(
        json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    inputs = dict(data, anchor_sha256=anchor)
    if decision is not None:
        inputs["decision"] = decision
    return inputs


def pack(rows, design, freeze, protocol, seed, ending=b"\r\n"):
    def raw(item):
        return json.dumps(item, sort_keys=True, allow_nan=False).encode()

    data = dict(
        events=b"".join(raw(r) + ending for r in rows),
        design=raw(design),
        freeze=raw(freeze),
        protocol=raw(protocol),
    )
    return bind(
        dict(
            **data, seed=seed, pins={k: sha256(v).hexdigest() for k, v in data.items()}
        )
    )


def ledger(
    seed=2,
    delay=2,
    pairs=2,
    sparse=True,
    target_at=None,
    price=0.59,
    compact=False,
    export=300,
):
    """dcb720d worked example. No production budget code or I/O."""
    rows = []
    rho = (price + 240 * 0.1 / 672) / 3600
    start = 1797268000.125
    order = [[k, s] for s in range(1, pairs + 1) for k in (4, 1)]
    steps = [0, 16, 144] if sparse else list(range(0, 145, 16))
    plan = dict(
        pilot=PILOT,
        synthetic=True,
        kind="SYNTHETIC",
        pairs=pairs,
        ks=[1, 4],
        eval_steps=steps,
        order_seed=20261213,
        seeds=list(range(1, pairs + 1)),
        execution_order=[f"I1-k{k}-s{s}" for k, s in order],
        smoke={
            label: digest(label) for label in ("S1", "I1-k4-s1", "I1-k1-s1", "eval")
        },
    )
    if sparse:
        plan["schedule"] = "sparse"
    plan["protocol_id"] = digest(plan)
    freeze = dict(protocol_id=plan["protocol_id"])
    meter = dict(
        started=start,
        prior_usd=PRIOR,
        extra_usd=0,
        gpu_usd_h=price,
        total_disk_gb=240,
        disk_usd_gb_month=0.10,
    )

    def cost(t):
        return PRIOR + t * rho

    # All wall times below are synthetic. Compute each upstream projection
    # separately using direct sums, never the consumer's inversion.
    k1, k4, middle, full, kl = (
        (9100, 9000, 450, 1000, 200) if compact else (11000, 10000, 1000, 2000, 500)
    )
    s1, bank, merge, probe = 4860, 500, 240, 400
    q = len(steps) - 2
    base = full
    total = base + s1 + merge + bank + full + kl + 300 + probe

    def projected(n, mid):
        arm_extras = mid * (middle + kl) + full + kl + 300
        return cost(3600 + total + 9000 + 390 + n * (k1 + k4 + 2 * arm_extras))

    forecast = dict(
        pilot=PILOT,
        pairs=pairs,
        selection_usd=17.5,
        projected_usd={
            "3": projected(3, 8),
            "2": projected(2, 8),
            "sparse_2": projected(2, 1),
        },
        already_counted_usd=cost(3600),
        hourly_with_disk_usd=rho * 3600,
        schedule="sparse" if sparse else "full",
        additional_s=390,
        close_s_by_pairs={"2": 9000, "3": 9000},
    )
    design = dict(forecast, order=order, order_seed=20261213, eval_steps=steps)

    def emit(t, event, **fields):
        rows.append(
            dict(
                event=event,
                time_unix=start + t,
                pilot=PILOT,
                elapsed_s=t,
                projected_spend_to_date_usd=cost(t),
                **fields,
            )
        )

    def verified(t, label):
        emit(
            t,
            "verified_copy",
            label=label,
            snapshot=dict(
                name=f"snapshot-{label}.tar.gz",
                weights=False,
                bytes=100,
                sha256=digest("snapshot-" + label),
            ),
            measurements=dict(passed=True, attempt_id=digest("attempt-" + label)),
        )

    def allow(t, label, b, r):
        emit(
            t + delay,
            "admission",
            label=label,
            buffered_usd=b,
            remaining_plan_usd=r,
            allowed=b <= 19.50,
        )

    def exit_at(t, label, seconds):
        emit(t, "exited", label=label, wall_s=seconds)

    emit(
        0,
        "armed",
        revision="e535c",
        meter=meter,
        gpu="A40",
        input_sha256=IDENTITIES["input_sha256"],
    )
    for timestamp, name, mean, overhead in (
        (470, "S1", 50, 60),
        (1120, "I1-k1-s1", (k1 - 20) / 144, 20),
        (1770, "I1-k4-s1", (k4 - 20) / 144, 20),
    ):
        emit(
            timestamp,
            "timing_only",
            name=name,
            elapsed_seconds=mean * 8 + overhead,
            timing=dict(
                mean_step_s=mean,
                steps=8,
                step_seconds=[mean] * 8,
                mixed_group_fraction=0.25,
            ),
        )

    def sample(n, seconds):
        return dict(n=16, full_n=n, seconds=seconds * 16 / n)

    tasks = dict(
        ifeval=sample(541, middle / 2),
        math500=sample(500, middle / 2),
        ifbench=sample(300, (full - middle) / 4),
        gsm8k=sample(1319, (full - middle) / 2),
        mmlu_redux=sample(300, (full - middle) / 4),
    )

    def duo(seconds):
        return {domain: sample(1024, seconds / 2) for domain in ("math", "if")}

    elapsed = sum(
        x["seconds"] for items in (tasks, duo(bank), duo(kl)) for x in items.values()
    )
    emit(
        2000,
        "timing_only",
        name="eval",
        elapsed_seconds=elapsed,
        timing=dict(
            schema="pilot06-timing-v1",
            tasks=tasks,
            bank=duo(bank),
            kl=duo(kl),
            total_seconds=elapsed,
            eval_load_seconds=0,
            bank_load_seconds=0,
            kl_load_seconds=0,
        ),
    )
    emit(
        2250,
        "pre_freeze",
        durations_s=dict(
            s1=s1,
            merge=merge,
            base=base,
            bank=bank,
            i1_k1=k1,
            i1_k4=k4,
            middle=middle,
            full=full,
            kl=kl,
            export=300,
            probe=400,
            close=9000,
            middle_count=8,
        ),
        transfer_s=60,
        forecast=forecast,
    )
    emit(3601, "disk_after_smoke")
    lineage = dict(
        **freeze,
        gpu="NVIDIA A40",
        smoke=plan["smoke"],
        amendment="e535c",
        original_protocol_id="4c94328ca03efc6ae7a3468e5745eeb7b975455dee34d8bc1f8a029c335f268b",
        kl_context=8192,
        max_new_tokens=2048,
        imported_timing_only=False,
        old_formal_work_imported=False,
    )
    emit(3602, "frozen", pairs=pairs, eval_steps=steps, **lineage)
    h0 = q * (middle + kl) + full + kl + 300
    allow(
        3603,
        "remeasure-base",
        cost(3603 + 9000 + 1.25 * (base + 300)),
        cost(3603 + 9000 + total + pairs * (k1 + k4 + 2 * h0)),
    )
    exit_at(5605, "base", 2000)
    extra = export - 300
    # A longer baseline transfer changes the common estimate for every arm.
    now = 5701 if export == 300 else 5606 + export
    emit(
        now - 1,
        "base_replayed",
        passed=True,
        **freeze,
        traces_sha256=IDENTITIES["base_traces_sha256"],
        snapshot=dict(
            name="snapshot-baseline.tar.gz",
            weights=False,
            bytes=123,
            sha256=IDENTITIES["base_snapshot_sha256"],
        ),
    )
    h = h0 + extra
    tail = merge + bank + full + kl + export + probe
    allow(
        now,
        "new-S1",
        cost(now + 9000 + 1.25 * (s1 + tail + 90)),
        cost(now + 9000 + 2000 + s1 + tail + pairs * (k1 + k4 + 2 * h)),
    )
    elapsed_s1 = 11705 - now - 4
    exit_at(11705, "train-S1", elapsed_s1)
    scale = 1 if compact else 1.30
    emit(
        11706,
        "first_eight",
        s_per_step=62.5 if compact else 65,
        reference=50,
        scale=scale,
    )
    exit_at(11946, "merge", 240)
    exit_at(11976, "bind", 30)
    emit(
        11977,
        "independent_source",
        **lineage,
        s1_source_id=IDENTITIES["s1_source_id"],
        weights_sha256=IDENTITIES["weights_sha256"],
    )
    allow(
        11978,
        "bank-and-S1-panel",
        cost(11978 + 9000 + 1.25 * (bank + full + kl + export)),
        cost(
            11978
            + 9000
            + 2000
            + max(s1, elapsed_s1)
            + tail
            + pairs * ((k1 + k4) * scale + 2 * h)
        ),
    )
    exit_at(12500, "bank", 500)
    exit_at(15000, "S1-000", full + kl)
    verified(15300, "S1")
    emit(
        15301,
        "reforecast",
        all_remaining_usd=cost(
            15301 + 400 + 9000 + pairs * ((k1 + k4) * scale + 2 * h)
        ),
    )
    exit_at(15701, "probe", 400)
    emit(15702, "diagnostic_only", mixed_fraction=0.25)
    t = 16199
    train = {4: k4 * scale, 1: k1 * scale}
    for k, j in order:
        name = f"I1-k{k}-s{j}"
        if k == 4 and j == seed and target_at is not None:
            t = target_at
        x, y = train[4] + h, train[1] + h
        remaining = (pairs - j + 1) * (x + y) - (x if k == 1 else 0)
        allow(
            t, name, cost(t + 9000 + 1.25 * (train[k] + h)), cost(t + 9000 + remaining)
        )
        if k == 4 and j == seed:
            return rows, design, freeze, plan, seed
        t += delay
        seconds = ({4: 9500, 1: 9300} if compact else {4: 13500, 1: 14400})[k]
        t += seconds
        train[k] = max(seconds, train[k])
        exit_at(t, "train-" + name, seconds)
        for step in steps[1:]:
            wall = (
                (1225 if step == 144 else 650)
                if compact
                else (2650 if step == 144 else 1650)
            )
            t += wall
            exit_at(t, f"{name}-{step:03d}", wall)
        t += 360
        verified(t, name)
        h = (
            q * (650 if compact else 1650)
            + (1225 if compact else 2650)
            + max(360, export)
        )


class Admission(unittest.TestCase):
    def unknown(self, inputs):
        result = verify_prefix(**inputs)
        self.assertEqual(result["status"], "UNKNOWN", result)
        self.assertEqual(set(result), {"status", "reason"})

    def reject_both(self, data, reason=None, decision=None):
        direct = decision or dict(
            spent_usd=PRIOR + 53423 * RATE, k4_s=18160, k1_s=19060
        )
        for evidence in (data, bind(data, direct)):
            self.unknown(evidence)
            if reason:
                self.assertIn(reason, verify_prefix(**evidence)["reason"])

    def test_observed_panel_maxima_and_non_decreasing_overhead(self):
        # 750b2d1 L258-272. Deliberately refresh SYNTHETIC fixture pins to
        # isolate semantic checks. H=4660 is below 1650 + 3000 + 300.
        for label, wall in (
            ("S1-000", 2501),
            ("I1-k4-s1-016", 1711),
            ("I1-k1-s1-144", 3000),
            ("I1-k1-s1-016", 1650000),
        ):
            with self.subTest(label=label):
                rows, *tail = ledger()
                next(r for r in rows if r.get("label") == label)["wall_s"] = wall
                self.reject_both(pack(rows, *tail), "observed panel floor")

        rows, *tail = ledger()
        # New final common time 4630 is above the raw lower bound of 4600,
        # but below the 4660 established at the previous k1 admission.
        rows[-1]["buffered_usd"] -= 1.25 * 30 * RATE
        rows[-1]["remaining_plan_usd"] -= 60 * RATE
        self.reject_both(
            pack(rows, *tail),
            "overhead decreased",
            dict(spent_usd=PRIOR + 53423 * RATE, k4_s=18130, k1_s=19030),
        )
        up = verify_prefix(**pack(*ledger(export=390)))
        self.assertEqual(up["status"], "OK", up)
        self.assertAlmostEqual(up["common_floor_s"], 4690)
        self.assertAlmostEqual(up["common_s"], 4690)

    def test_required_identity_and_independent_inventory(self):
        for event, path in (
            ("armed", "input_sha256"),
            ("base_replayed", "snapshot.sha256"),
            ("base_replayed", "traces_sha256"),
            ("independent_source", "s1_source_id"),
            ("independent_source", "weights_sha256"),
        ):
            for drop in (True, False):
                with self.subTest(event=event, path=path, drop=drop):
                    rows, *tail = ledger()
                    item = next(r for r in rows if r["event"] == event)
                    keys = path.split(".")
                    if len(keys) == 2:
                        item = item[keys[0]]
                    if drop:
                        del item[keys[-1]]
                    else:
                        item[keys[-1]] = digest("SYNTHETIC other")
                    self.reject_both(pack(rows, *tail))
        for kwargs in (
            dict(anchor_sha256=None),
            dict(anchor_sha256=True),
            dict(anchor_sha256="9" * 64),
        ):
            self.unknown(dict(pack(*ledger()), **kwargs))
        # A changed same-clock statement can be within the numerical tolerance.
        # Its separately pinned bytes must still match exactly.
        direct = dict(spent_usd=PRIOR + 53423 * RATE, k4_s=18160, k1_s=19060)
        data = pack(*ledger())
        anchored = bind(data, direct)
        self.unknown(dict(data, decision=direct))
        self.unknown(dict(anchored, decision=None))
        self.unknown(
            dict(
                anchored,
                decision=dict(direct, spent_usd=direct["spent_usd"] + 5e-6 * RATE),
            )
        )

    def test_preliminary_admission_reserve_and_both_prices(self):
        for label in ("remeasure-base", "new-S1", "bank-and-S1-panel"):
            for field in ("both", "buffered_usd", "remaining_plan_usd"):
                with self.subTest(label=label, field=field):
                    rows, *tail = ledger()
                    item = next(x for x in rows if x.get("label") == label)
                    if field == "both":
                        item["buffered_usd"] = item["remaining_plan_usd"] = (
                            item["projected_spend_to_date_usd"] + 0.01
                        )
                    else:
                        item[field] += 0.01
                    self.reject_both(
                        pack(rows, *tail), "reserve" if field == "both" else None
                    )

    def test_smoke_and_clock_contradictions(self):
        for mutate in (
            lambda r: r[2]["timing"].update(mean_step_s=5000, step_seconds=[5000] * 8),
            lambda r: r[1]["timing"].update(mean_step_s=100, step_seconds=[100] * 8),
            lambda r: r[3]["timing"].update(mean_step_s=90, step_seconds=[90] * 8),
            lambda r: r[2].update(elapsed_seconds=10000),
            lambda r: r[4]["timing"]["kl"]["if"].update(seconds=999),
            lambda r: r[4]["timing"]["tasks"]["ifeval"].update(n=1),
            lambda r: r[5]["forecast"]["projected_usd"].update(sparse_2=1),
            lambda r: r[5]["durations_s"].update(merge=240000),
            lambda r: r[8].update(allowed=False),
            lambda r: r[9].update(wall_s=2000000),
            lambda r: r[13].update(reference=65),
            lambda r: r[13].update(s_per_step=62.5, scale=1.25),
            lambda r: r[13].update(s_per_step=65, scale=1),
            lambda r: r[-2]["measurements"].update(attempt_id=digest("attempt-S1")),
            lambda r: r[-2]["snapshot"].update(bytes=True),
            lambda r: r[-2].update(time_unix=r[-3]["time_unix"] - 1),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno):
                rows, *tail = ledger()
                mutate(rows)
                self.reject_both(pack(rows, *tail))

    def test_1_2_second_sign_change_requires_independent_anchor(self):
        # 750b2d1 L280. Keep time for overhead so the altered history cannot
        # be ruled out simply by subtracting the two event times.
        spent = 10.902986428590
        rows, *tail = ledger(
            sparse=False, compact=True, target_at=(spent - PRIOR) / RATE
        )
        idx = next(i for i, r in enumerate(rows) if r.get("label") == "train-I1-k1-s1")
        for row in rows[idx:-1]:
            row["time_unix"] += 2
            row["elapsed_s"] += 2
            row["projected_spend_to_date_usd"] += 2 * RATE
        data = pack(rows, *tail)
        direct = dict(spent_usd=spent, k4_s=16285, k1_s=16085)
        for clean in (data, bind(data, direct)):
            obs = verify_prefix(**clean)
            self.assertEqual(obs["status"], "OK", obs)
            self.assertAlmostEqual(obs["buffered_margin"], -0.00004, delta=1e-9)
            self.assertAlmostEqual(obs["B"], 16.005382261923)
            self.assertAlmostEqual(obs["R"], 18.093486428590)
            self.assertAlmostEqual(obs["common_s"], 6785)
        rows[idx]["wall_s"] = 9301.2
        d = (9301.2 - 9500) * RATE
        wrong_w = (obs["R"] - obs["B"] - 0.625 * d) / 0.375
        wrong_s = obs["R"] - wrong_w - obs["C"]
        self.assertAlmostEqual(wrong_s, obs["P"])
        self.assertAlmostEqual(
            19.50 - wrong_s - obs["C"] - 1.25 * wrong_w, 0.00004690, delta=1e-8
        )
        bad = pack(rows, *tail)
        refit = dict(spent_usd=obs["P"], k4_s=16283.4, k1_s=16084.6)
        for altered, original in ((bad, data), (bind(bad, refit), bind(data, direct))):
            self.unknown(dict(altered, anchor_sha256=None))
            self.unknown(dict(altered, anchor_sha256=original["anchor_sha256"]))
            self.unknown(dict(original, events=bad["events"]))
        self.unknown(bind(bad, direct))

    def test_published_synthetic_examples_and_clock_delay(self):
        values = [
            (
                1,
                9.467823361557143,
                18.188716218699998,
                16199,
                35900,
                4300,
                13000,
                14300,
            ),
            (
                2,
                16.124554313938095,
                18.64826859965238,
                53423,
                37220,
                4660,
                13500,
                14400,
            ),
        ]
        for seed, b, r, t, w, h, t4, t1 in values:
            archive = pack(*ledger(seed))
            result = verify_prefix(**archive)
            self.assertEqual(result["status"], "OK", result)
            self.assertEqual(result["method"], "recovered")
            for key, expected in dict(
                B=b,
                R=r,
                W=w * RATE,
                S=PRIOR + t * RATE,
                P=PRIOR + (t + 2) * RATE,
                k4_train_s=t4,
                k1_train_s=t1,
                common_s=h,
                k4=(t4 + h) * RATE,
                k1=(t1 + h) * RATE,
                buffered_margin=19.50 - PRIOR - (t + 9000 + 1.25 * w) * RATE,
                unbuffered_margin=19.50 - PRIOR - (t + 9000 + w) * RATE,
            ).items():
                self.assertAlmostEqual(
                    result[key], expected, delta=1e-7 if key.endswith("_s") else 1e-11
                )
            self.assertTrue(result["allowed"])
            direct = dict(spent_usd=PRIOR + t * RATE, k4_s=t4 + h, k1_s=t1 + h)
            forward = verify_prefix(**bind(archive, direct))
            self.assertEqual(forward["method"], "forward")
            self.assertAlmostEqual(forward["W"], w * RATE)
            for altered in (
                dict(spent_usd=result["P"]),
                dict(k1_s=t1 + h + 2),
                dict(k4_s=False),
            ):
                self.unknown(bind(archive, dict(direct, **altered)))
        self.assertLess(result["buffered_margin"], 0)

    def test_two_seconds_change_sign_and_rounded_intervals(self):
        # At m=1 substituting P moves the buffered margin up by .25*(P-S).
        rho = (0.55 + 240 * 0.1 / 672) / 3600
        equality = (19.5 - PRIOR) / rho - 9000 - 1.25 * 37220
        args = pack(*ledger(target_at=equality + 0.25, price=0.55))
        result = verify_prefix(**args)
        self.assertEqual(result["status"], "OK", result)
        self.assertAlmostEqual(result["buffered_margin"], -0.25 * rho)
        wrong_w = result["R"] - result["P"] - result["C"]
        self.assertGreater(19.5 - result["P"] - result["C"] - 1.25 * wrong_w, 0)
        self.unknown(dict(args, usd_tolerance=0.0001))
        self.unknown(pack(*ledger(target_at=equality, price=0.55)))
        self.unknown(pack(*ledger(target_at=equality + 0.25 * 37220, price=0.55)))
        denied = verify_prefix(**pack(*ledger(target_at=equality + 35000, price=0.55)))
        self.assertEqual(denied["status"], "OK")
        self.assertFalse(denied["allowed"])

    def test_clock_and_grid(self):
        for sparse, n in ((True, 2), (False, 2), (False, 3)):
            result = verify_prefix(
                **pack(
                    *ledger(
                        1,
                        delay=0,
                        sparse=sparse,
                        pairs=n,
                        price=0.59 if sparse else (0.36 if n == 2 else 0.26),
                    ),
                    ending=b"\n",
                )
            )
            self.assertEqual(result["status"], "OK", result)
            self.assertAlmostEqual(result["S"], result["P"])
            self.assertEqual(result["m"], n)
            self.assertAlmostEqual(result["common_s"], 4300 if sparse else 14800)

    def test_all_margin_boundaries_at_each_remaining_pair_count(self):
        # Three decisions x three signs x three m x two solution paths.
        cases = [
            (1, dict(sparse=False, compact=True), 0.59, 16285, 16085),
            (2, dict(seed=1), 0.59, 17300, 18600),
            (3, dict(seed=1, pairs=3, sparse=False), 0.26, 27800, 29100),
        ]
        for m, settings, price, x, y in cases:
            rho = (price + 240 * 0.1 / 672) / 3600
            for output, seconds in (
                ("B", 1.25 * x),
                ("buffered_margin", 1.25 * (x + y)),
                ("unbuffered_margin", x + y),
            ):
                for delta in (-0.00004, 0, 0.00004):
                    spent = 19.5 - (9000 + seconds) * rho - delta
                    target = (spent - PRIOR) / rho
                    args = pack(*ledger(**settings, price=price, target_at=target))
                    decision = dict(spent_usd=spent, k4_s=x, k1_s=y)
                    for evidence in (args, bind(args, decision)):
                        with self.subTest(
                            m=m, key=output, delta=delta, direct="decision" in evidence
                        ):
                            if delta:
                                result = verify_prefix(**evidence)
                                self.assertEqual(result["status"], "OK", result)
                                self.assertEqual(result["m"], m)
                                margin = (
                                    19.5 - result["B"]
                                    if output == "B"
                                    else result[output]
                                )
                                self.assertAlmostEqual(margin, delta, delta=1e-11)
                            else:
                                self.unknown(evidence)
                            self.unknown(dict(evidence, usd_tolerance=0.0001))

    def test_full_three_faster_second_pair_and_slower_first(self):
        data = ledger(seed=3, pairs=3, sparse=False, price=0.26)
        for row in data[0]:
            if row.get("label") in (
                "train-I1-k1-s2",
                "train-I1-k4-s2",
                "I1-k4-s2-144",
                "I1-k1-s2-016",
            ):
                row["wall_s"] -= 400
        result = verify_prefix(**pack(*data))
        self.assertEqual(result["status"], "OK", result)
        self.assertEqual((result["k4_train_s"], result["k1_train_s"]), (13500, 14400))
        self.assertAlmostEqual(result["common_s"], 16210)
        self.assertAlmostEqual(result["common_floor_s"], 8 * 1650 + 2650 + 300)

    def test_unpinned_torn_or_missing(self):
        inputs = pack(*ledger())
        for name in inputs.keys() - {"decision"}:
            self.unknown({k: v for k, v in inputs.items() if k != name})
        for field in inputs["pins"]:
            self.unknown(dict(inputs, pins={**inputs["pins"], field: "a" * 64}))
        for raw in (
            inputs["events"][:-1],
            inputs["events"][:-2],
            inputs["events"] + b'{"event":',
            inputs["events"] + b"\r\n",
            inputs["events"].replace(b'"event":', b'"event":null,"event":', 1),
        ):
            self.unknown(
                dict(
                    inputs,
                    events=raw,
                    pins=dict(inputs["pins"], events=sha256(raw).hexdigest()),
                )
            )
        self.unknown(dict(inputs, seed=True))
        self.unknown(dict(inputs, decision={}))

    def test_structural_counterexamples_even_given_matching_hashes(self):
        rows, design, freeze, protocol, seed = ledger()
        for i in range(len(rows)):
            with self.subTest(missing=i):
                self.unknown(
                    pack(rows[:i] + rows[i + 1 :], design, freeze, protocol, seed)
                )
            with self.subTest(duplicate=i):
                self.unknown(
                    pack(
                        rows[:i] + rows[i : i + 1] + rows[i:],
                        design,
                        freeze,
                        protocol,
                        seed,
                    )
                )
        rows[-3], rows[-4] = rows[-4], rows[-3]
        self.unknown(pack(rows, design, freeze, protocol, seed))
        for field in (
            "buffered_usd",
            "remaining_plan_usd",
            "allowed",
            "projected_spend_to_date_usd",
        ):
            data = ledger()
            del data[0][-1][field]
            self.unknown(pack(*data))
        for mutate in (
            lambda r, d, f, p: r[-1].update(allowed=False),
            lambda r, d, f, p: r[-1].update(label="I1-k1-s2"),
            lambda r, d, f, p: r[-1].update(remaining_plan_usd=17),
            lambda r, d, f, p: r[-1].update(projected_spend_to_date_usd=10),
            lambda r, d, f, p: r[-2]["measurements"].update(passed=False),
            lambda r, d, f, p: r[0]["meter"].update(extra_usd=0.01),
            lambda r, d, f, p: r[5]["durations_s"].update(middle=1200),
            lambda r, d, f, p: r[13].update(scale=1),
            lambda r, d, f, p: d.update(hourly_with_disk_usd=0.59),
            lambda r, d, f, p: d.update(order=[[4, 1], [1, 1]]),
            lambda r, d, f, p: d["close_s_by_pairs"].update({"2": 300}),
            lambda r, d, f, p: f.update(protocol_id=digest("different")),
            lambda r, d, f, p: p.update(pairs=3),
            lambda r, d, f, p: r[-1].update(elapsed_s=0),
            lambda r, d, f, p: r[-1].update(time_unix=r[-2]["time_unix"] - 1),
            lambda r, d, f, p: next(
                x for x in r if x.get("label") == "train-I1-k4-s1"
            ).update(wall_s=9000),
        ):
            data = ledger()
            mutate(*data[:4])
            self.unknown(pack(*data))


class FourBits(unittest.TestCase):
    @staticmethod
    def panel(bits):
        scores = {str(i): b for i, b in enumerate(bits + [0] * (541 - len(bits)))}
        return Panel(
            scores,
            {str(i): 0 for i in range(500)},
            {q: {"response_tokens": None} for q in scores},
        )

    @staticmethod
    def frozen(s1, ends):
        def original(p):
            return SimpleNamespace(
                scores={"ifeval": p.IF, "math500": p.math},
                alternatives=[sum(p.IF.values())] * 677,
            )

        return effects(
            original(s1), {(k, 1): original(p) for k, p in ends.items()}, [1]
        )["pairs"][0]

    def compare(self, base, s1, ends):
        table = self.frozen(s1, ends)
        arms = {k: part(base, s1, p) for k, p in ends.items()}
        return contrast(arms, ends, base, s1, table)

    def test_all_sixteen_and_frozen_oracle(self):
        answers = [
            [(0, 0, 0), (0, -1, -1), (-1, 0, 1), (-1, -1, 0)],
            [(1, 1, 0), (1, 0, -1), (0, 1, 1), (0, 0, 0)],
        ]
        signs = []
        for layer in range(4):
            base, s1 = self.panel([layer // 2]), self.panel([layer % 2])
            for cell in range(4):
                ends = {1: self.panel([cell // 2]), 4: self.panel([cell % 2])}
                result = self.compare(base, s1, ends)
                row = result["if_k1_to_k4"][layer + 1]
                self.assertEqual(row["stratum"], f"{layer:02b}")
                losses = tuple(row["arms"][k]["if_loss"]["count"] for k in ("1", "4"))
                delta = result["if_loss_k4_minus_k1"]["count"]
                self.assertEqual((*losses, delta), answers[layer % 2][cell])
                self.assertEqual(row["if_loss_k4_minus_k1"]["count"], delta)
                signs.append(delta)
                for idx, k in enumerate(("1", "4")):
                    values = row["arms"][k]
                    if layer % 2 == 0:
                        self.assertIsNone(values["lost"]["fraction"])
                        self.assertIsNone(values["retained"]["fraction"])
                        self.assertEqual(values["end_pass"]["count"], -losses[idx])
                    else:
                        self.assertEqual(values["lost"]["count"], losses[idx])
                        self.assertEqual(values["retained"]["count"], 1 - losses[idx])
        self.assertEqual([signs.count(x) for x in (1, -1, 0)], [4, 4, 8])

    def test_unaligned_base_reverses_stratum_while_primary_is_unchanged(self):
        s1 = self.panel([1] * 30)
        ends = {1: self.panel([1, 0]), 4: self.panel([0, 1])}
        outputs = [self.compare(self.panel(b), s1, ends) for b in ([0, 1], [1, 0])]
        self.assertEqual([x["if_loss_k4_minus_k1"]["count"] for x in outputs], [0, 0])
        self.assertEqual(
            [x["if_k1_to_k4"][2]["if_loss_k4_minus_k1"]["count"] for x in outputs],
            [1, -1],
        )
        ends[1].IF["0"] = ends[1].IF.pop("0")
        with self.assertRaises(Invalid):
            self.frozen(s1, ends)
