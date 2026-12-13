"""Formal evidence preserved across the E0 export boundary through 35fa992."""

from hashlib import sha256

from .inputs import require, sha
from .metrics import crossing
from . import banks, ifeval, panels
from .banks import HOLDOUTS as HOLDOUTS
from .panels import CORE as CORE, FULL as FULL
from .pool import digest
from .s1 import verify_source

SOURCE_ID = "8922df67227a992c8624e60442f0b455a7a7e5804de384861f931e0d77025b85"
panel_scope = panels.scope
SELECTION = ("attempt_id", "cell_id", "terminal_id", "register_id", "snapshot_id")


def source_join(obj, expected, *, required=True):
    """8c51115 supplies the ID on the evaluation, bank reference and math run."""
    require(
        isinstance(obj, dict)
        and obj.get("kind", "EXPERIMENT") == "EXPERIMENT"
        and obj.get("diagnostic_only", False) is False
        and obj.get("twin") is None
        and str(obj.get("source_job")) != "76564"
        and obj.get("s1_source_id", None if required else expected) == expected
        and sha(expected),
        "diagnostic or mismatched S1 source ID",
    )


def check_panel(point, step, stage, baseline=None):
    meta = point["eval_evidence"]
    expected = meta.get(ifeval.ID)
    if baseline is not None:
        initial = baseline["eval_evidence"]
        expected = initial.get(ifeval.ID)
    if expected is not None or ifeval.ID in meta or ifeval.REPLAY in meta:
        ifeval.receipt(meta, expected)
    benchmarks = meta.get("benchmarks")
    panels.check_header(meta, benchmarks, step, stage)
    for name, row in benchmarks.items():
        source_join(row, meta["s1_source_id"], required=False)
        ifeval.check_mentions(meta.get(ifeval.ID), row)
        require(
            isinstance(row, dict)
            and type(row.get("n")) is int
            and row["n"] == FULL[name]
            and type(row.get("correct")) is int
            and 0 <= row["correct"] <= row["n"]
            and sha(row.get("dataset_sha256"))
            and sha(row.get("ids_sha256")),
            f"invalid {name} panel evidence",
        )
        if baseline is not None:
            initial = baseline["eval_evidence"]["benchmarks"][name]
            require(
                all(row[k] == initial[k] for k in ("dataset_sha256", "ids_sha256")),
                f"{name} evaluation roster mismatch",
            )
    require(
        benchmarks["ifeval"]["correct"] == point.get("if_correct")
        and benchmarks["math500"]["correct"] == point.get("math_correct")
        and isinstance(point.get("if_pass"), dict)
        and benchmarks["ifeval"]["ids_sha256"] == digest(sorted(point["if_pass"])),
        "formal scores differ from panel evidence",
    )


def require_matched_panels(points, evaluations, levels):
    """Check both saved endpoints of each available first primary crossing."""
    for target in levels:
        if target <= max(p["gain"] for p in points):
            bracket = crossing(points, target)
            for side in ("left", "right"):
                step = bracket[side]["step"]
                if step:
                    require(
                        evaluations[step]["eval_evidence"]["panel_scope"] == "full",
                        f"missing full matched panel at step {step}",
                    )


def check_reference(ref, *, source_id=None):
    require(
        ref.get("formal") is True
        and sha(ref.get("s1_source_id"))
        and (source_id is None or ref["s1_source_id"] == source_id)
        and sha(ref.get("token_sha256"))
        and ref.get("sources_sha256") == HOLDOUTS
        and ref.get("max_new_tokens") == 2048
        and ref.get("chat_template", "missing") is None
        and ref.get("repetition_penalty") == 1,
        "invalid formal bank, S1 source, token or holdout hashes",
    )
    source_join(ref, ref["s1_source_id"])
    banks.check_bindings(ref)


def check_merge(merge, *, s1_files=None, roots=()):
    require(
        isinstance(merge, dict) and merge.get("diagnostic_only") is False,
        "formal S1 requires explicit diagnostic_only=false",
    )
    require(
        merge.get("source_id") == SOURCE_ID
        and sha(merge.get("model_id"))
        and merge.get("model_id") != SOURCE_ID
        and all(
            type(merge.get(field)) in (int, float) and 0 <= merge[field] <= 0.001
            for field in ("merged_to_reload_max_abs", "repeat_max_abs")
        ),
        "invalid formal merge source or reload drift",
    )
    verify_source(merge, s1_files, roots)
    # The published interchange has valid byte hashes, even with its label stripped.
    # Its dummy model and stand-in weights cannot establish experimental eligibility.
    require(
        merge["model_id"] != sha256(b"synthetic model").hexdigest()
        and merge["adapter_sha256"] != sha256(b"fixture").hexdigest(),
        "published SYNTHETIC S1 fixture cannot authorize EXPERIMENT",
    )


def check_evidence(
    point, step, ref, *, allow_savings, require_kl, stage="S1", baseline=None
):
    """Check each producer's own step and formal flag, including the step-zero gate."""
    ev = point.get("eval_evidence")

    def valid(meta):
        return (
            isinstance(meta, dict)
            and meta.get("formal") is True
            and type(meta.get("step")) is int
            and meta["step"] == step
            and meta.get("model_id") == ref["model_id"]
            and meta.get("s1_source_id") == ref["s1_source_id"]
            and "adapter_id" in meta
            and meta["adapter_id"] == point.get("adapter_id")
            and (sha(meta["adapter_id"]) if step else meta["adapter_id"] is None)
        )

    source_join(point, ref["s1_source_id"], required=False)
    source_join(ev, ref["s1_source_id"])
    ifeval.check_mentions(ev.get(ifeval.ID), point, ref)
    require(valid(ev), "diagnostic or mismatched evaluation step, model or adapter")
    check_panel(point, step, stage, baseline)
    if not require_kl and "forward_kl" not in point and "kl_evidence" not in point:
        return
    score = point.get("kl_evidence")
    source_join(score, ref["s1_source_id"])
    require(valid(score), "diagnostic or mismatched KL step, model or adapter")
    require(
        all(
            score.get(field) == ref[field]
            for field in ("token_sha256", "responses_sha256", "sources_sha256")
        ),
        "KL hash drift",
    )
    scope = score.get("scope")
    domains = point.get("forward_kl")
    require(isinstance(domains, dict), "missing scored domains")
    ifeval.check_mentions(ev.get(ifeval.ID), score, *domains.values())
    for metric in domains.values():
        source_join(metric, ref["s1_source_id"])
    savings = score.get("savings_sha256")
    if scope == "i1_savings":
        require(
            allow_savings
            and step % 48 != 0
            and set(domains) == {"math"}
            and sha(savings),
            "unapproved I1 savings scope",
        )
    else:
        require(
            scope == "dual"
            and set(domains) == {"math", "if"}
            and (savings is None or (allow_savings and sha(savings))),
            "invalid formal dual scope",
        )
    banks.check_metrics(ref, domains, score.get("domain_proofs"))


def evidence(summary, ref=None):
    result = {f: summary.get(f) for f in ("formal", "step", "adapter_id")}
    for key in SELECTION:
        if key in summary:
            result[key] = summary[key]
    if ref is None:
        if ifeval.ID in summary:
            result[ifeval.ID] = summary[ifeval.ID]
            result[ifeval.REPLAY] = summary[ifeval.REPLAY]
        result["model_id"] = summary.get("model_id")
        result["s1_source_id"] = summary.get("s1_source_id")
        result.update(panels.header(summary))
    else:
        check_reference(ref)
        result.update(
            {
                f: ref[f]
                for f in (
                    "model_id",
                    "s1_source_id",
                    "token_sha256",
                    "sources_sha256",
                    "responses_sha256",
                )
            }
        )
        result.update(
            scope=summary.get("scope"), savings_sha256=summary.get("savings_sha256")
        )
    return result
