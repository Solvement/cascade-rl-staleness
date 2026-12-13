"""Formal evidence preserved across the E0 export boundary (a046b42)."""

from .inputs import require, sha

# Pinned a046b42:hpc/data.sha256, independently checked by verify_e0.
HOLDOUTS = {
    "math": "b4ea1efea4420483d60e7d271ea014bd436d06fc2b641bfb05837bd98fbe099c",
    "if": "3c9365280f292412b7e9133d985c2dbf6aa1c63751a396aaa816f949d39ca6c5",
}
SOURCE_ID = "8922df67227a992c8624e60442f0b455a7a7e5804de384861f931e0d77025b85"


def check_reference(ref):
    require(
        ref.get("formal") is True
        and sha(ref.get("token_sha256"))
        and ref.get("sources_sha256") == HOLDOUTS
        and ref.get("max_new_tokens") == 2048
        and ref.get("chat_template", "missing") is None
        and ref.get("repetition_penalty") == 1,
        "invalid formal bank, token or holdout hashes",
    )


def check_merge(merge):
    require(
        merge.get("source_id") == SOURCE_ID
        and merge.get("model_id") != SOURCE_ID
        and all(
            type(merge.get(field)) in (int, float) and 0 <= merge[field] <= 0.001
            for field in ("merged_to_reload_max_abs", "repeat_max_abs")
        ),
        "invalid formal merge source or reload drift",
    )


def check_evidence(point, step, ref, *, allow_savings, require_kl):
    """Check each producer's own step and formal flag, including the step-zero gate."""
    ev = point.get("eval_evidence")

    def valid(meta):
        return (
            isinstance(meta, dict)
            and meta.get("formal") is True
            and type(meta.get("step")) is int
            and meta["step"] == step
            and meta.get("model_id") == ref["model_id"]
            and "adapter_id" in meta
            and meta["adapter_id"] == point.get("adapter_id")
            and (sha(meta["adapter_id"]) if step else meta["adapter_id"] is None)
        )

    require(valid(ev), "diagnostic or mismatched evaluation step, model or adapter")
    if not require_kl and "forward_kl" not in point and "kl_evidence" not in point:
        return
    score = point.get("kl_evidence")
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


def evidence(summary, ref=None):
    result = {f: summary.get(f) for f in ("formal", "step", "adapter_id")}
    if ref is None:
        result["model_id"] = summary.get("model_id")
    else:
        check_reference(ref)
        result.update(
            {
                f: ref[f]
                for f in (
                    "model_id",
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
