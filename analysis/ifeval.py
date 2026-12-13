"""e440 strict IFEval joins and conditional two-key sensitivity."""

from hashlib import sha256
from itertools import product
import json
import random
from string import ascii_letters, ascii_lowercase

from .inputs import document, require, sha, strict_bit, string
from .panels import FROZEN

ID = "ifeval_protocol_id"
REPLAY = "ifeval_replay"
INSTRUCTIONS = 834
# e456 independently archived the full canonical Linux config, including the wrapper.
FORMAL_ID = "b26d74877a48553f7c7d5f1e91a23e14cfac3d633f1e38218e4f29720375f497"
# Zero-based instruction index, minimum count, frozen draw, literal diagnostic.
KEYS = {1122: (1, 4, "t", "#"), 1129: (0, 6, "v", "!")}
PAIRS = tuple(product(ascii_lowercase, repeat=2))
FROZEN_INDEX = PAIRS.index(("t", "v"))
PROFILE = "ifeval_letter_pass"


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def bind(obj, expected):
    require(
        isinstance(obj, dict) and sha(expected) and obj.get(ID) == expected,
        "missing or mixed IFEval protocol",
    )


def check_mentions(expected, *records):
    """KL and training have no letter scoring. Reject a conflicting repeated ID."""
    for record in records:
        if isinstance(record, dict) and ID in record:
            bind(record, expected)


def frozen(path, candidate, *, diagnostic=False):
    require(
        path is not None
        and path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and not path.resolve().is_relative_to(candidate.resolve()),
        "require independent frozen IFEval scoring protocol outside candidate",
    )
    spec = document(path)
    revision = FROZEN["source_revisions"]["ifeval"][1]
    draws = []
    for key, pos, sealed in ((1122, 20, "t"), (1129, 23, "V")):
        seed = sha256(f"{revision}|{key}".encode("ascii")).digest()
        raw = random.Random(int.from_bytes(seed, "big")).choice(list(ascii_letters))
        index, _, letter, _ = KEYS[key]
        require(
            raw == sealed and raw.lower() == letter,
            "e440 isolated draw disagrees with e443",
        )
        draws.append(
            dict(
                key=key,
                prompt_position_one_based=pos,
                instruction_position_one_based=index + 1,
                sha256=seed.hex(),
                raw_choice=raw,
                letter=letter,
            )
        )
    pins = {
        k: v for k, v in FROZEN["scorers"].items() if "instruction_following_eval/" in k
    }
    required = dict(
        schema="cascade-ifeval-e440-v1",
        google_revision=revision,
        rule_sha256="e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8",
        draws_sha256="ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686",
        draws=draws,
        roster_sha256=FROZEN["benchmarks"]["ifeval"]["sha256"],
        checker_sha256=pins,
        langdetect_seed=0,
    )
    dependencies = spec.get("dependencies")
    require(
        canonical(spec) == path.read_bytes()
        and len(pins) == 4
        and canonical({k: spec.get(k) for k in required}) == canonical(required)
        and isinstance(dependencies, dict)
        and all(
            string(dependencies.get(k))
            for k in ("nltk", "langdetect", "absl-py", "immutabledict")
        )
        and all(
            string(spec.get(k))
            for k in ("python", "implementation", "system", "machine")
        )
        and sha(spec.get("wrapper_sha256"))
        and (diagnostic or digest(spec) == FORMAL_ID),
        "invalid or diagnostic IFEval scoring protocol",
    )
    return digest(spec)


def receipt(summary, expected, *, passes=1, directory=None):
    """Join the producer's replay receipt. This does not execute the checker."""
    bind(summary, expected)
    require(
        summary.get("twin") is None and str(summary.get("source_job")) != "76564",
        "step-16 twin is diagnostic only",
    )
    trace = summary.get("traces_sha256")
    proof = dict(
        schema="ifeval-replay-e440-v1",
        ifeval_protocol_id=expected,
        traces_sha256=trace,
        prompts=541 * passes,
        instructions=INSTRUCTIONS * passes,
    )
    require(
        sha(trace) and canonical(summary.get(REPLAY)) == canonical(proof),
        "missing or inconsistent IFEval replay",
    )
    if directory is not None:
        sidecar = directory / "ifeval_protocol.json"
        require(
            sidecar.is_file()
            and not sidecar.is_symlink()
            and sha256(sidecar.read_bytes()).hexdigest() == expected,
            "wrong IFEval protocol file",
        )


def check_export(doc, files):
    """An exported report and its S1 anchor must name the same frozen scorer."""
    if doc["kind"] == "EXPERIMENT":
        require(isinstance(doc.get("continuity"), dict), "missing e401 continuity")
        expected = frozen(files.ifeval_protocol, files.candidate)
        bind(doc, expected)
        bind(doc["s1"].get("eval_evidence"), expected)
        main = doc.get("stage2_protocol", {})
        require(isinstance(main, dict), "expected Stage-2 protocol")
        check_mentions(
            expected,
            doc.get("plan"),
            main,
            main.get("p1_evidence"),
            doc.get("kl_reference"),
            *doc.get("runs", []),
        )
    elif doc["kind"] == "HISTORICAL":
        require(
            ID not in doc and ID not in doc["s1"].get("eval_evidence", {}),
            "cannot relabel versioned IFEval as historical",
        )


def check_row(row, expected, *, b0=False, original=None):
    """Check the exact raw bytes and isolate the only permitted verdict changes."""
    bind(row, expected)
    raw = row.get("raw_response" if b0 else "response")
    require(
        isinstance(raw, str)
        and sha256(raw.encode("utf-8")).hexdigest() == row.get("raw_response_sha256"),
        "IFEval raw response mismatch",
    )
    if b0:
        for marker in ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>"):
            raw = raw.partition(marker)[0]
        _, marker, tail = raw.partition("</think>")
        answer = row.get("response")
    else:
        _, marker, tail = raw.rpartition("</think>")
        answer = row.get("answer")
    require(
        answer == (tail.strip() if marker else raw), "IFEval checker input mismatch"
    )
    strict_bit(row, checks_required=True)
    key, bits = row.get("key"), row["instruction_correct"]
    require(type(key) is int, "invalid IFEval key")
    changed = None
    if key in KEYS:
        changed, threshold, letter, _ = KEYS[key]
        require(
            len(bits) == 2
            and bits[changed] is (answer.lower().count(letter) >= threshold),
            "wrong e440 IFEval frequency decision",
        )
    history = {"first_verdict", "original_row_sha256", "changed_instructions"}
    if b0:
        history.add("original_batch_sha256")
    if original is not None or history.intersection(row):
        first = row.get("first_verdict")
        require(
            isinstance(first, dict)
            and first.keys() == {"correct", "instruction_correct"},
            "missing original IFEval verdict",
        )
        strict_bit(first, checks_required=True)
        previous = first["instruction_correct"]
        differences = [
            i + 1 for i, (a, b) in enumerate(zip(previous, bits, strict=True)) if a != b
        ]
        require(
            (not differences or changed is not None and differences == [changed + 1])
            and canonical(differences) == canonical(row.get("changed_instructions"))
            and (not b0 or sha(row.get("original_batch_sha256"))),
            "IFEval change outside the two frequency instructions",
        )
        reconstructed = {
            k: v
            for k, v in row.items()
            if k not in history and k not in (ID, "raw_response_sha256")
        }
        prior = digest({**reconstructed, **first})
        require(
            prior == row.get("original_row_sha256")
            and (original is None or prior == digest(original)),
            "IFEval original row mismatch",
        )
    return answer, bits


def strict_options(key, text, bits):
    """Strict prompt outcome for a..z then the literal punctuation, without text."""
    index, minimum, _, symbol = KEYS[key]
    lower = text.lower()
    return "".join(
        "1" if bits[1 - index] and lower.count(c) >= minimum else "0"
        for c in ascii_lowercase + symbol
    )


def scenarios(panel):
    """Validated key-level outcomes. The last row is the separate literal diagnostic."""
    import numpy as np

    ids, profile = panel.get("if_pass"), panel.get(PROFILE)
    require(
        isinstance(ids, dict)
        and len(ids) == 541
        and all(type(v) is int and v in (0, 1) for v in ids.values())
        and sum(ids.values()) == panel.get("if_correct")
        and isinstance(profile, dict)
        and profile.keys() == set(map(str, KEYS)),
        "incomplete IFEval pairing evidence",
    )
    a, b = (profile[str(k)] for k in KEYS)
    require(
        all(
            isinstance(x, str) and len(x) == 27 and set(x) <= {"0", "1"} for x in (a, b)
        ),
        "invalid IFEval letter outcomes",
    )
    result = np.array([*product(a[:26], b[:26]), (a[-1], b[-1])], dtype=int)
    require(
        result[FROZEN_INDEX].tolist() == [ids.get(str(k)) for k in KEYS],
        "frozen decisions disagree with letter evidence",
    )
    return result


def gate(base, s1):
    from .metrics import transitions

    for panel in (base, s1):
        bind(panel.get("eval_evidence"), FORMAL_ID)
    left, right = scenarios(base), scenarios(s1)
    paired = transitions(base["if_pass"], s1["if_pass"])
    require(paired is not None, "different S1 and base prompt keys")
    gain = paired["01"] - paired["10"]
    changes = (right - left).sum(axis=1)
    gains = gain + changes - changes[FROZEN_INDEX]
    passes = gains[:-1] >= 28
    return dict(
        n=541,
        base_correct=base["if_correct"],
        s1_correct=s1["if_correct"],
        paired_transitions=paired,
        net_correct=gain,
        gain_pp=100 * gain / 541,
        minimum_net_correct=28,
        passed=gain >= 28,
        letter_sensitivity=dict(
            diagnostic_only=True,
            combinations=676,
            pair_order="1122 a-z outer, 1129 a-z inner",
            net_by_pair=gains[:-1].tolist(),
            min_net=int(gains[:-1].min()),
            max_net=int(gains[:-1].max()),
            passes=int(passes.sum()),
            flips=int((passes != (gain >= 28)).sum()),
            literal=dict(net_correct=int(gains[-1]), passed=bool(gains[-1] >= 28)),
        ),
    )


def alternatives(correct, observations, seeds):
    """Return counts in shared (a,a) ... (z,z) order and a separate literal count.

    observations maps (prompt key, sample seed) to the scored answer and all
    instruction bits. The caller verifies coverage of the other 539 prompts.
    """
    require(
        set(observations) == set(product(KEYS, seeds)),
        "missing IFEval sensitivity cell",
    )
    fixed = correct
    hits = {
        key: dict.fromkeys(ascii_lowercase + symbol, 0)
        for key, (_, _, _, symbol) in KEYS.items()
    }
    for (key, _), (text, bits) in observations.items():
        fixed -= int(all(bits))
        for letter, passed in zip(
            hits[key], strict_options(key, text, bits), strict=True
        ):
            hits[key][letter] += int(passed)
    counts = [fixed + hits[1122][a] + hits[1129][b] for a, b in PAIRS]
    return counts, fixed + hits[1122]["#"] + hits[1129]["!"]
