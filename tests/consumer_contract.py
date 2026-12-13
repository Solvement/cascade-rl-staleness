"""Read only disposable producer fixtures with the pinned 00ca452 analysis checkout."""
import json
from pathlib import Path
import sys


def check(root, kind, directory, source):
    sys.path.insert(0, str(Path(root).resolve()))
    from analysis.design import validate_protocol
    from analysis.e0 import evaluation
    from analysis.formal import check_reference, source_join
    from analysis.pool import digest

    path = Path(directory)
    if kind == "panel":
        point = evaluation(path, None, dict(formal=True, s1_source_id=source))
        assert point["eval_evidence"]["panel_scope"] == "full"
        assert point["eval_evidence"]["s1_source_id"] == source
    elif kind == "protocol":
        p = json.loads(path.read_bytes())
        plan = dict(p, s1_gate_model_id=p["stage1_id"], learning_rate=p["shared_lr"],
                    gain_levels_pp=p["grid_pp"], p1_step48_means_pp={"1": 3.19, "8": 4})
        source_join(p, source)
        validate_protocol(plan, p, digest(p))
    elif kind == "bank":
        meta = json.loads((path/"reference.json").read_bytes())
        check_reference(meta, source_id=source)
        records = [json.loads(t) for t in (path/"responses.jsonl").read_bytes().splitlines()]
        for d in ("math", "if"):
            selected = [r for r in records if r["domain"] == d]
            b = dict(meta["domain_banks"][d])
            source_join(b, source)
            stored = b.pop("bank_id")
            assert stored == digest(b) and b["domain"] == d
            assert b["rows_sha256"] == digest(selected) and len(selected) == 1024
            assert b["holdout_sha256"] == meta["sources_sha256"][d]
            assert b["token_sha256"] == digest([[r["domain"], r["source_row"], r["sample"],
                                                r["prompt_token_ids"], r["response_token_ids"]]
                                               for r in selected])
    else:
        raise ValueError(kind)


if __name__ == "__main__":
    check(*sys.argv[1:])
