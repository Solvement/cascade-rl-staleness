"""e440. Only the two archived continuous prefixes of job 76564."""
import json
from pathlib import Path

from cascade.eval_contract import FROZEN
from cascade.ifeval_protocol import check
from cascade.provenance import (
    checkpoint_record, content_id, file_sha256, model_fingerprint, require_pinned_source,
)


PINS = {
    "Full-1": ("03ae5b552f8ba3bc14018b1f0a11dfda6360354bd7be272d60dd42241f18f346",
               "f8faf244a556ea0eac70cbea0149f72a25d8a62e383921f07c84b80c53b2aaff"),
    "Full-2": ("1149e240792b5fc230e48f51a65559d045d375597d22893848407168e246cd62",
               "b2645c4bb87516ffea74db430218b2ffef8079789423e1b0ea0705697be24d59"),
}


def validate(args, model, manifest, datasets):
    check(args.twin in PINS and not args.formal and args.adapter and args.model
          and args.step == 16 and not any((args.limit, args.chat_template, args.panel_role,
                                         args.stage1_id, args.baseline_summary, args.reuse_panel))
          and args.benchmarks == ["ifeval", "math500"] and set(datasets) == set(args.benchmarks),
          "Only the diagnostic twin pair at update 16")
    for key in ("seed", "max_new_tokens", "max_model_len", "batch_size"):
        check(getattr(args, key) == FROZEN["greedy"][key], "Altered twin settings")
    for name, (rows, digest) in datasets.items():
        check(manifest["source_revisions"][name] == FROZEN["source_revisions"][name]
              and dict(rows=len(rows), sha256=digest) == FROZEN["benchmarks"][name],
              "Altered twin tasks")
    root = Path("../v0-7a63719/runs/twins")/args.twin
    cp = root/"checkpoint-16"
    check(not cp.is_symlink() and args.adapter.resolve() == cp.resolve()
          and args.output_dir.resolve() == (Path("runs")/("diagnostic-76564-"+args.twin)).resolve(),
          "Require original twin and separate diagnostic output")
    sha, execution = PINS[args.twin]
    index = root/"checkpoint-16.sha256"
    check(file_sha256(index) == sha and file_sha256(root/"execution.json") == execution,
          "Different 76564 source")
    files = sorted(cp.iterdir())
    check(len(files) == 17 and all(f.is_file() and not f.is_symlink() for f in files)
          and index.read_text().splitlines() == [f"{file_sha256(f)}  {f.name}" for f in files],
          "Incomplete or altered twin")
    record = json.loads((root/"execution.json").read_bytes())
    fp = model_fingerprint(model)
    require_pinned_source(model, fp)
    expected = dict(job_id="76564", status="complete", resume=None, stage="S1", steps=16,
                    seed=100, k=1, model_id=content_id(fp), adapter_root=str(root.resolve()))
    check(all(record[k] == v for k, v in expected.items())
          and json.loads((cp/"checkpoint.json").read_bytes()) == checkpoint_record(cp, 16, record),
          "Wrong execution or adapter")
    return dict(diagnostic_only=True, source_job="76564", twin=args.twin,
                checkpoint_manifest_sha256=sha, execution_sha256=execution)


def verify_load(base):
    """Read both real adapters against their pinned base before requesting a GPU."""
    from types import SimpleNamespace
    import gc
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    from peft import PeftModel, get_peft_model_state_dict
    from cascade.eval_assets import DEFAULT_ASSETS as assets
    from cascade.ifeval_protocol import require_protocol

    print(require_protocol(assets), flush=True)
    manifest = json.loads((assets/"manifest.json").read_bytes())
    names = ["ifeval", "math500"]
    datasets = {k: ((assets/(k+".jsonl")).read_bytes().splitlines(), file_sha256(assets/(k+".jsonl")))
                for k in names}
    for name in PINS:
        cp = Path("../v0-7a63719/runs/twins")/name/"checkpoint-16"
        args = SimpleNamespace(twin=name, formal=False, adapter=cp, model=base, step=16, limit=None,
                               stage1_id=None, panel_role=None, baseline_summary=None, reuse_panel=None,
                               output_dir=Path("runs")/("diagnostic-76564-"+name), benchmarks=names,
                               **FROZEN["greedy"])
        record = validate(args, base.resolve(), manifest, datasets)
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16, local_files_only=True), str(cp), local_files_only=True).eval()
        saved = load_file(str(cp/"adapter_model.safetensors"))
        loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
        check(saved and saved.keys() == loaded.keys() and all(
            torch.isfinite(v).all() and torch.equal(v, loaded[k]) for k, v in saved.items()
        ), "Unverified adapter load")
        print(json.dumps(dict(record, loaded=len(saved)), sort_keys=True), flush=True)
        del model, saved, loaded
        gc.collect()
