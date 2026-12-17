"""Frozen Qwen feature extractor. This module never opens the test label file."""

import hashlib
import json
import time

import torch
import torch.nn.functional as F
import transformers as hf
from bandit import prompt
from storage import EXPECTED


def pack(rows, pad, device):
    width = max(len(x) for x in rows)
    x = torch.full((len(rows), width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, v in enumerate(rows):
        x[i, -len(v) :] = torch.tensor(v, device=device)
        mask[i, -len(v) :] = 1
    return x, mask


def extract(where, items, catalog, dest):
    assert hashlib.sha256((where / "config.json").read_bytes()).hexdigest() == EXPECTED["config"], (
        "Expected Qwen3.5-2B configuration"
    )
    tok = hf.AutoTokenizer.from_pretrained(where, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    assert tok.is_fast
    net = (
        hf.AutoModelForCausalLM.from_pretrained(
            where,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            use_safetensors=True,
        )
        .requires_grad_(False)
        .cuda()
        .eval()
    )
    assert all(len(tok.encode(c, add_special_tokens=False)) == 1 for c in "ABCD")
    letters = torch.tensor(
        [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"], device="cuda"
    )
    rows = []
    for k, v in sorted(items.items()):
        for t in range(2):
            s = tok.apply_chat_template(
                [dict(role="user", content=prompt(v, t, catalog))],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            a = s.index(v["text"])
            b = a + len(v["text"])
            inp = tok(s, add_special_tokens=False, return_offsets_mapping=True)
            token = inp.input_ids
            valid = [int(lo < b and hi > a) for lo, hi in inp.offset_mapping]
            assert 0 < sum(valid) and len(token) <= 500
            rows.append((k, t, token, valid))
    rows.sort(key=lambda v: len(v[2]))
    xs = {k: {} for k in items}
    zs = {k: {} for k in items}
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(rows), 20):
            block = rows[i : i + 20]
            x, m = pack([q[2] for q in block], tok.pad_token_id, "cuda")
            cm = pack([q[3] for q in block], 0, "cuda")[0].float()
            cm = cm / cm.sum(-1, keepdim=True)
            z = net(
                input_ids=x,
                attention_mask=m,
                position_ids=(m.cumsum(-1) - 1).clamp_min(0),
                use_cache=False,
                logits_to_keep=1,
                output_hidden_states=True,
                return_dict=True,
            )
            h = z.hidden_states

            def pool(x):
                return F.normalize((x.float() * cm[:, :, None]).sum(1))

            # Shared content and context features. No ground-truth label or task-specific output head.
            vec = F.normalize(
                torch.cat(
                    [
                        pool(h[len(h) // 2]),
                        pool(h[-5]),
                        F.normalize(h[-5][:, -1].float()),
                        F.normalize(h[-1][:, -1].float()),
                    ],
                    1,
                )
            ).cpu()
            log = z.logits[:, -1].index_select(-1, letters).float().cpu()
            for j, (k, t, _, _) in enumerate(block):
                xs[k][t] = vec[j].clone()
                zs[k][t] = log[j].clone()
            if i % 800 == 0:
                print("features", i, len(rows), round(time.monotonic() - start, 1), flush=True)
    out = {
        k: {
            "x": torch.stack([xs[k][i] for i in range(2)]),
            "z": torch.stack([zs[k][i] for i in range(2)]),
        }
        for k in sorted(items)
    }

    torch.save(out, dest)
    meta = dict(
        n=len(out),
        gpu=torch.cuda.get_device_name(),
        config=EXPECTED["config"],
        dim=vec.shape[-1],
        hf=hf.__version__,
        torch=torch.__version__,
        peak=torch.cuda.max_memory_allocated() / 2**30,
    )
    print(meta, flush=True)
    dest.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
