"""e532. Late KL length correction for one frozen pilot. No S1 training entry point."""

PROTOCOL = "4c94328ca03efc6ae7a3468e5745eeb7b975455dee34d8bc1f8a029c335f268b"
SOURCE = "d1513bef5c0988873de9beafb4013e3181a0d7a0615c9926e76502b620dc194a"
WEIGHTS = "c7a4f4d1a28507895a7f7518f4d3611fc552ef2d46ddc84d38477ef7fa528bb4"
PARTIAL = "699e81c50c82526a56c0ee47b15368251cfc8dadc9bf8d7c0a3693bd9c3c65d6"
FAILED = "989d463a8d8d2e778109e5a65fb2a737aff41713a765da2e3c60c81acbad06d0"
PINS = {
    "inputs.json": "6236d067557a96b878959eb5a11ff420b8a99e41d8930bbab61bd39bd4165323",
    "protocol.json": "28eb3045e2ada2b1f3c963680cc2f3c635b74ab2c727a71832b2a3fe8e137b60",
    "runs/S1/terminal.json": "94590da898c4c12b3b69ad4739e5cc3d12fa371c015d631dfa2ac93532831df0",
    "merged/terminal.json": "b8ca830d6e235850682046961c75a80bbebd3e4dae882af3eaf5fdf3fc971b1b",
    "merged/model.safetensors": WEIGHTS,
    "eval/base/000/terminal.json": "4e4c46cce1c46c87d48db355f74fa97f49b401d7d7a526f00a79b54aa901aab3",
}
CONTEXT = 8192
CAP = 2048
