"""Installed as the private bank/KL package initializer on the alternate card."""

from cascade import continuity as c
from cascade.provenance import file_sha256
from pilot06_fresh import OLD_SOURCE
from pilot06_fresh.criteria import check
from pilot06_tier.stage import HERE, STUDY, verify_plan, lineage

CONTEXT, CAP = 8192, 2048
plan = c.read(STUDY / "protocol.json")
verify_plan(c.read(HERE / "original.json"), plan)
PROTOCOL = plan["protocol_id"]
binding = c.read(STUDY / "evidence/e535-source.json")
SOURCE = binding["s1_source_id"]
WEIGHTS = binding["weights_sha256"]
check(
    binding
    == dict(lineage(plan, binding["gpu"]), s1_source_id=SOURCE, weights_sha256=WEIGHTS)
    and SOURCE != OLD_SOURCE
    and file_sha256(STUDY / "merged/model.safetensors") == WEIGHTS,
    "new S1 binding changed",
)
