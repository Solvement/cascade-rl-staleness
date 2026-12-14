"""Entry bindings for the separately packaged pilot06_bound bank and KL workers."""

from cascade import continuity as c
from cascade.provenance import file_sha256
from pilot06_fresh import OLD_SOURCE
from pilot06_fresh.criteria import check, verify_refreeze
from pilot06_fresh.stage import HERE, STUDY, lineage

CONTEXT, CAP = 8192, 2048
plan = c.read(STUDY / "protocol.json")
verify_refreeze(c.read(HERE / "original.json"), plan)
PROTOCOL = plan["protocol_id"]
binding = c.read(STUDY / "evidence/e533-source.json")
SOURCE = binding["s1_source_id"]
WEIGHTS = binding["weights_sha256"]
check(
    binding == dict(lineage(plan), s1_source_id=SOURCE, weights_sha256=WEIGHTS)
    and SOURCE != OLD_SOURCE
    and c.read(STUDY / "evidence/e533.json") == lineage(plan)
    and file_sha256(STUDY / "merged/model.safetensors") == WEIGHTS,
    "new merge changed",
)
