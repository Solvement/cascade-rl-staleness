# Sources, execution and byte identity

The [repository](https://github.com/Solvement/cascade-rl-staleness) contains a selected source snapshot. The revision IDs below identify historical source objects. They need not resolve in an export with fresh history. [SHA256SUMS](../SHA256SUMS) covers the actual public bytes, including documents, serialized inputs, analysis and figure generators, figures and the PDF, excluding only itself. It is an integrity check, not proof of when a measurement occurred.

## Included files

| Paths under `code/` | Source object | Role |
|---|---|---|
| `cascade/`, `pilot06/`, `pilot06_{ops,fresh,recovery,tier}/`, `hpc/{resume_probe.py,summarize.py,data.sha256}`, `requirements-*.txt`, `.gitattributes` | `490542f763c50d9cb496436acf1336572374265b` | Local training, scoring, data and controller source. The three supporting files under `hpc/` are local imports or checksums. |
| `pilot06_analysis/` | `818ef0366d5a15159d0cc66c7e75928d07d50ea5` | Frozen primary analyzer, including synthetic tests |
| `pilot06_companion/` | `542e28ffda4600a201a3e50b2f80ec06df09c58f` | Later offline diagnostics and prefix checks |
| `toy-model/{toy,docs/toy}/` | `eb07649d9fc9bcb277c5090410a8cde64d5e23b3` | GRU code, logs, analyses and original plots |

These are source revisions. The distribution changes documentation and the files identified below. The pilot calls `cascade.train.reward_function` from `pilot06/training.py`. That function imports `cascade.rewards`, which imports `if_adapter.check_constraint`. The adapter is part of the training path.

## Distribution changes

| Files under `code/` | Difference from the source revisions |
|---|---|
| `cascade/ifevalg/` | Two added comment headers. The exact per-file comparison is below. |
| `pilot06/inputs.py`, `pilot06_ops/forecast.py` | Removed job identifiers from comments. Computations are unchanged. |
| `pilot06/test_pilot.py` | The optional private check uses descriptive fixture directories for the screening records and base protocol. It still checks the original hashes. |
| `cascade/ifeval_rescore.py` | The 1.7B base replay labels its provenance with `source_label` and groups results under `qwen-1.7b-base`. The private job key and identifier are omitted. Original trace, summary, 8B protocol and runtime checks remain mandatory. |
| `cascade/evaluate.py` | Rejects the private twin diagnostic, including adapters in a `twins` directory. The private `twin_eval.py` module is omitted. |
| `cascade/s1_source.py` | Refuses to seal or verify a private 1.7B replacement source. Keeps the shared terminal record checks. The 0.6B merge uses `pilot06/training.py`. |
| `cascade/continuity.py` | Refuses historical scheduler registration and shared allocations. The private allowlist and exception cannot be used here. |

With LF bytes, `python -B -c "from pilot06.inputs import code_id; print(code_id())"` from `code/` gives `2ce0cefc55b09de2150781bfa03f1ec5537738ec0561cf88bc1027c43f34e998`. The same calculation on the source snapshot before distribution edits gave `508d4251a077c2cc2739b90454c7c9836c5419ef95f533a0fffda2f40ef76e4d`. Both describe local files. Neither identifies an executed archive. The code ID includes the checker and other Cascade sources. The 8B protocol independently hashes six source files, including `evaluate.py`. New receipts therefore carry different source identities. The original input pins, test scorer hashes and historical gates are unchanged. A new package cannot resume an old run by substituting a new digest.

## Execution records

| Stage | Execution archive SHA-256 prefix | Engineering correspondence | Packaged primary analysis |
|---|---|---|---|
| First A40 | `2ed60f80` | Files consistent with `1d05625` or `4d3d1a3` | `4a38ee5` |
| RTX A5000 | `5e2b627f` | `e87352b` | `818ef03` |
| Final A40 | `9c1ae226` | Inherited A5000 package plus nine files. Tier initialization matches `e14ecef` or `cb82ef4`. | `818ef03` |

These are archive fingerprints recorded during reconstruction, distinct from timing archives (`09641b45`, `4758d679`, `e6997d5f` respectively). One source comparison required line-ending normalization. The local controller revision `490542f` includes a later window change. The packaged files cannot be reconstructed byte for byte from that revision alone. The companion was never the deployed primary analyzer. A5000 and final A40 shared the input identity recorded in `pilot06_fresh/__init__.py` (prefix `6236d067`). No archive, raw response, account record or model weights are distributed.

## Exploratory D1 release

The [decision history](../docs/plan/PLAN.md) separates D1 from the original base repeat. D1 retained the frozen training, scoring and sparse protocol. A separate private host handled recovery, identity checks, the exception to the failed repeat and protected shutdown. Its deployment and credentials are excluded from this source distribution. The original baseline gate remains executable and still rejects the original repeat.

The [D1 tables](../results/pilot-0.6B/D1.md) derive from the verified A40 base and fresh S1 records. The release groups exact prompt matches by domain, binary scores, length caps and prediction presence. It publishes numerical update summaries and selected checks. Matching and scoring took place before aggregation. The [public reader](../results/pilot-0.6B/recompute_d1.py) and [Figure 4 generator](../report/figs/make_d1.py) are new analysis code. No original questions, response text, individual IDs, operational logs, adapters or account records are included in these additions.

## Results and report

- Public aggregate and timing sources derive from `78cb21b1f5a3b5d143d3c4b8a268dc437a55da8f`. The [8B table](../results/b0/b0-greedy-transitions.json) has a descriptive filename and omits the top-level `job` field. It retains the campaign and map fingerprints, fixed margins and paired counts used for Figure 1. The public base table transcribes the earlier report (`e2b279f`). Its old table reference identifies that draft. The two concordant cells are derived. Protocol metadata in this file is historical, not an independent check on weight bytes.
- `results/pilot-0.6B/{FINAL-A40.md,timing-final-a40.json,recompute_final_a40.py,test_final_a40.py}` are from `c80779fbe6ab76b7a9a78c20c2d091755958a16e`. The replay checks arithmetic on the supplied numbers. The stop request, balance observation and historical training diagnostics are separately reported observations.
- The text builds on source `7df073dec0d32d6e533865365afdd687b8f5bee7`. The current report uses standard LaTeX article formatting. Its new print figures use `report/figs/make_b0_transitions.py` and `make_gru.py`. Figure 2 reads `summary.json` and Figure 3 reads `mechanism.json`. The original plots under `toy-model/docs/toy/` have different layouts. All are covered by the file manifest.

## Training checker provenance

A byte comparison of the three IFEvalG files and root `LICENSE` from [Open Instruct at 2fb477b](https://github.com/allenai/open-instruct/tree/2fb477bcb24267395764bebcaa453521ed1fa437/open_instruct/IFEvalG) with `490542f:cascade/ifevalg/` found only two differences, both relative imports consistent with `490542f:docs/data.md`. This distribution adds only the two modification notices shown below. `instructions_util.py` and `LICENSE` are byte-identical across all three versions. A separate check of GitHub's complete recursive tree for the upstream commit (1,438 entries, `truncated=false`) found no `NOTICE` path.

| Upstream file or terms | Frozen project copy | Distributed file |
|---|---|---|
| `instructions.py` | Local `from . import instructions_util` | Added a modification notice above the copyright. |
| `instructions_registry.py` | Local `from . import instructions` | Added a modification notice above the copyright. |
| `instructions_util.py` | No documented project edit | Same bytes as the frozen utility. |
| Apache 2.0 | Google Research headers and full `LICENSE`. No separate NOTICE in the frozen directory. | All headers and [license text](cascade/ifevalg/LICENSE) retained. |

Run `python -B results/verify_checker.py` from the repository root on the LF export. It checks the two notices literally, removes only those prefixes in memory, compares syntax trees and checks all four frozen SHA-256 values. The public hashes are also in the file manifest. This test covers the project-to-distribution step only.

With a local copy of the pinned Open Instruct Git objects, run `python -B results/verify_checker.py --upstream-repo /path/to/open-instruct`. This reads the fixed commit without fetching, prints per-file hashes and source diffs, and flags unexpected changes or additional terms and notices at the repository, package and checker levels. Inspect those differences and retain any applicable attribution under [Apache 2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) before redistribution. Missing objects cause an error.

## Attribution and terms

- The project adapter [if_adapter.py](cascade/if_adapter.py) maps RLVR constraint names and implements special forms including counts, paragraph separators, options and repeat prefixes. Passing a constraint does not ensure a useful answer.
- The test scorers come separately from [Google IFEval](https://github.com/google-research/google-research/tree/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval) and [AllenAI IFBench](https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d). Their licenses accompany prepared assets. IFBench distinguishes code (Apache 2.0) and data (ODC-BY-1.0). RLVR-IFeval is attributed to AllenAI (ODC-BY). The [panel manifest](cascade/formal_panel.json) lists the pinned dataset and scorer revisions and hashes. The local IFEval wrapper fixes two random letter draws. Math scoring uses [Math-Verify 0.9.0](https://pypi.org/project/math-verify/0.9.0/).
- Models, data and external libraries retain their respective terms. No additional license for the project is granted here. See [model instructions](pilot06/README.md) for NVIDIA, Qwen, TRL, vLLM and dataset sources. See the [report](../report/main.pdf) for citations, individual contributions and AI assistance.
