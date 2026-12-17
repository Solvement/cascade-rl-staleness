# When does routing protect newly learned decisions?

**Kevin Yang · NYU Deep Learning · Project 3**  
[Read the seven-page report](Project3.pdf) · [Check the evidence](EVALUATION.md) · [Retrain from public data](REPLAY.md) · [Supervised controls](control/README.md)

A complaint classifier first learns four local codes for bank accounts (A), then a different interpretation of the same codes for cards (B). We track the **same cases** across the frozen model, the first trained policy and each continuation. The question is whether a soft, margin-limited update can retain decisions just acquired on A while learning B.

This branch contains the final study. The default branch holds earlier work. The public release includes analysis, training code, anonymous predictions, tables, curves and the report source. It omits narratives, complaint identifiers, private feature caches, credentials and weights.

## Reproduce the main results offline

Use Python 3.11–3.14 in an empty environment. The quick check was tested with Python 3.14.3 and NumPy 2.3.4. No model downloads, GPU, NYU account or network calls are needed after installation.

```sh
git clone --single-branch --branch project3-acquired-routing https://github.com/Solvement/cascade-rl-staleness.git acquired-routing
cd acquired-routing
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify.py
```

In Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`, or use `.\.venv\Scripts\python.exe` in place of `python` after creating the environment. Keep Python assertions enabled.

[verify.py](verify.py) runs nine scoring tests, regenerates the NYU result summaries and full threshold curves in memory, checks the CPU replay and supervised comparisons, and verifies the page 5 case from the logits. It leaves all archived files unchanged. To write new JSON and CSV files, run `python -B evaluate.py --output recomputed`. The [evaluation guide](EVALUATION.md) describes the schema, ties, intervals, statistical comparisons and exact threshold enumeration.

## What happened on the later 1,600 complaints?

An acquired account case belongs to G when neither prompt view was strictly correct before A and both were correct after A. It is lost if either view fails after B. Lower loss is better. Accuracy requires a unique correct winner on both views. Every number below is a percentage averaged over three NYU runs. The same test cases appear in both conditions. We trained and evaluated the hidden condition with the product name removed.

| Product information | Policy | Final account accuracy | Final card accuracy | Lost from G |
|---|---|---:|---:|---:|
| Named | Plain continuation | 30.75 | 64.50 | 56.64 |
| Named | Shield | 55.46 | 64.50 | 1.33 |
| Named | Binary | 55.71 | 64.50 | 0.00 |
| Hidden | Plain continuation | 30.04 | 68.67 | 61.06 |
| Hidden | Shield | 45.79 | 68.21 | 19.98 |
| Hidden | Binary | 45.96 | 68.04 | 18.73 |

**Why a simpler switch wins on retention.** Shield limits how much of the new update to apply. A matched Hard switch takes the full update only where Shield does, falling back to A elsewhere. On G, A already answers both views correctly. Every Shield success there therefore survives under Hard. With product hidden, partial updates cost seven additional acquired decisions and recover one extra card decision across all three seeds. The fixed 0.5 Binary switch is a second, distinct control.

**Where the switch fails.** With product hidden, none of the [7,337 distinct shared threshold choices](scores/hidden_frontier.csv) keeps both accuracy drops within three percentage points of their reference checkpoints. The smallest combined drop is 8.25 points. This diagnostic uses test labels to bound this particular learned score and these endpoints. Other routers or representations may perform differently.

**What the model learns.** The complaints and reported issues come from the [CFPB public narrative archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). The four-letter coding scheme is simulated. The backbone is frozen [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). We optimize a 32,772-parameter linear policy with one-step match rewards. Results concern local code decisions. Correct codes alone cannot establish eight-way dispatch accuracy or new knowledge in the backbone.

## From the source data to training and figures

1. Follow [REPLAY.md](REPLAY.md) to install the full training stack, reconstruct the 4,800-example timeline and extract features. The builder validates three official ZIPs and eight prepared files against [SHA-256 fingerprints](train/expected.json). We verified a fresh download and reconstruction. Store public text and intermediate files outside this checkout.
2. Train with `python -B train/replay.py run --model "$HOME/acquired-routing-work/model"` after building the data and fetching Qwen. Run `python -B train/replay.py score` separately, then evaluate the new arrays as described in the guide. Use a fresh output directory for each new run. Seeds are 101, 202 and 303. Each stage uses 384 training cases, 96 steps, 16 complaints per step, two prompts and 32 samples per prompt. AdamW uses learning rate 0.06, zero weight decay and gradient clipping at 1. The policy uses temperature 2 and an entropy bonus of 0.02.
3. Inspect the [named](scores/visible.json) and [hidden](scores/hidden.json) summaries for 23 policy variants, including frozen and single-stage references, replay, projections and routing. The [two CPU reruns](train/cpu/summary.json) reuse the NYU features. They check execution on a different backend using the same data. Sampling streams can change, so compare separately from the GPU results.
4. The [loss control](control/README.md) branches from a shared first-stage checkpoint to policy gradient or direct-label cross-entropy. After installing PyTorch, run `python -B -m unittest discover -s train` and `python -B -m unittest discover -s control` for 14 additional tests. Refit commands and differences in supervision are in the control guide.
5. For the [word and character baselines](baselines/lexical.py), run `python -m pip install requests scikit-learn==1.9.0` in the Python 3.14 environment. Run `python -B train/replay.py build` once if the default data folder is empty, then `python -B baselines/lexical.py --verify`. This checks the [archived counts](baselines/lexical.json) against freshly trained logistic regressions. Separate classifiers have product information and full labels. This comparison measures practical alternatives with different supervision.
6. The [LaTeX manuscript](report/main.tex) uses the unmodified [NeurIPS 2026 style](https://neurips.cc/Conferences/2026/CallForPapers) in [preprint mode](https://neurips.cc/Conferences/2026/MainTrackHandbook). This is an NYU course report. [The build script](report/build.py) creates tables from the archived summaries and [vector figures](report/figures.py) from the paired intervals and threshold curves. Install Tectonic 0.17 on your PATH and `python -m pip install reportlab==5.0.1` alongside NumPy. Run `python -B report/build.py --out rebuilt.pdf` from the repository root. The first TeX run may download packages. Use `--work ../paper-build` to keep the editable manuscript, the style file, generated table rows, both figures and the compiler log together. Run `tectonic main.tex` there after editing. Offline numerical verification needs none of these typesetting tools.

## Compute and attribution

NYU Burst jobs requested one generic GPU each. Feature extraction ran on A100 40 GB GPUs using PyTorch 2.6.0+cu124, Transformers 5.3.0, BF16 and SDPA. The broader investigation used about 3.29 allocated GPU-hours across 47 completed jobs and 4.27 including interrupted attempts. This includes exploratory work. The cached-feature CPU reruns used PyTorch 2.12.0 on one thread.

Kevin Yang set the research direction and evaluation requirements and critically reviewed the interpretations. OpenAI Codex and its agents assisted with literature review, experimental design, implementation, execution, verification, analysis and writing. The report identifies the prior methods and links to the data, model and related papers. The public code implements this experiment and includes a finite-action adaptation of improvement-ranked replay. It makes no claim to reproduce the original paper's full training system.
