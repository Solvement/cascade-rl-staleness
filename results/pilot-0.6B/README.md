# Qwen3-0.6B timing and budget decisions

See also the [final A40 repeat and forecast](FINAL-A40.md). The final rate in that replay is the conservative budget rate. The quoted final GPU and disk-inclusive rates were USD 0.59 and 0.623 per hour, respectively.

The first attempt on an A40 stopped at the planned cost screen before evaluation or pair selection. The three A40 timing probes below trained directly from the same Qwen3-0.6B base. The [revised attempt on an RTX A5000](A5000.md) uses separate timing measurements. Neither set of probes measures the effect of the refresh interval on forgetting.

## Replay

With Python 3.11 or newer, run this command in this directory.

```sh
python -B recompute_timing.py --summary timing.json
```

This recalculates the budget decision from public aggregate measurements. It does not require a GPU, network access, model weights, or private data. To independently reconstruct the aggregate from an authorized local copy of the original timing archive, pass the private receipt directory as the only argument. The latter mode checks all archived files and does not deserialize model weights.

## What the device measured

One NVIDIA A40 ran eight optimizer updates per probe with eight prompt groups per update and eight responses per group. Times below include steps that performed generation. GPU memory columns give allocator peaks in GiB.

| Probe | Mean s/update | Median s/update | Mixed groups | Allocated | Reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instruction training | 43.41 | 48.00 | 20/64 | 15.36 | 15.76 |
| Math, k=1 | 73.36 | 72.90 | 35/64 | 15.41 | 15.85 |
| Math, k=4 | 59.60 | 26.97 | 43/64 | 15.39 | 15.87 |

The two math traces cover the same 64 ordered prompt IDs and each contains 512 distinct response exposures. With k=4, one rollout wave supplies four disjoint updates. Generation occurs on steps 1 and 5, so a median misses much of its cost. The eight steps totaled 586.86 s at k=1 and 476.79 s at k=4. Recorded generation took 346.42 and 231.29 s, respectively. These short, single-device timing observations cannot establish a retention effect or a general throughput advantage.

## Why the experiment stopped

The forecast reserves the first hour and at least 2.5 hours for close-out. It prices an A40 at $0.59 per hour plus 240 GB of disk at $0.10 per GB per 28-day month. Each planned pair has two 144-update math runs. The same base and S1 are shared. Each math run has eight intermediate panels and one final panel, with both KL domains at every panel.

| Pairs | Projected hours | Projected USD | Excess over $17 |
| ---: | ---: | ---: | ---: |
| 2 | 36.14 | 22.62 | 5.62 |
| 3 | 50.79 | 31.78 | 14.78 |

For two pairs, full and intermediate evaluations, the reference bank, and dual-domain KL account for 20.17 projected hours (55.8%). Training accounts for 11.88 hours. These estimates extrapolate 16 items per benchmark and 16 responses per domain, with shared loading times handled separately. Larger batches may improve utilization, while changes in response length after training can increase or decrease runtime. The decision applies to this predeclared estimator. Neither full runtime nor full benchmark scores were observed.
