# Replacement baseline

The original A5000 S1 was retired without evaluation. [criteria.compare](criteria.py) checks five integer pass counts against the earlier baseline. Each absolute difference must be at most max(2, ceil(5n/541)), and the absolute signed sum for all but IFEval may not exceed 22. The code here also contains historical input and deployment guards specific to that attempt. The [standalone comparison](../../results/pilot-0.6B/FINAL-A40.md) validates the public four-cell aggregates without any deployment.
