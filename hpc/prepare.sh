#!/usr/bin/env bash
# Run within the setup container.
set -euo pipefail
python -m cascade.evaluate prepare --skip-model
python -m cascade.data --out data
sha256sum -c hpc/data.sha256
python -m cascade.train --help >/dev/null
echo "Unfiltered training and eval assets ready"
