# Third paper: decision-policy diagnostics for intrusion detection

Research code for a study of when an intrusion-detection problem needs more than a tuned
threshold, and how much independent attack evidence is needed to show it.

**Status:** work in progress. Results are not released yet and nothing here is peer reviewed.

## Contents

| Path | Purpose |
|---|---|
| `src/headroom/onestep.py`, `sequential.py` | Generated problems whose exact answer is known |
| `src/headroom/verdict.py` | Three-way verdict (adequate, headroom, inconclusive) for independent flows |
| `src/headroom/clustered.py` | The same verdict for flows that arrive in dependent bursts |
| `src/headroom/data.py` | Loaders for corrected CICIDS2017 and CTU-13 |
| `experiments/` | One script per experiment; each writes a CSV file to `results/` |
| `tests/` | Checks against brute-force and known answers |

## Set-up

Python 3.12.

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt
    mkdir -p results
    .venv/bin/python -m pytest

## Data

The datasets are not included. Download them from their authors:

- Corrected CICIDS2017: `CICIDS2017_improved.zip` from
  https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html, saved in `data/cicids2017/`
- CTU-13: the 13 `.binetflow` files (captures 42 to 54) from
  https://www.stratosphereips.org/datasets-ctu13, compressed as `data/ctu13/<capture>.binetflow.gz`
