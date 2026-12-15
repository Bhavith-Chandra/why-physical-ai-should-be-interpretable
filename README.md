# Why Physical AI Must Be Interpretable

[![reproducibility](https://github.com/Bhavith-Chandra/why-physical-ai-should-be-interpretable/actions/workflows/smoke.yml/badge.svg)](https://github.com/Bhavith-Chandra/why-physical-ai-should-be-interpretable/actions/workflows/smoke.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Code, results and LaTeX source for the paper **"Why Physical AI Must Be Interpretable"**
(Bhavith Chandra Challagundla, Chaewon Yoon, Jithendra Puppala, Yugandhar Gogireddy, Cherishma Kumar Subhasa; New York University, University of Wisconsin, Madison, University of Southern California and Carnegie Mellon University; with the support of Elemental Research Group).

The paper argues that an agent which acts by consulting a learned world model cannot be certified by measuring its behavior. Two properties of such agents are responsible. Accuracy on the training distribution does not identify the mechanism the model has learned, and a planner that minimizes a model-computed cost actively seeks out the model's errors. The paper formalizes both properties and demonstrates them on pixel-based world models of a damped pendulum.

## Main results

All values are means over 5 seeds. Every value below is generated from `code/results/` and checked automatically.

| Finding | Result |
|---|---|
| Validation error, causal-data vs. confounded-data model | 0.127 vs. 0.024 rad: the shortcut model is **5.3× more accurate**, and validation selects it in 5/5 seeds |
| Shortcut model once color is decorrelated from gravity | error grows **7.1×**, to 0.169 rad |
| Intervention on color, physics held fixed | moves the shortcut model's predictions **19×** more |
| Gravity probe vs. color probe in the shortcut model | cosine **1.00**: its gravity variable is a color variable |
| Planner choosing among 64 candidates | realized cost is **12×** the predicted cost |
| Gravity-response fidelity (both models) | response to a gravity change has the **wrong sign** (slope −0.20; ideal +1, physics baseline +0.90); suppressing the shortcut does not fix it |
| Paired color patching (shortcut models) | the color-probe direction transfers **2–7%** of the color effect; the top 4 principal directions of the color-induced latent change transfer **93–101%** (random 4-dim: 13–20%) |

## Repository structure

```
.
├── main.tex                  Paper (single-column preprint)
├── main_neurips.tex          Same content in NeurIPS layout
├── neurips_replica.sty       Layout replica; replace with the official NeurIPS style file for submission
├── refs.bib                  Bibliography
├── numbers.tex               Every number in the paper (generated, do not edit)
├── fig_*.pdf                 Data figures (generated)
├── VALIDATION.md             Latest claim-validation report (generated)
├── Makefile                  Pipeline entry points
├── requirements.txt          Pinned dependencies
└── code/
    ├── wm.py                 Simulator, renderer, world model, training loop
    ├── run.py                Train and evaluate one (condition, seed)
    ├── posthoc.py            Probe geometry and latent steering
    ├── triangulate.py        Independent re-derivation of each headline claim
    ├── planner.py            Planner experiment and Monte Carlo check
    ├── localize.py           Paired color patching: which latent subspace carries the shortcut
    ├── kinematic_monitor.py  Probe-based runtime monitor
    ├── aggregate.py          results/*.json -> numbers.tex
    ├── figures.py            results/*.json -> fig_*.pdf
    ├── validate.py           Executable claims -> VALIDATION.md
    ├── results/              Per-seed metrics (JSON), checkpoints (.pt), training logs
    ├── rerun/                Independent retraining used by the determinism check
    └── results_unseeded_init/  Earlier full run with unseeded initialization (replication)
```

## Installation

Python 3.10 or later. No GPU is required.

```bash
git clone https://github.com/Bhavith-Chandra/why-physical-ai-should-be-interpretable.git
cd why-physical-ai-should-be-interpretable
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Building the PDFs also requires a TeX distribution with `pdflatex`, `bibtex`, TikZ and pgfplots (for example TeX Live).

## Reproducing the paper

### Option 1: verify the committed results (about 3 minutes)

```bash
make validate
```

This regenerates `numbers.tex` and every figure from the stored results, then evaluates each empirical claim in the paper against every seed. It writes `VALIDATION.md` and exits with a non-zero status if any claim fails.

### Option 2: reproduce from scratch (about 60 minutes on 2 CPU cores)

```bash
make all
```

| Step | Command | Output | Time |
|---|---|---|---|
| Train 5 seeds × 2 conditions, plus a determinism rerun | `make train` | `code/results/*.json`, `*.pt`, `*.log` | ~50 min |
| Probe geometry and latent steering | `make posthoc` | `code/results/posthoc.json` | ~2 min |
| Triangulation | `make triangulate` | `code/results/triangulation.json` | ~10 min |
| Planner experiment | `make planner` | `code/results/planner.json` | ~3 min |
| Paired color patching | `make localize` | `code/results/localize.json` | ~5 min |
| Numbers and figures | `make aggregate` | `numbers.tex`, `fig_*.pdf` | <1 min |
| Claim validation | `make validate` | `VALIDATION.md` | ~3 min |
| Paper | `make paper` | `main.pdf`, `main_neurips.pdf` | <1 min |

To train a single run:

```bash
cd code
python run.py --mode confounded --seed 0 --episodes 1000 --epochs 15
```

Here `--mode` is `clean` (color independent of physics) or `confounded` (color tracks gravity).

### Quick pipeline test (about 1 minute)

```bash
make smoke
```

This runs the full training and evaluation pipeline on a tiny budget. The numbers it produces are meaningless; it only checks that the pipeline runs end to end. Continuous integration runs this together with `make validate`.

## Reproducibility guarantees

**Determinism.** All randomness is seeded:

- Data generation uses `numpy.random.default_rng` with disjoint streams per run (`base = 1000·seed`, offset by 500 for the confounded condition).
- `torch.manual_seed` is set before model construction.
- Training runs on CPU with a fixed thread count.

A from-scratch retraining of `confounded`, seed 0, reproduces every stored metric exactly (check D1). Bit-identical results require the pinned library versions; on other hardware, expect small numerical differences. Because every claim is stated as an inequality that must hold in each seed, it remains valid under such differences.

**Single source of truth.** No number in the paper is entered by hand. `aggregate.py` writes each value as a LaTeX macro in `numbers.tex`, and check P1 fails if that file no longer matches what the stored results produce.

**Executable claims.** Each empirical statement in the paper corresponds to a check in `code/validate.py` that must hold in every seed, not only on average. This includes the negative results: latent steering does not reproduce the shortcut, and pre-action monitors stay near chance. See `VALIDATION.md` for the current report.

**Triangulation.** Each headline claim is re-derived with an independent method:

| Claim | Independent check |
|---|---|
| Error ordering between models | Argmax-pixel angle readout instead of the centroid readout |
| Causal model does not encode gravity | Nonlinear (MLP, kNN) probes; matches a simulator oracle that uses mean gravity |
| Shortcut model reads gravity from color | Matches a simulator oracle with g = 6 + 8·redness; monotone dose-response to graded color shifts |
| Gaps are not noise | Episode-level bootstrap 95% confidence intervals, per seed |
| Why gravity is hard to infer | Exact simulator angles identify gravity (R² > 0.99); pixel readouts do not |

**Replication.** `code/results_unseeded_init/` holds an earlier complete run with unseeded weight initialization. It reproduces every headline ratio, giving 10 independent training runs per condition in total.

## Hardware and runtime

All results were produced on 2 CPU cores. One model trains in about 4 minutes, and the full pipeline takes about an hour.

## Citation

```bibtex
@article{challagundla2026physicalai,
  title  = {Why Physical AI Must Be Interpretable},
  author = {Challagundla, Bhavith Chandra and Yoon, Chaewon and Puppala, Jithendra and Gogireddy, Yugandhar and Subhasa, Cherishma Kumar},
  year   = {2026},
  url    = {https://github.com/Bhavith-Chandra/why-physical-ai-should-be-interpretable}
}
```

Related tooling: [World Model Lens](https://github.com/Bhavith-Chandra/WorldModelLens), an interpretability toolkit for world models.

## License

Apache License 2.0. See [LICENSE](LICENSE).
