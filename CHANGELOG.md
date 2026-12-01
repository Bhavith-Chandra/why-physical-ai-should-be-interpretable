# Changelog

## 1.1.0 (2026-12-01)

- Paired color-patching analysis (`localize.py`). The shortcut is localized to a low-rank subspace of the color-induced latent change that is nearly orthogonal to the color-probe direction. This extends a pilot by collaborators, which was independently reproduced.
- New paper section on diagnosis and repair; scope of the claim (interpretability complements testing, uncertainty estimation and safety filters); a cognitive-science perspective; related work updated with recent world-model interpretability papers.
- Claims C13–C15 added; 24/24 pass.

## 1.0.0 (2026-11-30)

Initial public release accompanying the paper.

- Pendulum world-model experiments: 5 seeds × 2 training conditions
- Probe, intervention, planner and runtime-monitor analyses
- Triangulation suite and executable claim validation (21 claims at release)
- Paper source in two layouts (preprint and NeurIPS)

### Corrections made before release

- Weight initialization is now seeded before model construction. An earlier run seeded only the batch order; it is kept in `code/results_unseeded_init/` as an independent replication.
- The angle-readout error is reported as measured (about 1.7 mrad on ground-truth frames), not as exact.
