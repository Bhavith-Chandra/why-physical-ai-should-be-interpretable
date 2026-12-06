# Changelog

## 1.3.0 (2026-12-06)

- Authors: Chaewon Yoon, Jithendra Puppala, Yugandhar Gogireddy (USC) and Cherishma Kumar Subhasa added. Elemental Research Group is now a shared affiliation line, and the correspondence email is a first-page footnote.
- Narrative restructured around the title: four numbered reasons (Section 3), each demonstrated in Section 5, with the abstract and conclusion stated as the answer.
- New Section 5.7, *Repair*: both models respond to gravity with the wrong sign, and shortcut suppression does not restore the physics.
- Section 5.3: the gravity-representation claim is narrowed to single-window readouts; a conditional readout over state-matched pairs recovers gravity differences.
- Section 5.4: held-out subspace search with norm matching and bootstrap intervals.
- New Appendix D (contributed analyses). These numbers are reported from archived results and are not yet covered by `validate.py`; their scripts will be added.

## 1.2.0 (2026-12-01)

- Cognitive-science perspective with two new original figures: diagnostic block-tower stimuli, with stability computed exactly from static equilibrium (Battaglia et al., 2013; Ludwin-Peery et al., 2021), and Marr's levels of analysis mapped onto the ladder of evidence (Marr, 1982).
- New full-page figure of model inputs and predictions: training frames across gravity, and an illustrative deployment rollout (truth vs. causal vs. shortcut model).
- Redesigned Figure 1; experiments section restructured to mirror the argument; at most one figure per page.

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
