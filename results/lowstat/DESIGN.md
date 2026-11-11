# Low-statistics study: does reconstruction improve learning efficiency? (design, not yet run)

Mentor (tihsu, 2026-11-09): reconstruction may not add information beyond the visible observables, but as in
EveNet-Reasoning it may help in the low-statistics regime, where physics-guided training improves learning
efficiency.

## Question
At a fixed observed dataset (10k events, 30 pseudo-datasets at 437.5/487.5/537.5 GeV), how does the SBI-MLP
mass resolution depend on the amount of labelled simulation used to train the SBI classifier, with and without
reconstructed neutrinos as extra inputs? Prediction if the mentor is right: the reconstruction curve lies below
visible-only at small training sizes and the two meet at 100k (where we already know they are equal, 0.72 GeV).

## Arms (all through the same moment-curve estimator, 400/500/600 templates)
- `visible-raw`: MLP on the 10 raw observables only (no engineered summaries). New arm: the current visible
  features already include 10 physics summaries, which is itself a form of physics guidance.
- `visible`: current visible features (10 raw + 10 rotation-invariant summaries).
- `sft`: visible features + reconstructed-neutrino invariants from the supervised flow.
- `truth_dgpo`: same with the truth-DGPO flow.
- (optional, later) `sbi_dgpo`: expensive and seed-noisy; add only if the fixed reconstructors show an effect.
- Reference: `oracle` (true neutrinos) gives the ceiling at each size.

## Sweep
SBI training events per template: 1k, 3k, 10k, 30k, 100k. Three simulation seeds each -> 15 runs.

## Fairness choices (decided; easy to revisit)
1. The reconstructor is pretrained once on the full 300k truth-labelled sample and frozen, as a foundation model
   would be (EveNet's setting). Its cost is not charged to the downstream budget. A second variant that also
   shrinks the reconstructor's training set answers "is the reconstruction itself data-efficient", a different
   question; run only if the first shows an effect.
2. Classifier training is matched by early stopping on a held-out 20% of the training events, max 200 epochs,
   patience 10, identical for every arm. Fixed epochs would confound data size with optimizer steps (at 1k per
   template, 20 epochs = ~40 steps).
3. Cross-fit grouping by 10k chunk is only needed for per-dataset-adapted sources; with fixed reconstructors and
   fewer than folds x 10k events per template, folds are assigned per event.
4. Metric: σ_corr (slope-corrected sd over pseudo-datasets) and its ratio to `visible`, plus bias per truth, with
   t-intervals over the 3 seeds. Template fit is skipped (it is not a learned estimator).

## Code changes needed (scripts/reco_inference.py)
- `--skip-hist` (do not build histogram templates or fits), `--visible-raw` arm.
- groups = None when n_sbi_template < folds x chunk (assert no adaptive sources then).
- early stopping in `sbi_reasoning/moment_curve._fit_linear` behind an option, default off so existing results
  stay reproducible.

## Cost estimate
Without SBI-DGPO and the template fit, one run is flow + truth-DGPO training plus 4-5 classifier fits:
~15-20 min on a T4. 15 runs ≈ 4-5 GPU-hours, ~$3-4 on Modal, ~30 min wall in parallel.
