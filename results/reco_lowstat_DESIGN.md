# Reconstructor low-statistics study (2026-11-14)

Question (mentor item 2, the user's reading): does the reconstructor learn the decay physics from little labeled
simulation, and does SBI-DGPO guidance on unlabeled data help when labeled data is scarce?

- Reconstructor training sizes: 1k, 3k, 10k, 30k, 100k labeled events per template (400/500/600), nested.
- sft: flow matching on true neutrinos, early-stopped on a fixed 20k/template labeled validation set; scalers fit on
  the n events only. Max 12k steps, eval every 100, patience 15.
- sbi_dgpo: the sft above, fine-tuned on one unlabeled 10k-event dataset per truth (437.5/487.5/537.5), config DGPO
  (1000 iterations, K=4). Reward estimators (visible/full moment curves) trained once at 100k/template and frozen.
- Metrics, on that same dataset vs true neutrinos: reco-mass peak bias and width, neutrino RMSE, W1 to the true-nu
  mass distribution, full-estimator bias on the reconstruction.
- Not measured here: downstream SBI precision (the earlier low-stat study found reconstruction adds nothing to SBI).
- Choices made without asking (easy to reverse): fixed labeled validation set at every n; 1 unlabeled dataset per truth
  per seed; 3 seeds; T4, max 3 containers.
- Script: scripts/reco_lowstat.py, Modal wrapper scripts/modal_reco_lowstat.py.
