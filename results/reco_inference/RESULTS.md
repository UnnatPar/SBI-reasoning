# Does neutrino reconstruction add information about the parent mass?

`scripts/reco_inference.py` (3 seeds on a T4, ~75 min each) and `scripts/reco_inference_figures.py`.

**Setup.**
- **Pseudo-datasets:** 10k events each, 30 per truth mass at 437.5, 487.5 and 537.5 GeV. These masses are off both the
  template grid and the histogram grid.
- **Mass measurement:** the mass is measured from the visible particles alone, and from the visible particles plus
  each method's reconstructed neutrinos.
- **SBI (moment curve):** trained on 400/500/600 templates, with a linear classifier or an MLP. For reconstructions,
  the classifier is retrained on reconstructed template events.
- **Template fit:** a binned profile likelihood over templates every 25 GeV. Between grid points it uses quantile
  morphing with a 1.25 GeV kernel. The variable is MT2 (visible only) or the per-event mean ℓ+ν mass
  (reconstructions).
- **No information shared across datasets:** the dataset-adaptive methods (mass-conditioned flow, SBI-DGPO) adapt on
  each 10k-event chunk's own visible events, for templates and test sets alike. Cross-fit folds are grouped by chunk.

**Metric:** σ_corr. This is the sd of m̂ over pseudo-datasets, pooled over truth masses, divided by the fitted
response slope. A compressed estimator cannot look precise.

| reconstruction | SBI, linear | SBI, MLP | template fit | template-fit scan σ |
|---|---|---|---|---|
| visible only (fit: MT2) | 1.72 | **0.72** | 0.95 | 0.75 |
| random ν (control) | 1.73 (1.00×) | 0.73 (1.00×) | 22.7 | 5.5 |
| supervised flow | 1.57 (0.91×) | 0.72 (1.00×) | 1.97 (2.1×) | 1.68 |
| truth-reward DGPO | 1.46 (0.85×) | 0.74 (1.01×) | 1.60 (1.7×) | 1.43 |
| mass-conditioned flow | 1.62 (0.94×) | 1.62 (2.2×) | 1.59 (1.7×) | **0.08** |
| SBI-DGPO | 2.61 (1.5×) | 1.28 (1.8×) | 2.19 (2.3×) | 0.69 |
| true ν | 0.05 | 0.06 | ≈0.01 | ≈0 |

Values are GeV; × is the ratio to visible-only for the same method, and the seed-to-seed sd is in summary.csv.
Biases are under 0.5 GeV for the linear SBI and the template fit. The MLP moment curve is miscalibrated (slope 1.17,
up to −14 GeV at 437.5), because the quadratic through three anchors does not fit its response.

**Reading.**
1. **No reconstruction beats the best visible-only measurement.** With an MLP, the supervised flow and truth-reward
   DGPO match the visible σ exactly. This is the data-processing inequality: a reconstruction computed from the visible
   data cannot carry more information than that data.
2. **Reconstruction helps a weak visible estimator.** With the linear SBI it helps by up to 15%, because the
   reconstructed neutrinos act as nonlinear features. A flexible classifier gets the same gain from the visible data
   directly.
3. **SBI-DGPO is the worst reconstruction for every inference method (1.5–2.3×).** Each dataset gets its own DGPO
   fine-tune, and the stochastic adaptation adds scatter to the final estimate.
4. **The mass-conditioned flow's narrow resonance is misleading, as expected.** Its template-fit likelihood claims
   σ = 0.08 GeV, but the actual spread is 1.59 GeV. The width reflects the conditioning, not information.
5. **The information is in the true neutrinos (15–30× smaller σ), but it is not recoverable from the visible data.**

**Limitations.**
- SBI on the per-dataset adapted reconstructions sees only 10 adapted chunks per template mass. The classifier must
  learn the chunk-level signal from those, which likely explains the mass-conditioned flow's 2.2× with the MLP.
- One toy configuration, with no nuisance parameters. The template fit profiles nothing.

**Flaws fixed before these numbers** (the first run is in outputs/reco_inference_v1):
- Histogrammed morphed templates gave a jagged −2 ln L (scan σ 0.33 vs spread 1.3).
- The 50k-event histogram templates were too noisy.
- Event-level cross-fit folds leaked a chunk's adaptation between training and held-out events.

## Reproduce

```bash
for seed in 0 1 2; do uv run python scripts/reco_inference.py --seed $seed; done
uv run python scripts/reco_inference_figures.py outputs/reco_inference results/reco_inference
```
