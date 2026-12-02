"""Bias in Delta vs shift for pretrained ft1p5_full: step0*.json + scan_curve.json (calibrated, vs nominal c1).
MET x0.75 = mean of 3 prediction runs (error bar = their spread); other points 1 run. Gray = nominal re-prediction spread."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13})
met = {-50: -34.51, -37.5: -31.84, -25: -24.5, -12.5: -10.69, -10: 4.2, 0: 0, 10: -7.6, 25: 0.6, 50: 21.31}
jes_m = {-20: -27.39, -10: -24.15, -5: 0.8, 0: 0, 2.5: -9.9, 5: -2.6, 10: 1.74, 20: 14.45}
jes_t = {-20: -44.36, -10: -13.61, -5: -0.5, 0: 0, 2.5: 3.6, 5: 2.1, 10: 11.29, 20: 28.74}
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax in (a, b):
    ax.axhspan(-7.1, 3.1, color="0.88"); ax.axhline(0, color="k", lw=0.8)
a.plot(list(met), list(met.values()), "o-", color="tab:blue", label="pretrained EveNet")
a.errorbar([-25], [-24.5], yerr=[[3.3], [6.4]], fmt="none", color="tab:blue", capsize=4)
a.plot(list(met), [0] * len(met), "--", color="0.4", label="true neutrinos")
a.set_title("MET scale"); a.set_xlabel("shift [%]"); a.set_ylabel(r"bias in $\Delta$ [%]"); a.legend(frameon=False, fontsize=11)
b.plot(list(jes_m), list(jes_m.values()), "o-", color="tab:orange", label="pretrained EveNet")
b.plot(list(jes_t), list(jes_t.values()), "s--", color="0.4", label="true neutrinos + pairing")
b.set_title("Jet energy scale"); b.set_xlabel("shift [%]"); b.legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig("bias_curve.png", dpi=200)
