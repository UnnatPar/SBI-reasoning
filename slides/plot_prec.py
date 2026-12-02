"""Precision on Delta (closure, EveNet format) pretrained vs mass-reward DGPO, unshifted and +-5% (prec_shift.json, metproj_chain.json)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.size": 13})
lab = ["unshifted", "jets ×0.95", "jets ×1.05", "MET ×0.95", "MET ×1.05"]
pre = [3.77, 4.117, 3.682, 3.99, 3.819]; dg = [3.493, 3.784, 3.356, 3.568, 3.448]
x = np.arange(5); w = 0.38
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.bar(x - w / 2, pre, w, color="tab:blue", label="pretrained EveNet")
ax.bar(x + w / 2, dg, w, color="tab:green", label="+ mass-reward DGPO")
ax.errorbar([-w / 2], [3.77], yerr=[[0.08], [0.13]], fmt="none", color="k", capsize=4)
ax.errorbar([w / 2], [3.493], yerr=[[0.023], [0.027]], fmt="none", color="k", capsize=4)
ax.axhline(1.96, color="0.4", ls="--", lw=1); ax.text(4.45, 2.02, "true-ν ceiling 1.96%", ha="right", fontsize=10, color="0.3")
ax.set_xticks(x, lab); ax.set_ylabel("precision on Δ [%] (lower is better)"); ax.set_ylim(0, 5.2)
ax.legend(frameon=False, fontsize=11, loc="upper center", ncol=2); fig.tight_layout(); fig.savefig("prec_compare.png", dpi=200)
