"""Bias in Delta on the MET x0.75 test set: pretrained vs SBI-DGPO (results/evenet_check/stage2_metm25.json)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.axhspan(-7.1, 3.1, color="0.88", label="spread of repeated unshifted predictions")
ax.axhline(0, color="k", lw=0.8)
for i, (n, v, c) in enumerate([("pretrained\n(3 prediction runs)", [-27.8, -27.7, -18.1], "tab:blue"),
                               ("+ SBI-DGPO\n(3 seeds)", [34.8, 43.4, 33.2], "tab:orange")]):
    ax.plot([i] * 3, v, "o", color=c, ms=8)
    ax.plot([i - 0.18, i + 0.18], [sum(v) / 3] * 2, color=c, lw=2)
ax.set_xticks([0, 1], ["pretrained\n(3 prediction runs)", "+ SBI-DGPO\n(3 seeds)"]); ax.set_xlim(-0.5, 1.5)
ax.set_ylabel(r"bias in $\Delta$ [%]"); ax.legend(frameon=False, fontsize=10, loc="upper left")
fig.tight_layout(); fig.savefig("sbi_result.png", dpi=200)
