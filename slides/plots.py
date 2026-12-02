"""Plots for slides.tex. Numbers from results/evenet_check/*.json (calibrated rel. bias, %)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13})
noise = (-7.1, 3.1)  # spread of 3 nominal re-predictions vs reference (step0b.json)

# 1. bias vs shift
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.axhspan(*noise, color="0.85", label="nominal re-prediction spread")
ax.axhline(0, color="k", lw=0.8)
ax.plot([-5, 0, 2.5, 5], [0.8, 0, -9.9, -2.6], "o-", color="tab:blue", label="JES")
ax.plot([-25, -10, 0, 10, 25], [-27.8, 4.2, 0, -7.6, 0.6], "s-", color="tab:red", label="MET scale")
ax.set_xlabel("shift [%]"); ax.set_ylabel(r"bias in $\Delta$ [%]")
ax.legend(frameon=False, fontsize=11); fig.tight_layout(); fig.savefig("bias_vs_shift.png", dpi=200)

# 2. stage 2, MET -25%
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.axhspan(*noise, color="0.85"); ax.axhline(0, color="k", lw=0.8)
arms = [("pretrained", [-27.8, -27.7, -18.1], "tab:blue"),
        ("+ SBI-DGPO", [34.8, 43.4, 33.2], "tab:red"),
        ("+ mass DGPO", [-22.5], "tab:green")]
for i, (n, v, c) in enumerate(arms):
    ax.plot([i] * len(v), v, "o", color=c, ms=8)
    ax.plot([i - 0.2, i + 0.2], [sum(v) / len(v)] * 2, color=c, lw=2)
ax.set_xticks(range(3), [a[0] for a in arms]); ax.set_xlim(-0.6, 2.6)
ax.set_ylabel(r"bias in $\Delta$ [%]"); ax.set_title("MET $-25\\%$ target", fontsize=12)
fig.tight_layout(); fig.savefig("stage2.png", dpi=200)
