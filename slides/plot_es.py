"""alpha_B (50-it moving average) vs DGPO iteration for the 3 seeds, with the stopping target (stage3_es.log)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13})
it = list(range(50, 601, 50))
S = {0: [-0.2, -0.309, -0.363, -0.394, -0.425, -0.438, -0.455, -0.472, -0.483, -0.489, -0.491, -0.505],
     1: [-0.196, -0.31, -0.364, -0.393, -0.423, -0.44, -0.453, -0.47, -0.485, -0.496, -0.502, -0.512],
     2: [-0.198, -0.306, -0.365, -0.399, -0.422, -0.445, -0.457, -0.468, -0.48, -0.489, -0.495, -0.513]}
fig, ax = plt.subplots(figsize=(7, 4.4))
for k, c in zip(S, ["tab:blue", "tab:orange", "tab:green"]):
    ax.plot(it, S[k], "o-", color=c, ms=4, label=f"seed {k}")
ax.axhline(-0.446, color="k", ls="--", lw=1, label="stopping target (−0.446)")
ax.axvline(350, color="0.5", lw=1)
ax.text(355, -0.08, "stop (all seeds)", color="0.3", fontsize=11)
ax.set_xlabel("DGPO iteration"); ax.set_ylabel("classifier score on generated ν")
ax.legend(frameon=False, fontsize=10, loc="upper right"); fig.tight_layout(); fig.savefig("es_alpha.png", dpi=200)
