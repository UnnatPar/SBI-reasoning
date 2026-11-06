"""Build the results deck three ways from one slide spec: Slides-artifact files, a standalone HTML, a PowerPoint.

    python scripts/slides_build.py eqs                      # render equations to outputs/slides/eq/*.png
    python scripts/slides_build.py build [assets.json]      # write results/slides/{source/, deck.html, deck.pptx}

assets.json maps an image name (figure or equation) to its uploaded /_blob/<id> url, for the artifact copy; the HTML
and PowerPoint copies embed the local PNGs. Layout is absolute on a 1920 x 1080 canvas (1 px = 0.5 pt in PowerPoint).
Figures come from scripts/slides_figures.py (outputs/slides/fig_*.png).
"""

from __future__ import annotations

import base64
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "slides"
EQ = FIG / "eq"
OUT = ROOT / "results" / "slides"
W, H = 1920, 1080
INK, SOFT, MUTE, BG, BG2, ACC, DARK, LIGHT, RULE = ("#1a1a19", "#3d3c38", "#6b6a64", "#fbfbf8", "#f1efe8", "#2a78d6",
                                                    "#14213d", "#f2f0ea", "#e3e1d9")
HEAD, BODY = "Space Grotesk", "Inter"
PPT_HEAD, PPT_BODY = "Arial", "Arial"

# ----------------------------------------------------------------------------------------------- equations
EQS = {
    # supervised flow
    "fm_path": r"$x_t=(1-t)\,\nu+t\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),\quad t\sim\mathcal{U}(0,1)$",
    "fm_loss": r"$\mathcal{L}_{\mathrm{FM}}(\theta)=\mathbb{E}_{t,\,\epsilon,\,(o,\nu)}\left\|\,v_\theta(x_t,t\,;o)-(\epsilon-\nu)\,\right\|^2$",
    "fm_sample": r"$x_{t-\Delta t}=x_t-\Delta t\;v_\theta(x_t,t\,;o),\qquad x_1\sim\mathcal{N}(0,I),\quad \Delta t=\dfrac{1}{20},\quad \hat\nu=x_0$",
    "cond": r"$v_\theta(x_t,t\,;o,\tilde m),\qquad \tilde m=\dfrac{m-500\ \mathrm{GeV}}{100\ \mathrm{GeV}},\qquad m=\hat m_{\mathrm{vis}}(D)\ \ \mathrm{at\ inference}$",
    # moment curve
    "mc_u": r"$u(D)=\dfrac{1}{N}\sum_{i\in D}\left(f_1(x_i)-f_0(x_i),\ \ f_2(x_i)-f_1(x_i)\right)$",
    "mc_anchor": r"$\bar u_c=u\left(\mathrm{held\ out\ events\ of\ template\ }c\right),\qquad q_j(m)=\mathrm{quadratic\ through}\ \left(m_c,\ \bar u_{c,j}\right)_{c=0,1,2},\quad j=1,2$",
    "mc_est": r"$\hat m(D)=\underset{m\,\in\,[\,350,\,650\,]\ \mathrm{GeV}}{\mathrm{arg\,min}}\ \left\|\,u(D)-q(m)\,\right\|^2$",
    # SBI-DGPO reward
    "sbi_r": r"$r_k=-\left(\dfrac{\hat m_{\mathrm{full}}(B,\hat\nu^{(k)})-\left[\hat m_{\mathrm{vis}}(D)-\delta\right]}{100\ \mathrm{GeV}}\right)^{2}$",
    "sbi_delta": r"$\delta=\dfrac{1}{3}\sum_{m\in\{400,500,600\}}\left(\mathrm{peak}_m-m\right)$",
    # scoring rule
    "sr_y": r"$y=\dfrac{1}{2}\left[\,M(\ell_1,\hat\nu_1)+M(\ell_2,\hat\nu_2)\,\right],\qquad M(\ell,\nu)=\sqrt{(E_\ell+|\vec p_\nu|)^2-|\vec p_\ell+\vec p_\nu|^2}$",
    "sr_q": r"$q_\phi(m\,|\,y)=\mathcal{N}\!\left(\tilde m\ ;\ \mu_\phi(\tilde y),\ \sigma_\phi(\tilde y)^2\right),\qquad \tilde m=\dfrac{m-500}{100},\quad \tilde y=\dfrac{y-500}{100}$",
    "sr_r": r"$r_k=\log q_\phi\!\left(m_{\mathrm{true}}\,|\,y^{(k)}\right),\qquad k=1,\dots,4\ \ \mathrm{candidates\ per\ event}$",
    "sr_phi": r"$\phi\ \leftarrow\ \phi+\eta\,\nabla_\phi\,\dfrac{1}{KB}\sum_{\mathrm{batch}}\ \log q_\phi(m_{\mathrm{true}}\,|\,y)\qquad (\mathrm{one\ Adam\ step\ per\ iteration})$",
    "sr_mi": r"$\mathbb{E}\left[\log q_\phi(m\,|\,y)\right]\ \leq\ \mathbb{E}\left[\log p(m\,|\,y)\right]\ =\ I(y\,;m)-H(m)$",
    # metrics
    "sigma": r"$\sigma=\dfrac{1}{b}\sqrt{\dfrac{1}{3}\sum_{t}\ \widehat{\mathrm{Var}}_{c}\left[\hat m_{t,c}\right]},\qquad b=\mathrm{OLS\ slope\ of}\ \bar m_t\ \mathrm{vs}\ t,\quad \bar m_t=\dfrac{1}{30}\sum_c \hat m_{t,c}$",
    "ratio": r"$\mathrm{ratio}=\dfrac{\sigma(\mathrm{method})}{\sigma(\mathrm{visible\ only,\ same\ inference})}$",
    "pull": r"$\mathrm{pull}=\dfrac{\hat m-m_{\mathrm{true}}}{\sigma_{\mathrm{scan}}},\qquad \mathrm{coverage}=P\left(|\mathrm{pull}|<1\right)\quad(\mathrm{target}\ 0.68)$",
    # floor
    "fl_def": r"$\sigma_{\mathrm{floor}}=\dfrac{1}{\sqrt{N\,I(m)}},\qquad I(m)=\mathbb{E}_{o\sim p(o|m)}\left[\left(\partial_m\log p(o\,|\,m)\right)^2\right]$",
    "fl_lik": r"$p(o\,|\,m)\ \propto\ \int dp\ \dfrac{\pi(p)}{p^{2}}\ \int dE_1\,dE_2\ \ G(o\,|\,E_1,E_2)\ \dfrac{\mathbf{1}[D>0]}{2\pi\sqrt{D}}$",
    "fl_c": r"$c_1=\dfrac{1}{p}\left(E_P-\dfrac{m^2}{2E_1}\right),\quad c_2=\dfrac{1}{p}\left(\dfrac{m^2}{2E_2}-E_P\right),\quad E_P=\sqrt{p^2+m^2},\quad D=1-g^2-c_1^2-c_2^2+2g\,c_1c_2$",
    "fl_g": r"$G=\prod_{i=1,2}\dfrac{1}{E_i}\,\varphi_{0.02}\!\left(\dfrac{|\vec p_{\ell_i}|}{E_i}-1\right)\times\varphi_{5\,\mathrm{GeV}}\!\left(\vec p_T^{\,\mathrm{miss}}+E_1\hat\ell_{1,T}+E_2\hat\ell_{2,T}\right)$",
    # template likelihood
    "tl_morph": r"$\tilde x_j(m)=(1-w)\,x^{(k)}_{(j)}+w\,x^{(k+1)}_{(j)},\qquad w=\dfrac{m-m_k}{m_{k+1}-m_k}$",
    "tl_pb": r"$p_b(m)\ \propto\ \dfrac{1}{2}+\sum_j\left[\Phi\!\left(\dfrac{e_{b+1}-\tilde x_j(m)}{h}\right)-\Phi\!\left(\dfrac{e_b-\tilde x_j(m)}{h}\right)\right],\qquad h=1.25\ \mathrm{GeV}$",
    "tl_nll": r"$-2\ln L(m)=-2\sum_b n_b\,\ln p_b(m),\qquad \hat m=\mathrm{arg\,min}_m\,[-2\ln L],\qquad \sigma_{\mathrm{scan}}=\dfrac{1}{2}\,\mathrm{width}\left\{m:\Delta(-2\ln L)\leq 1\right\}$",
    # noise model
    "nz": r"$\hat m(D,s)=\mu_t+d(D)+e(D,s)\quad\Rightarrow\quad \mathrm{Var}\left[\dfrac{1}{K}\sum_{s=1}^{K}\hat m(D,s)\right]=V_{\mathrm{data}}+\dfrac{V_{\mathrm{seed}}}{K}$",
}


def render_eqs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"
    EQ.mkdir(parents=True, exist_ok=True)
    for name, tex in EQS.items():
        fig = plt.figure()
        fig.text(0, 0, tex, fontsize=17, color=INK)
        fig.savefig(EQ / f"eq_{name}.png", dpi=288, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
    print(f"rendered {len(EQS)} equations to {EQ}")


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def eq_path(name):
    return EQ / f"eq_{name}.png"


def fig_path(name):
    return FIG / f"{name}.png"


# ----------------------------------------------------------------------------------------------- spec helpers
class Slide:
    def __init__(self, sid, bg=BG, notes=""):
        self.sid, self.bg, self.notes, self.items = sid, bg, notes, []

    def text(self, x, y, w, t, size=28, color=SOFT, bold=False, head=False, lh=1.35, upper=False, spacing=0):
        self.items.append(dict(k="text", x=x, y=y, w=w, t=t, size=size, color=color, bold=bold, head=head, lh=lh,
                               upper=upper, spacing=spacing))
        return y + text_height(t, size, w, lh)

    def img(self, x, y, w, h, path, alt):
        iw, ih = png_size(path)
        s = min(w / iw, h / ih)
        dw, dh = iw * s, ih * s
        self.items.append(dict(k="img", x=x + (w - dw) / 2, y=y, w=dw, h=dh, path=path, alt=alt))
        return y + dh

    def eq(self, x, y, name, scale=1.0):
        iw, ih = png_size(eq_path(name))
        w, h = iw / 2 * scale, ih / 2 * scale
        self.items.append(dict(k="img", x=x, y=y, w=w, h=h, path=eq_path(name), alt=EQS[name]))
        return y + h

    def rect(self, x, y, w, h, fill="#ffffff", stroke=RULE):
        self.items.append(dict(k="rect", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke))

    def table(self, x, y, w, cols, rows, size=26, row_h=None):
        rh = row_h or round(size * 2.0)
        self.items.append(dict(k="table", x=x, y=y, w=w, cols=cols, rows=rows, size=size, rh=rh))
        return y + rh * len(rows)


def plain(t):
    return re.sub(r"\*\*(.+?)\*\*", r"\1", t)


def text_height(t, size, w, lh):
    lines = 0
    for para in plain(t).split("\n"):
        lines += max(1, math.ceil(len(para) * 0.53 * size / w))
    return lines * size * lh


def header(s, n, eyebrow, title, caption=None):
    s.text(128, 64, 1664, eyebrow, size=24, color=ACC, bold=True, head=True, upper=True, spacing=2)
    y = s.text(128, 100, 1664, title, size=50, color=INK, bold=True, head=True, lh=1.12)
    if caption:
        y = s.text(128, y + 14, 1664, caption, size=28, color=SOFT, lh=1.32)
    s.text(128, 1024, 1664, f"SBI-DGPO mass inference  ·  November 2026  ·  {n}", size=24, color=MUTE)
    return y + 24


def card(s, x, y, w, h, title, fill="#ffffff"):
    s.rect(x, y, w, h, fill=fill)
    s.text(x + 32, y + 24, w - 64, title, size=30, color=INK, bold=True, head=True)
    return y + 24 + 30 * 1.35 + 14


# ----------------------------------------------------------------------------------------------- the deck
def deck():
    slides = []

    def new(sid, bg=BG, notes=""):
        s = Slide(sid, bg, notes)
        slides.append(s)
        return s, len(slides)

    # 1 cover
    s, n = new("cover", DARK, "Consolidated results for the mentor. Only what this study introduced is recapped: the supervised "
               "flow and its variants, the moment-curve estimator and offset used in SBI-DGPO, the scoring-rule reward, "
               "the metrics and the information floor.")
    s.text(128, 128, 1664, "SBI-reasoning  ·  status and plan", size=28, color="#8fb8ec", bold=True, head=True, upper=True, spacing=3)
    s.text(128, 330, 1600, "Does neutrino reconstruction add information to the mass measurement?", size=96, color=LIGHT,
           bold=True, head=True, lh=1.05)
    s.text(128, 650, 1500, "Methods, template fits, physics diagnostics and results for SBI-DGPO and its baselines", size=36,
           color="#c9cfdc", lh=1.3)
    s.text(128, 900, 1664, "3 seeds  ·  30 pseudo-datasets of 10,000 events at each of 437.5 / 487.5 / 537.5 GeV  ·  November 2026",
           size=28, color="#aeb6c8")

    # 2 summary
    s, n = new("summary", notes="Rows: how the neutrinos are produced. Panels: how the mass is then inferred. Bar = spread of "
               "the fitted mass over pseudo-datasets, slope-corrected; shorter is better. Visible only (black) is the reference "
               "in each panel. The linear-panel gains are an artefact of the weak linear classifier, see the results table.")
    y = header(s, n, "Where we stand", "No reconstruction beats the best visible-only measurement",
               "σ of the fitted mass: rows = how the neutrinos are produced, panels = how the mass is inferred. Shorter bar = better measurement.")
    y = s.img(128, y, 1664, 1000 - y - 70, fig_path("fig_headline"), "Bar charts of the spread of the fitted mass for eight "
              "reconstructions under three inference methods, with visible-only reference lines and the best-possible band")
    s.text(128, y + 8, 1664, "**Linear panel:** bars shorter than visible only do not mean the reconstruction adds information. "
           "The linear classifier is weak; reconstructed masses hand it nonlinear features it cannot build. With the MLP the gain is zero.",
           size=26, color=INK)

    # 3 methods
    s, n = new("methods", notes="New in this study: the random-neutrino control, the per-dataset supervised fine-tune control, "
               "the moment-curve estimator inside SBI-DGPO and the scoring-rule DGPO. The mass-conditioned flow was introduced as "
               "a control in the SBI-DGPO PR.")
    y = header(s, n, "Methods", "What is compared", "Every DGPO variant starts from the same supervised flow. "
               "Fixed = one model for all datasets; per dataset = re-adapted on each 10k-event dataset, templates included.")
    s.table(128, y + 8, 1664, [24, 52, 12, 12], [
        ["Method", "What produces the neutrinos", "Applied", "New here"],
        ["Visible only", "No neutrinos: inference on the 10 observables", "—", ""],
        ["Random ν", "Noise mapped through the neutrino scaler: must not beat visible", "fixed", "yes"],
        ["True ν", "Simulation truth: the oracle ceiling", "—", ""],
        ["Supervised flow", "Conditional flow p(ν | o), flow matching (next slide)", "fixed", ""],
        ["Truth-reward DGPO", "Supervised flow + DGPO, reward −‖ν̂ − ν‖² on simulation", "fixed", ""],
        ["Mass-conditioned flow", "Flow p(ν | o, m) run at the dataset’s visible estimate", "per dataset", ""],
        ["SBI-DGPO", "Supervised flow + DGPO on each dataset, moment-curve reward", "per dataset", "estimator"],
        ["Supervised fine-tune", "Control for SBI-DGPO’s per-dataset randomness", "per dataset", "yes"],
        ["Scoring-rule DGPO", "Supervised flow + DGPO, reward = log-probability of the true mass", "fixed", "yes"],
    ], size=26)

    # 4 supervised flow
    s, n = new("flow", notes="Rectified-flow convention as in the code: t=1 is noise, t=0 is data. o and nu are standardised. "
               "Supervised flow: 80% of the 3 x 100k templates at 400/500/600 GeV, 100 epochs, learning rate 3×10⁻³, batch 2048, MLP "
               "[128,256,128] with a 16-dim time embedding. The fine-tune runs about 1000 steps (102 epochs over 10k events at "
               "batch 1024), learning rate 10⁻⁴, weight decay 10⁻⁴, matching SBI-DGPO's 1000 steps of batch 1024 at learning rate 10⁻⁴.")
    y = header(s, n, "Recap · supervised flow", "The supervised flow and the two variants built from it")
    y0 = y + 8
    yy = card(s, 128, y0, 1664, 330, "Supervised flow: conditional flow matching on the 400 / 500 / 600 GeV templates")
    yy = s.eq(170, yy + 6, "fm_path")
    yy = s.eq(170, yy + 10, "fm_loss")
    s.eq(170, yy + 10, "fm_sample")
    y1 = y0 + 330 + 24
    yy = card(s, 128, y1, 816, 330, "Mass-conditioned flow", fill=BG2)
    yy = s.eq(160, yy + 6, "cond", scale=0.72)
    s.text(160, yy + 16, 752, "Trained on the templates with their true m; on a dataset D it is run at the visible moment-curve "
           "estimate of D. Told the mass, so its output is narrow by construction.", size=24, color=SOFT)
    yy = card(s, 976, y1, 816, 330, "Per-dataset supervised fine-tune (control)", fill=BG2)
    s.text(1008, yy + 6, 752, "For each dataset D: a fresh copy of the supervised flow, fine-tuned with the same flow-matching loss "
           "on fresh labelled simulation (never on D): ≈ 1000 steps, batch 1024, learning rate 10⁻⁴, seeded like SBI-DGPO.\n"
           "It has SBI-DGPO’s per-dataset randomness, without its reward and without any information about D.",
           size=24, color=SOFT)

    # 5 moment curve
    s, n = new("moment", notes="Logit differences equal log-probability differences. The statistic is averaged over the 5 "
               "cross-fit classifiers. Folds are grouped by 10k chunk so adapted reconstructions never sit in train and "
               "held-out at once. Linear = multinomial logistic regression (100 epochs). MLP = [128,256,128], 20 epochs. "
               "Visible features: the 10 observables plus 10 rotation-invariant summaries. Reconstructed features add "
               "log(1+x) of the two reconstructed parent masses, their min and max, the two neutrino energies and pT.")
    y = header(s, n, "Recap · moment-curve estimator", "Mass from a three-template classifier, without assuming a likelihood shape",
               "Used as the SBI inference throughout, and for both mass estimates inside the SBI-DGPO reward (next slide).")
    y0 = y + 8
    yy = card(s, 128, y0, 1024, 480, "Estimator")
    yy = s.eq(170, yy + 4, "mc_u", scale=0.92)
    yy = s.text(170, yy + 4, 940, "f₀, f₁, f₂: classifier logits for the 400, 500, 600 GeV templates;  N: number of events in D", size=24, color=MUTE)
    yy = s.eq(170, yy + 10, "mc_anchor", scale=0.78)
    s.eq(170, yy + 14, "mc_est", scale=0.92)
    yy = card(s, 1184, y0, 608, 480, "Classifiers and cross-fit", fill=BG2)
    s.text(1216, yy, 544, "**Linear:** multinomial logistic on 20 visible features (+ 9 reconstructed-ν features).\n"
           "**MLP:** [128, 256, 128], 20 epochs, same inputs.\n"
           "**Anchors:** 5-fold cross-fit, folds grouped by 10k chunk; u(D) averaged over the 5 fold models.", size=25)
    s.text(128, y0 + 480 + 24, 1664, "Known issue: with the MLP the curve is mis-calibrated, response slope 1.16 (bias −13 GeV at "
           "437.5). Every σ in this deck is divided by the response slope, so this does not flatter any method.", size=26, color=INK)

    # 6 SBI-DGPO reward + offset
    s, n = new("sbireward", notes="B is the 1024-event batch drawn from D at that iteration; the K=4 candidates are four samples of "
               "the whole batch, so the advantage compares batch samples, not per-event candidates. The target uses the visible "
               "linear moment curve over all of D; the candidate uses the linear moment curve on visible + neutrino features, anchored "
               "on true-neutrino templates, window ±100 GeV. 1000 DGPO iterations per dataset. Offset measured in the "
               "October SBI-DGPO study: unshifted peak bias +18.5 GeV; shifted 2.8 GeV (4 seeds).")
    y = header(s, n, "Recap · SBI-DGPO reward", "The SBI-DGPO reward with moment-curve estimators, and its offset")
    y0 = y + 8
    yy = card(s, 128, y0, 1024, 560, "Reward for candidate k (per dataset D)")
    yy = s.eq(170, yy + 10, "sbi_r", scale=0.95)
    yy = s.text(170, yy + 14, 950, "B: the 1024-event batch drawn from D.  ν̂⁽ᵏ⁾: one flow sample for every event in B (4 samples). "
                "Target: the visible moment-curve estimate on all of D.  Candidate: the moment curve on visible + ν features, "
                "anchored on true-ν templates, evaluated on B.", size=24)
    yy = s.eq(170, yy + 18, "sbi_delta", scale=0.95)
    s.text(170, yy + 12, 950, "peakₘ = Gaussian-fit peak of the reconstructed parent masses after SBI-DGPO adapts to fresh "
           "simulation at template mass m.", size=24)
    yy = card(s, 1184, y0, 608, 560, "The offset", fill=BG2)
    s.text(1216, yy, 544, "The candidate estimate is anchored on 7.5 GeV-wide true-ν mass peaks, while reconstructions are ≈ 72 GeV "
           "wide and skewed. With δ = 0 the reconstructed peak lands +18.5 GeV high.\n\nSubtracting δ from the target brings it to "
           "+2.8 GeV (4 seeds).\n\n"
           "**In this study δ = 0:** the retrained inference absorbs any constant offset.", size=25)

    # 7 scoring rule
    s, n = new("scoring", notes="The mentor-facing name: a probability-based reward. q is refit on the policy's own (y, m) pairs "
               "so it always describes the current y; 300 q-only warm-up steps, then 20,000 policy steps. The bound is the "
               "Barber-Agakov variational bound: maximising E log q maximises a lower bound on the mutual information between y and "
               "m, tight when q equals the true posterior. q is one Gaussian per y, so skewed or two-peaked posteriors are "
               "under-credited.")
    y = header(s, n, "New · probability-based reward", "Reward the probability the reconstruction puts on the true mass",
               "Trained once on simulation with m uniform on 375–625 GeV (1 GeV steps, 4,000 events each), then frozen.")
    y0 = y + 8
    yy = card(s, 128, y0, 1664, 470, "Definition")
    yy = s.eq(170, yy + 4, "sr_y", scale=0.92)
    yy = s.eq(170, yy + 12, "sr_q", scale=0.92)
    yy = s.text(170, yy + 2, 1580, "Mean μ and log-width log σ: a small MLP (1 → 64 → 64 → 2) of the event’s y", size=24, color=MUTE)
    yy = s.eq(170, yy + 8, "sr_r", scale=0.92)
    s.eq(170, yy + 12, "sr_phi", scale=0.92)
    y1 = y0 + 470 + 22
    s.rect(128, y1, 1664, 1000 - y1, fill=BG2)
    s.text(160, y1 + 20, 700, "**Why this form**: a proper scoring rule. A sharp but misplaced y scores worse than a wide, "
           "correct one.", size=25)
    s.eq(900, y1 + 30, "sr_mi", scale=0.92)
    s.text(900, y1 + 92, 860, "Maximising the reward raises a lower bound on the mutual information between y and m.", size=24, color=MUTE)

    # 8 metrics
    s, n = new("metrics", notes="Var is the unbiased variance over the 30 pseudo-datasets at truth t. b is fitted through the three "
               "per-truth means, so an estimator that compresses its output cannot look precise. Template-fit scan widths are "
               "quoted with the scan width floored at 0.125 GeV (half the scan step) in the coverage plot.")
    y = header(s, n, "Definitions · metrics", "Every number is a spread over pseudo-datasets",
               "N = 10,000 events per pseudo-dataset; c = 1 … 30 pseudo-datasets at each truth t ∈ {437.5, 487.5, 537.5} GeV; "
               "everything repeated for 3 seeds (full re-runs).")
    y0 = y + 8
    yy = card(s, 128, y0, 1664, 250, "Measurement uncertainty")
    yy = s.eq(170, yy + 6, "sigma", scale=0.95)
    s.eq(170, yy + 14, "ratio", scale=0.95)
    y1 = y0 + 250 + 24
    yy = card(s, 128, y1, 1664, 200, "Calibration of the template-fit interval")
    s.eq(170, yy + 6, "pull", scale=0.95)

    # 9 floor
    s, n = new("floor", notes="Reduction: lepton directions are exact; for a massless lepton from parent i the lab energy is "
               "E = m² / 2(E_P − P·l), the rest-to-lab solid-angle Jacobian is (2E/m)², and since the parents are "
               "back to back the true MET is −(E₁l₁ + E₂l₂) transverse. Changing variables from the parent axis n to (c1, c2) and then "
               "to (E1, E2) leaves 2/p per lepton. G does not depend on m, so it is importance-sampled once and reused for every "
               "m. I(m) from 20k events per truth with a central difference, delta m = 3 GeV.")
    y = header(s, n, "Definitions · information floor", "The best possible visible-only σ: Cramér–Rao with the exact likelihood",
               "E₁, E₂: true lepton energies.  c₁, c₂: cosines between the parent axis and each lepton.  g: cosine between the leptons.  "
               "π(p): parent-momentum density.  φσ: normal density of width σ.")
    y0 = y + 8
    yy = card(s, 128, y0, 1664, 470, "Definition and exact visible likelihood")
    yy = s.eq(170, yy + 4, "fl_def", scale=0.92)
    yy = s.eq(170, yy + 14, "fl_lik", scale=0.92)
    yy = s.eq(170, yy + 14, "fl_c", scale=0.85)
    s.eq(170, yy + 14, "fl_g", scale=0.85)
    y1 = y0 + 470 + 22
    s.table(128, y1, 1664, [34, 22, 22, 22], [
        ["Truth (GeV)", "437.5", "487.5", "537.5"],
        ["Best possible σ, N = 10,000 (GeV)", "0.310", "0.340", "0.362"],
        ["MLE spread, exact likelihood (GeV)", "0.367 ± 0.042", "0.316 ± 0.036", "0.297 ± 0.034"],
    ], size=25, row_h=52)

    # 10 visible templates
    s, n = new("tvis", notes="mT2 computed for massless invisibles with a nested ternary search (validated against Nelder-Mead to "
               "2×10⁻⁴ GeV). 100k events per template, 5 GeV bins. The endpoint is smeared by the 2% lepton and 5 GeV MET "
               "resolution.")
    y = header(s, n, "Template fit · templates", "What the visible-only templates look like",
               "Each curve is the mT2 distribution of 100k simulated events at one parent mass. A dataset’s mT2 histogram is "
               "compared with these curves; the information sits in where the upper edge falls.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_templates_visible"), "mT2 distributions at nine parent masses from 400 to 600 GeV, "
          "with the 400, 500 and 600 GeV curves highlighted and their endpoints marked")

    # 11 reco templates
    s, n = new("treco", notes="Variable: per-event mean of the two reconstructed lepton-plus-neutrino masses. 100k events per "
               "template, each reconstructed with that method; for per-dataset methods in 10k chunks, as for the test data.")
    y = header(s, n, "Template fit · templates", "What the reconstructed-mass templates look like",
               "Per-event mean reconstructed ℓ+ν mass at 400 / 500 / 600 GeV. For the flows the mass moves the peak, but the "
               "peaks are ≈ 100 GeV wide and overlap.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_templates_reco"), "Mean reconstructed mass templates at 400, 500 and 600 GeV for "
          "six reconstructions")

    # 12 likelihood
    s, n = new("likelihood", notes="Shape-only (multinomial) likelihood: the dataset normalisation is not fitted. the "
               "interpolation mixes the j-th smallest values of the two neighbouring templates (equal-size samples); the e's are the 5 GeV bin edges; "
               "n the dataset counts per bin; Phi the normal CDF. The 1/2 is a pseudo-count. No nuisance parameters yet, so nothing is "
               "profiled.")
    y = header(s, n, "Template fit · likelihood", "How the likelihood is built and the mass extracted",
               "Templates exist every 25 GeV; any mass in between gets an interpolated template, so −2 ln L can be scanned "
               "continuously.")
    y0 = y
    s.img(128, y0, 1000, 420, fig_path("fig_morphing"), "Simulated templates at 425 and 450 GeV with the interpolated 437.5 GeV "
          "template between them")
    s.text(1160, y0 + 10, 632, "**1 · Interpolate** (quantile morphing): the j-th smallest value of each neighbouring template "
           "is mixed linearly, so a moving edge moves instead of fading.", size=25)
    s.text(1160, y0 + 170, 632, "**2 · Smooth** every interpolated value with a 1.25 GeV Gaussian, so −2 ln L is smooth in m.", size=25)
    s.text(1160, y0 + 300, 632, "**3 · Scan** m from 400 to 600 GeV in 0.25 GeV steps.", size=25)
    y1 = y0 + 436
    s.rect(128, y1, 1664, 1000 - y1, fill="#ffffff")
    yy = s.eq(160, y1 + 18, "tl_morph", scale=0.85)
    yy = s.eq(160, yy + 12, "tl_pb", scale=0.85)
    s.eq(160, yy + 12, "tl_nll", scale=0.85)

    # 13 example fits
    s, n = new("fits", notes="Requested: example fits. Quoted ± is the scan width. Compare it with the true spread on the coverage "
               "slide: for SBI-DGPO the scan claims 0.50 while the spread over datasets is 2.2.")
    y = header(s, n, "Template fit · example fits", "Example fits: one 10k-event pseudo-dataset at 487.5 GeV",
               "Points = dataset histogram with √n errors; line = best-fit interpolated template. Every method’s shape is "
               "described well; precision depends on how fast the shape moves with m.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_example_fits"), "Four pseudo-data histograms with best-fit templates")

    # 14 scans
    s, n = new("scans", notes="Requested: likelihood scans. Same four pseudo-datasets per method at truth 487.5 (dotted line).")
    y = header(s, n, "Template fit · likelihood scans", "Likelihood scans: four pseudo-datasets per method at 487.5 GeV",
               "Width of each curve at Δ = 1 (dashed) = the precision the fit claims; scatter of the minima = the precision it "
               "has. They agree only for the visible and fixed-flow fits.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_scans"), "Minus two delta log likelihood versus mass for four pseudo-datasets, six methods")

    # 15 per-event mass
    s, n = new("massdist", notes="True-neutrino distribution shaded and truncated (it peaks near 0.1). The mass-conditioned flow is "
               "narrow because it is given the mass. Random neutrinos are flat.")
    y = header(s, n, "Physics diagnostics · truth comparison", "Per-event reconstructed mass against the true-ν mass",
               "True mass 487.5 GeV. The flows are centred about right but ≈ 100 GeV wide per event; truth-reward DGPO is biased "
               "low (median 471).")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_mass_distributions"), "Per-event mean reconstructed mass for six reconstructions "
          "against the true-neutrino distribution")

    # 16 estimates
    s, n = new("estimates", notes="Seed 0; bars mark medians. Under SBI MLP every method shows three clusters, one per truth, from "
               "the mis-calibrated moment curve; SBI-DGPO smears them with per-dataset adaptation noise.")
    y = header(s, n, "Physics diagnostics · fitted masses", "Where each fitted mass lands: 90 pseudo-datasets per method",
               "SBI MLP: three clusters (one per truth) at −13, −2 and +4 GeV for every method, a calibration problem of the "
               "estimator. Template fit: centred, with different widths.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_estimates"), "Strip plots of fitted mass minus truth for six methods")

    # 17 response
    s, n = new("response", notes="Mean over 3 seeds of the per-truth mean bias; error bars are the sd over seeds.")
    y = header(s, n, "Physics diagnostics · response", "Bias against the true mass",
               "SBI MLP over-responds (slope 1.16); SBI-DGPO flattens it and the mass-conditioned flow steepens it. Template fits "
               "are unbiased to 0.4 GeV.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_response"), "Mean fitted mass minus truth versus truth")

    # 18 coverage
    s, n = new("coverage", notes="Template fit only: SBI gives no per-dataset interval. 270 pseudo-datasets per method (3 seeds x 3 "
               "truths x 30). the scan width floored at 0.125 GeV.")
    y = header(s, n, "Physics diagnostics · coverage", "Does the fit’s claimed uncertainty hold?",
               "Visible and fixed flows are slightly over-confident (pull sd 1.3). Per-dataset methods are badly so: SBI-DGPO "
               "3.4; the mass-conditioned flow claims almost zero.")
    s.img(128, y, 1664, 1000 - y, fig_path("fig_coverage"), "Pull standard deviation and one-sigma coverage per method")

    # 19 results table
    rt = json.loads((FIG / "ratio_table.json").read_text())

    def cell(k):
        v, r = rt[k]
        return f"{v:.2f}" if k.startswith("visible") else f"{v:.2f}  ({r:.2f}×)"
    names = [("visible", "Visible only"), ("noise", "Random ν"), ("sft", "Supervised flow"), ("truth_dgpo", "Truth-reward DGPO"),
             ("cond_sft", "Mass-conditioned flow"), ("sbi_dgpo", "SBI-DGPO"), ("score_dgpo", "Scoring-rule DGPO"),
             ("oracle", "True ν")]
    s, n = new("table", notes="Mean over 3 seeds; seed sd 0.03-0.08 GeV. Linear-classifier gains: reconstructed features are "
               "log(1+x) of reconstructed parent masses etc., close to the mass itself; a linear classifier cannot build such "
               "nonlinear functions from the visible observables, an MLP can, so the gain vanishes. Random neutrinos add the "
               "same number of features and give exactly 1.00x, so the gain needs an event-dependent reconstruction.")
    y = header(s, n, "Results", "σ (GeV), and ratio to visible only with the same inference")
    y = s.table(128, y + 4, 1664, [31, 23, 23, 23], [["Reconstruction", "SBI, linear", "SBI, MLP", "Template fit"]] +
                [[nm, cell(f"{k}/sbi_lin"), cell(f"{k}/sbi_mlp"), cell(f"{k}/hist")] for k, nm in names], size=27, row_h=58)
    s.rect(128, y + 18, 1664, 150, fill=BG2)
    s.text(160, y + 36, 1600, "**Why ratios below 1 appear only for the linear classifier:** the linear classifier is weak, not "
           "the reconstruction informative. A reconstructed parent mass is a nonlinear feature a linear model cannot build from "
           "the visible observables; an MLP builds it itself, and its gain is zero. Best visible measurement: SBI MLP, 0.72 GeV. "
           "Best possible: 0.31–0.36 GeV.", size=25)

    # 20 noise
    s, n = new("noise", notes="3 simulation seeds x 4 fine-tune seeds per dataset; 95% t intervals over simulation seeds. Seed "
               "share of the excess variance 105% [88, 122] (MLP). The supervised fine-tune control has the same per-dataset "
               "randomness and gives 0.996 [0.95, 1.04]: the noise comes with the SBI reward, not with per-dataset "
               "fine-tuning.")
    y = header(s, n, "Results · SBI-DGPO", "SBI-DGPO’s extra spread is fine-tune seed noise",
               "Re-running SBI-DGPO on the same dataset with K different seeds and averaging follows the model below. With the "
               "seed noise removed (K → ∞) SBI-DGPO sits at visible only: 1.07× [0.92, 1.23] for the MLP.")
    yy = s.eq(128, y, "nz", scale=0.9)
    s.img(128, yy + 12, 1664, 1000 - yy - 12, fig_path("fig_noise"), "Sigma ratio versus number of averaged fine-tunes, and bars "
          "for supervised fine-tune, SBI-DGPO single seed and infinite-seed limit")

    # 21 takeaways
    s, n = new("takeaways", DARK, "Point 2 is the main communication risk: the linear-classifier gains are about the classifier, "
               "not the reconstruction.")
    s.text(128, 150, 1664, "What we learned", size=28, color="#8fb8ec", bold=True, head=True, upper=True, spacing=3)
    y = 260
    for t in ["1 · No reconstruction beats the best visible-only measurement (SBI MLP, 0.72 GeV), in any inference method.",
              "2 · The only gains are with the linear classifier, and they come from that classifier being weak, not from new information.",
              "3 · SBI-DGPO’s extra spread is fine-tune seed noise; averaged out it equals visible only (1.07× [0.92, 1.23]).",
              "4 · There is room: the best possible σ is 0.31–0.36 GeV, about half of today’s best."]:
        y = s.text(128, y, 1664, t, size=44, color=LIGHT, head=True, lh=1.2) + 36

    # 22 next
    s, n = new("next", notes="Steps 1 and 2 can run in parallel. Step 4 is the realistic regime: a profile likelihood with a "
               "nuisance parameter.")
    y = header(s, n, "Plan", "Next steps, ordered by how much they decide")
    s.table(128, y + 8, 1664, [5, 47, 36, 12], [
        ["", "What", "Decides", "Cost"],
        ["1", "Why does every neural method stop near 2× the floor? Larger visible SBI, more simulation, physics inputs",
         "Whether a reconstruction has any opening", "≈ $3"],
        ["2", "Make DGPO optimise: higher lr, weaker KL, more steps (scoring-rule reward only moved −0.13 → −0.09)",
         "Whether DGPO can realise its reward", "≈ $1 / try"],
        ["3", "Calibrate the SBI MLP response (slope 1.16) and the scan coverage (pull sd 1.3)", "Trustworthy σ and intervals",
         "small"],
        ["4", "Add a nuisance parameter (lepton energy scale) and profile it", "Whether reconstruction helps once profiling matters",
         "≈ $5"],
        ["5", "Optimise the template-fit variable through ν̂ with the probability-based reward",
         "A reconstruction-based histogram fit near the floor", "≈ $5"],
    ], size=25, row_h=96)
    return slides


# ----------------------------------------------------------------------------------------------- renderers
def runs(t):
    """'**bold** plain' -> [(text, bold)]"""
    out = []
    for i, part in enumerate(re.split(r"\*\*", t)):
        if part:
            out.append((part, i % 2 == 1))
    return out


def html_text(t):
    return "".join((f"<b>{html.escape(p)}</b>" if b else html.escape(p)) for p, b in runs(t)).replace("\n", "<br>")


def render_artifact(slides, src_of):
    files = {}
    for s in slides:
        el = []
        for it in s["items"] if isinstance(s, dict) else s.items:
            x, y = round(it["x"]), round(it["y"])
            if it["k"] == "rect":
                el.append(f'<div style="position:absolute;left:{x}px;top:{y}px;width:{round(it["w"])}px;height:{round(it["h"])}px;'
                          f'background:{it["fill"]};border:1px solid {it["stroke"]};border-radius:16px"></div>')
            elif it["k"] == "img":
                el.append(f'<img src="{src_of(it["path"])}" alt="{html.escape(it["alt"])}" style="position:absolute;left:{x}px;'
                          f'top:{y}px;width:{round(it["w"])}px;height:{round(it["h"])}px;object-fit:contain">')
            elif it["k"] == "text":
                fam = f"'{HEAD}', Arial, sans-serif" if it["head"] else f"{BODY}, Arial, sans-serif"
                extra = (";text-transform:uppercase" if it["upper"] else "") + (f";letter-spacing:{it['spacing']}px" if it["spacing"] else "")
                el.append(f'<p style="position:absolute;left:{x}px;top:{y}px;width:{round(it["w"])}px;font-family:{fam};'
                          f'font-size:{it["size"]}px;line-height:{it["lh"]};color:{it["color"]};font-weight:{600 if it["bold"] else 400}{extra}">'
                          f'{html_text(it["t"])}</p>')
            elif it["k"] == "table":
                rows = []
                for i, r in enumerate(it["rows"]):
                    cells = []
                    for j, c in enumerate(r):
                        tag = "th" if i == 0 else "td"
                        wstyle = f"width:{it['cols'][j]}%;" if i == 0 else ""
                        weight = "font-weight:600;" if (i == 0 or j == 0) else ""
                        cells.append(f'<{tag} style="{wstyle}{weight}text-align:left">{html.escape(c)}</{tag}>')
                    bg = ' style="background:#f6f4ee"' if i % 2 == 0 and i > 0 else ""
                    rows.append(f"<tr{bg}>{''.join(cells)}</tr>")
                el.append(f'<table style="position:absolute;left:{x}px;top:{y}px;width:{round(it["w"])}px;font-family:{BODY}, Arial, '
                          f'sans-serif;font-size:{it["size"]}px;color:{SOFT}">{"".join(rows)}</table>')
        notes = s.notes
        files[s.sid] = (f'<section id="{s.sid}" data-transition="fade" style="background:{s.bg};color:{INK};'
                        f'font-family:{BODY}, Arial, sans-serif;padding:0px">\n' + "\n".join(el) +
                        f"\n<aside>{html.escape(notes)}</aside>\n</section>")
    return files


def write_artifact(slides, assets):
    src = OUT / "source"
    (src / "project" / "slides").mkdir(parents=True, exist_ok=True)
    for old in (src / "project" / "slides").glob("*.html"):
        old.unlink()

    def src_of(path):
        return assets[path.stem]
    files = render_artifact(slides, src_of)
    for sid, body in files.items():
        (src / "project" / "slides" / f"{sid}.html").write_text(body)
    deck_json = {"v": 4, "createdOnFiles": {"v": 1, "at": "2026-11-05T19:30:00Z"}, "lists": "css",
                 "title": "SBI-DGPO: does reconstruction add mass information?", "order": [s.sid for s in slides], "cover": "cover",
                 "sections": {"s1": {"description": "Where we stand", "start": "cover"},
                              "s2": {"description": "Methods, rewards and metrics", "start": "methods"},
                              "s3": {"description": "Template fitting and statistical inference", "start": "tvis"},
                              "s4": {"description": "Physics distributions and diagnostics", "start": "massdist"},
                              "s5": {"description": "Results", "start": "table"},
                              "s6": {"description": "Takeaways and plan", "start": "takeaways"}},
                 "faces": {"space-grotesk": {"family": HEAD, "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&display=swap"},
                           "inter": {"family": BODY, "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"}},
                 "designSystems": []}
    (src / "project" / "deck.json").write_text(json.dumps(deck_json, ensure_ascii=False, indent=1))
    return files


def write_html(slides):
    cache = {}

    def src_of(path):
        if path not in cache:
            cache[path] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        return cache[path]
    files = render_artifact(slides, src_of)
    secs = []
    for sid, body in files.items():
        body = re.sub(r"<aside>(.*?)</aside>", r'<aside style="display:none">\1</aside>', body, flags=re.S)
        secs.append(body.replace("<section ", '<section class="slide" ', 1))
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>SBI-DGPO: does reconstruction add mass information?</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap">
<style>
html,body{{margin:0;height:100%;background:#2b2b29;overflow:hidden}}
#stage{{position:absolute;left:50%;top:50%;width:1920px;height:1080px}}
.slide{{position:absolute;left:0;top:0;width:1920px;height:1080px;display:none;overflow:hidden}} .slide.on{{display:block}}
.slide *{{margin:0;box-sizing:border-box}}
table{{border-collapse:collapse}} td,th{{padding:0 0.6em;height:{2.0}em;border-bottom:1px solid #e3e1d9;vertical-align:middle}}
#n{{position:fixed;right:16px;bottom:10px;color:#bbb;font:14px sans-serif}}
</style></head><body><div id="stage">{''.join(secs)}</div><div id="n"></div>
<script>
const s=[...document.querySelectorAll('.slide')];let i=Math.max(0,(parseInt(location.hash.slice(7))||1)-1);
function fit(){{const k=Math.min(innerWidth/1920,innerHeight/1080);document.getElementById('stage').style.transform=`translate(-50%,-50%) scale(${{k}})`}}
function go(j){{i=Math.max(0,Math.min(s.length-1,j));s.forEach((e,k)=>e.classList.toggle('on',k===i));document.getElementById('n').textContent=(i+1)+' / '+s.length;history.replaceState(null,'','#slide-'+(i+1))}}
addEventListener('keydown',e=>{{if(['ArrowRight','PageDown',' '].includes(e.key))go(i+1);if(['ArrowLeft','PageUp'].includes(e.key))go(i-1)}});
addEventListener('click',e=>go(e.clientX>innerWidth/2?i+1:i-1));addEventListener('resize',fit);fit();go(i);
</script></body></html>"""
    (OUT / "deck.html").write_text(page)


def write_pptx(slides):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Emu, Pt
    px = lambda v: Emu(int(round(v * 6350)))  # noqa: E731  (1920 px = 13.333 in)
    rgb = lambda h: RGBColor.from_string(h.lstrip("#").upper())  # noqa: E731
    prs = Presentation()
    prs.slide_width, prs.slide_height = px(W), px(H)
    for s in slides:
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        sl.background.fill.solid()
        sl.background.fill.fore_color.rgb = rgb(s.bg)
        for it in s.items:
            if it["k"] == "rect":
                sh = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, px(it["x"]), px(it["y"]), px(it["w"]), px(it["h"]))
                sh.adjustments[0] = min(0.5, 16 / min(it["w"], it["h"]))
                sh.fill.solid()
                sh.fill.fore_color.rgb = rgb(it["fill"])
                sh.line.color.rgb = rgb(it["stroke"])
                sh.line.width = Pt(0.75)
                sh.shadow.inherit = False
            elif it["k"] == "img":
                sl.shapes.add_picture(str(it["path"]), px(it["x"]), px(it["y"]), px(it["w"]), px(it["h"]))
            elif it["k"] == "text":
                h = text_height(it["t"], it["size"], it["w"], it["lh"]) + 8
                tb = sl.shapes.add_textbox(px(it["x"]), px(it["y"]), px(it["w"]), px(h))
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                txt = it["t"].upper() if it["upper"] else it["t"]
                for pi, para in enumerate(txt.split("\n")):
                    p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
                    p.line_spacing = it["lh"] * 0.87
                    for t, b in runs(para) or [("", False)]:
                        r = p.add_run()
                        r.text = t
                        r.font.size = Pt(it["size"] * 0.5)
                        r.font.bold = it["bold"] or b
                        r.font.name = PPT_HEAD if it["head"] else PPT_BODY
                        r.font.color.rgb = rgb(it["color"])
            elif it["k"] == "table":
                nr, nc = len(it["rows"]), len(it["cols"])
                gt = sl.shapes.add_table(nr, nc, px(it["x"]), px(it["y"]), px(it["w"]), px(it["rh"] * nr)).table
                for j, wpct in enumerate(it["cols"]):
                    gt.columns[j].width = px(it["w"] * wpct / 100)
                for i, r in enumerate(it["rows"]):
                    gt.rows[i].height = px(it["rh"])
                    for j, c in enumerate(r):
                        cell = gt.cell(i, j)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = rgb("#e9e6dc" if i == 0 else ("#f6f4ee" if i % 2 == 0 else "#ffffff"))
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        cell.margin_left = cell.margin_right = px(14)
                        cell.margin_top = cell.margin_bottom = px(4)
                        tf = cell.text_frame
                        tf.word_wrap = True
                        p = tf.paragraphs[0]
                        run = p.add_run()
                        run.text = c
                        run.font.size = Pt(it["size"] * 0.5)
                        run.font.bold = i == 0 or j == 0
                        run.font.name = PPT_BODY
                        run.font.color.rgb = rgb(INK if (i == 0 or j == 0) else SOFT)
        if s.notes:
            sl.notes_slide.notes_text_frame.text = s.notes
    prs.save(OUT / "deck.pptx")


def main():
    if sys.argv[1] == "eqs":
        render_eqs()
        return
    slides = deck()
    OUT.mkdir(parents=True, exist_ok=True)
    needed = sorted({it["path"].stem for s in slides for it in s.items if it["k"] == "img"})
    (OUT / "needed_assets.json").write_text(json.dumps({n: str((EQ if n.startswith("eq_") else FIG) / f"{n}.png")
                                                        for n in needed}, indent=1))
    if len(sys.argv) > 2:
        assets = json.loads(Path(sys.argv[2]).read_text())
        missing = [n for n in needed if n not in assets]
        assert not missing, f"not uploaded: {missing}"
        write_artifact(slides, assets)
    write_html(slides)
    write_pptx(slides)
    print(f"{len(slides)} slides; {len(needed)} images; wrote {OUT}")


if __name__ == "__main__":
    main()
