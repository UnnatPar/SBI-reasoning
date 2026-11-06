import json, html
from pathlib import Path
ROOT = Path("/private/tmp/claude-501/-Users-Unnat-UW/3013f5c3-097c-41cf-b667-eacd29682af7/scratchpad/deck")
S = ROOT / "project/slides"
IMG = {"headline": "c64feef1fc5170aa3db799d7047c1261", "tvis": "4d78b13f5c6a37489030e0d334105e62",
       "treco": "deec46ad5c501099685541ca934e6d46", "morph": "9ab850c58809a8689a50f89c000b3d48",
       "fits": "ddef9d9e83fe2fed017507dc7514e735", "scans": "8e7ba7f23524782c3e36733f2b1c201d",
       "est": "b9cb4a80660c257f50b77f9bdfa1991b", "resp": "6d5d85c1a50e5ce2d923217be7981a5c",
       "cov": "24fd625ea55943ef29196b0da3e1a02a", "mass": "7a0cc516d38465450332316f45b0d542",
       "floor": "426fda9f084ab3c0156d4d5b6e6085c4", "noise": "f6cb42d55ef7aa24159eb8201d8bdb19",
       "score": "a7aa4f413d17e08b0193ed859d280e09"}
INK, SOFT, MUTE, BG, BG2, ACC, DARK, LIGHT = "#1a1a19", "#3d3c38", "#6b6a64", "#fbfbf8", "#f1efe8", "#2a78d6", "#14213d", "#f2f0ea"
H = "font-family:'Space Grotesk', Arial, sans-serif"
B = "font-family:Inter, Arial, sans-serif"
M = "font-family:'JetBrains Mono', 'Courier New', monospace"
order, files = [], {}

def add(sid, body):
    order.append(sid)
    files[sid] = body

def page(n):
    return f'<p style="position:absolute;left:128px;bottom:44px;width:1664px;font-size:24px;color:{MUTE}">SBI-DGPO mass inference · Nov 2026<span style="color:{MUTE}"> · {n}</span></p>'

def eyebrow(t):
    return f'<p style="{H};font-size:26px;font-weight:600;color:{ACC};letter-spacing:2px;text-transform:uppercase">{t}</p>'

def fig_slide(sid, eb, title, take, img, alt, notes, bg=BG, h=660):
    n = len(order) + 1
    add(sid, f'''<section id="{sid}" data-transition="fade" style="background:{bg};color:{INK};{B};padding:88px 128px 120px;display:flex;flex-direction:column;gap:16px">
<div style="display:flex;flex-direction:column;gap:6px">{eyebrow(eb)}
<h2 style="{H};font-size:56px;font-weight:600;line-height:1.1;color:{INK}">{title}</h2></div>
<p style="font-size:30px;line-height:1.3;color:{SOFT}">{take}</p>
<img src="/_blob/{IMG[img]}" alt="{html.escape(alt)}" style="width:1664px;height:{h}px;object-fit:contain">
{page(n)}
<aside>{html.escape(notes)}</aside>
</section>''')

def eq(lines, size=28):
    return "".join(f'<p style="{M};font-size:{size}px;line-height:1.45;color:{INK}">{l}</p>' for l in lines)

def card(title, inner, flex=1, bg="#ffffff"):
    return f'<div style="flex:{flex};display:flex;flex-direction:column;gap:12px;background:{bg};padding:32px 36px;border:1px solid #e3e1d9;border-radius:16px"><h3 style="{H};font-size:32px;font-weight:600;color:{INK}">{title}</h3>{inner}</div>'

def txt(t, size=26, color=SOFT):
    return f'<p style="font-size:{size}px;line-height:1.4;color:{color}">{t}</p>'

def text_slide(sid, eb, title, inner, notes, bg=BG):
    n = len(order) + 1
    add(sid, f'''<section id="{sid}" data-transition="fade" style="background:{bg};color:{INK};{B};padding:88px 128px 120px;display:flex;flex-direction:column;gap:28px">
<div style="display:flex;flex-direction:column;gap:6px">{eyebrow(eb)}
<h2 style="{H};font-size:56px;font-weight:600;line-height:1.1;color:{INK}">{title}</h2></div>
{inner}
{page(n)}
<aside>{html.escape(notes)}</aside>
</section>''')

def table(head, rows, widths, size=26, first_bold=True):
    th = "".join(f'<th style="width:{w}%;text-align:left;color:{INK}">{h}</th>' for h, w in zip(head, widths))
    trs = []
    for i, r in enumerate(rows):
        bg = ' style="background:#f6f4ee"' if i % 2 else ""
        tds = "".join(f'<td>{"<b>"+c+"</b>" if (j == 0 and first_bold) else c}</td>' for j, c in enumerate(r))
        trs.append(f"<tr{bg}>{tds}</tr>")
    return f'<table style="width:1664px;font-size:{size}px;color:{SOFT};{B}"><tr>{th}</tr>{"".join(trs)}</table>'

# ---------- cover
add("cover", f'''<section id="cover" data-transition="fade" style="background:{DARK};color:{LIGHT};{B};padding:128px;display:flex;flex-direction:column;justify-content:space-between">
<p style="{H};font-size:28px;font-weight:600;letter-spacing:3px;text-transform:uppercase;color:#8fb8ec">SBI-reasoning · status and plan</p>
<div style="display:flex;flex-direction:column;gap:32px">
<h1 style="{H};font-size:104px;font-weight:600;line-height:1.05;color:{LIGHT}">Does neutrino reconstruction add information to the mass measurement?</h1>
<p style="font-size:36px;line-height:1.35;color:#c9cfdc">Methods, template fits, physics diagnostics and the information floor, for SBI-DGPO and its baselines</p></div>
<p style="font-size:28px;color:#aeb6c8">Toy pair-production study · 3 seeds · November 2026</p>
<aside>Consolidated deck for the mentor: exact definitions first, then the template-fit internals, then physics diagnostics, then results and next steps.</aside>
</section>''')

# ---------- summary
fig_slide("summary", "Where we stand", "No reconstruction beats the best visible-only measurement",
          "σ of the fitted mass per method and inference. The shaded band is the best possible visible-only σ (matrix-element floor, slide 20).",
          "headline", "Dot chart of slope-corrected sigma for seven reconstruction sources under three inference methods, log scale, with the matrix-element floor band",
          "Read across a row: same reconstruction, three inference methods. Visible-only SBI MLP 0.72 GeV is the best measurement; nothing with reconstructed neutrinos goes below it. Random neutrinos (control) equal visible for SBI, so retraining on reconstructions creates no fake information. The floor at 0.31-0.36 GeV shows half the information is still unused by every method.", h=640)

# ---------- setup
text_slide("setup", "Methods · setup", "The toy, the datasets and what is measured",
  table(["Item", "Definition"], [
    ["Process", "Back-to-back parents X → ℓν, |p| ~ two-sided exponential (centre 1000, scale 150 GeV), isotropic decays, massless ℓ and ν"],
    ["Detector", "Lepton momentum × N(1, 0.02), direction exact · MET = Σ ν_T + N(0, 5 GeV) per component"],
    ["Observables o", "Two lepton four-vectors + MET: 10 numbers per event"],
    ["SBI templates", "m = 400 / 500 / 600 GeV, 100k events each (stream 7)"],
    ["Histogram templates", "m = 400 … 600 every 25 GeV, 100k events each (stream 8)"],
    ["Test data", "Truths 437.5 / 487.5 / 537.5 GeV (off every grid) · 30 pseudo-datasets × 10k events each (stream 9)"],
    ["Repeats", "3 seeds = full re-runs: simulation, flows, DGPO, classifiers, fits"],
  ], [22, 78], size=27),
  "Every reconstruction is applied to template and test events by the same procedure at the same dataset size N=10k, so the retrained inference sees the reconstruction's own bias and resolution.")

# ---------- methods
text_slide("methods", "Methods · reconstructions", "Nine ways to produce the neutrinos (or a summary)",
  table(["Method", "What produces ν̂", "Trained on", "Applied"], [
    ["Random ν", "N(0,1) noise mapped through the ν scaler: control", "—", "fixed"],
    ["True ν", "Simulation truth: oracle ceiling", "—", "—"],
    ["Supervised flow", "Conditional flow p(ν | o), flow matching", "400/500/600 templates", "fixed"],
    ["Truth-reward DGPO", "Supervised flow + DGPO, reward −‖ν̂ − ν‖²", "simulation", "fixed"],
    ["Mass-conditioned flow", "Flow p(ν | o, m) run at the dataset’s visible SBI estimate", "templates", "per dataset"],
    ["SBI-DGPO", "Supervised flow + DGPO on each unlabeled 10k dataset", "the dataset itself", "per dataset"],
    ["Supervised fine-tune", "Flow matching fine-tune matched to SBI-DGPO’s steps and seeds", "fresh labeled sim", "per dataset"],
    ["Scoring-rule DGPO", "Supervised flow + DGPO, reward log q(m_true | y)", "sim, m ∈ [375, 625]", "fixed"],
    ["Learned 1D summary", "No ν: y = MLP(o) trained on log q(m_true | y)", "sim, m ∈ [375, 625]", "fixed"],
  ], [21, 44, 20, 15], size=25),
  "Fixed = one model for all datasets. Per dataset = re-adapted for every 10k-event dataset, templates included. The supervised fine-tune is the control for SBI-DGPO's per-dataset randomness. The learned summary is an upper-bound check for the scoring-rule reward without DGPO.")

# ---------- losses
text_slide("losses", "Methods · losses", "One flow, one DGPO update, three rewards",
  f'''<div style="display:flex;gap:28px">
{card("Flow matching (supervised flow)", eq(["x_t = (1−t)·ν + t·ε,  ε ~ N(0,I)", "L_FM = E ‖v_θ(x_t, t | o) − (ε − ν)‖²"]) + txt("100 epochs, lr 3e-3, batch 2048; sampling: 6-dim ODE from t=1 → 0"))}
{card("DGPO update (all DGPO variants)", eq(["K = 4 candidates ν̂_k ~ p_θ(· | o)", "A_k = clip((r_k − r̄) / sd(r), ±3)", "ℓ_k = flow-matching loss on ν̂_k (θ and ref)", "L = −log σ(−β · mean_k A_k (ℓ_k^θ − ℓ_k^ref))", "    + λ ‖v_θ − v_ref‖²"]) + txt("β = 10, λ = 0.01, lr 1e-4, batch 1024, t ≥ 0.3, shared noise per event"), flex=1.25)}
</div>
{table(["Reward r_k", "Formula", "Granularity", "Steps"], [
  ["Truth", "−‖ν̂_k − ν_true‖² (standardised)", "per event", "1000"],
  ["SBI", "−((m̂_full(o, ν̂_k) − m̂_vis(D)) / 100 GeV)²", "per batch: one reward per whole-batch sample", "1000 / dataset"],
  ["Scoring rule", "log q(m_true | y_k),  y_k = ½(m(ℓ₁+ν̂₁) + m(ℓ₂+ν̂₂))", "per event", "20 000"],
], [16, 46, 26, 12], size=25)}''',
  "Key detail: in SBI-DGPO the 4 candidates are 4 samples of the whole 1024-event batch, each scored by one dataset-level estimate, so the advantage compares batch samples, not per-event candidates. Truth and scoring-rule rewards are per event.")

# ---------- scoring rule
text_slide("scoring", "Methods · the new probability-based reward", "Reward the probability the reconstruction puts on the true mass",
  f'''<div style="display:flex;gap:28px">
{card("Definition", eq(["y = mean reconstructed ℓ+ν mass of the event", "q(m | y) = N(m; μ_φ(y), s_φ(y))   (MLP 1→64→64→2)", "r_k = log q(m_true | y_k)", "φ refit every step: max E log q(m | y) on the", "policy’s current (y, m) pairs"]) + txt("Simulation only, m uniform on 375–625 GeV in 1 GeV steps, 4k events per mass; the trained flow is frozen and applied to unlabeled data."), flex=1.3)}
{card("Why this form", txt("Proper scoring rule: a sharp but misplaced y scores worse than a wide correct one. The mass-conditioned flow’s scan claimed 0.08 GeV with a true spread of 1.59: this reward penalises that.", 26) + eq(["max E log q(m|y)  ⇔  max I(y; m)", "I(y; m) ≈ H(m) − ½ E log(2πe / I_y(m))"], 26) + txt("So it targets the Fisher information of y, which sets the template-fit σ.", 26))}
</div>
<div style="display:flex;gap:28px">
{card("Scale of the numbers", eq(["prior only (y useless):        −0.17", "supervised flow start:         −0.13", "scoring-rule DGPO, 20k steps:   −0.08 to −0.09", "y = MLP(o) trained directly:   +0.10"], 26), bg=BG2)}
</div>''',
  "The user's 'mIoU' idea: overlap of predicted mass distribution with the true mass. The true mass is a point, so the overlap becomes the predicted density at the truth, which is the log score. q is a Gaussian per y; skewed or two-peaked mass distributions given y are under-credited.")

# ---------- metrics
text_slide("metrics", "Methods · metrics and the floor", "Every number in this deck is a spread over pseudo-datasets",
  f'''<div style="display:flex;gap:28px">
{card("Measurement uncertainty", eq(["m̂_{t,c}: estimate on pseudo-dataset c at truth t", "b = slope of mean_c m̂_{t,c} vs t (3 truths)", "σ = √( mean_t Var_c m̂_{t,c} ) / b", "ratio = σ / σ(visible, same inference)"], 27) + txt("30 pseudo-datasets × 3 truths × 3 seeds. Dividing by b stops a compressed estimator from looking precise."))}
{card("Calibration", eq(["pull = (m̂ − m_true) / σ_scan", "coverage = P(|pull| < 1), target 0.68", "bias = mean m̂ − m_true"], 27) + txt("σ_scan: half-width of the Δ(−2 ln L) ≤ 1 interval of the template fit."))}
</div>
{card("Floor: the best possible visible-only σ (Cramér–Rao, exact likelihood)", eq(["σ_floor = 1 / √(N · I(m)),   I(m) = E[(∂_m log p(o | m))²]", "p(o | m) ∝ ∫dp π(p)/p² ∫dE₁dE₂ G(E₁,E₂ | o) · 1/(2π√D(c₁,c₂)),   E_i = m² / (2(E_P ∓ p·c_i))"], 26) + txt("Lepton directions are exact, so the integral reduces to 3D; G (measurement density) is m-independent and importance-sampled. Validated by both Bartlett identities and an MLE closure test.", 25), bg=BG2)}''',
  "c_i = cosine between the parent axis and lepton i; D = 1 + 2g c1 c2 − g² − c1² − c2², g = cos(angle between leptons). Jacobians cancel to 2/p per lepton.")

# ---------- templates
fig_slide("tvis", "Template fit · templates", "Visible-only templates: mT2 at nine masses",
          "The endpoint of mT2 tracks the parent mass; that edge carries most of the visible template fit’s information.",
          "tvis", "mT2 distributions at 9 template masses from 400 to 600 GeV, sequential blue by mass",
          "mT2 computed massless with a nested ternary search, validated against Nelder-Mead to 2e-4 GeV. 5 GeV bins.", h=640)
fig_slide("treco", "Template fit · templates", "Reconstructed-mass templates: the mass separation is in the peak position",
          "Per-event mean ℓ+ν mass at 400 / 500 / 600 GeV. Flows give wide, overlapping peaks; the mass-conditioned flow is narrow because it is told the mass.",
          "treco", "Small multiples of mean reconstructed lepton-plus-neutrino mass templates at 400, 500 and 600 GeV for six reconstructions",
          "True neutrinos give spikes at the true mass. SBI-DGPO separates peaks most because each template chunk is pulled toward its own visible estimate. Truth-reward DGPO's 600 template is flattened.", h=650)

# ---------- likelihood
add("likelihood", f'''<section id="likelihood" data-transition="fade" style="background:{BG};color:{INK};{B};padding:88px 128px 120px;display:flex;flex-direction:column;gap:20px">
<div style="display:flex;flex-direction:column;gap:6px">{eyebrow("Template fit · likelihood")}
<h2 style="{H};font-size:56px;font-weight:600;line-height:1.1">Binned Poisson likelihood with morphed, smoothed templates</h2></div>
<div style="display:flex;gap:32px;align-items:center">
<img src="/_blob/{IMG['morph']}" alt="Templates at 425 and 450 GeV with the morphed 437.5 GeV template between them" style="width:980px;height:430px;object-fit:contain">
<div style="flex:1;display:flex;flex-direction:column;gap:14px">
{eq(["x̃_j(m) = (1−w)·x_j⁽ᵏ⁾ + w·x_j⁽ᵏ⁺¹⁾", "p_b(m) = (1/n) Σ_j ∫_bin φ((x − x̃_j)/1.25)", "−2 ln L(m) = −2 Σ_b n_b ln p_b(m)"], 26)}
{txt("Horizontal (quantile) morphing between 25-GeV templates, so a moving peak moves instead of fading. Each morphed sample is spread by a 1.25 GeV Gaussian, so −2 ln L is smooth in m.", 25)}
</div></div>
{table(["Step", "Setting"], [
  ["Scan", "m from 400 to 600 GeV in 0.25 GeV steps; m̂ = argmin −2 ln L"],
  ["Uncertainty", "σ_scan = half-width of {m : Δ(−2 ln L) ≤ 1}; no nuisance parameters yet, so nothing is profiled"],
  ["Bins", "5 GeV; +0.5 pseudo-count per bin; visible variable mT2, reconstructed variable mean ℓ+ν mass"],
], [18, 82], size=25)}
{page(len(order) + 1)}
<aside>Without the kernel the scan was jagged (v1): scan sigma 0.33 vs true spread 1.3. With the kernel the visible scan width 0.75 matches its spread 0.95 to about 25 percent.</aside>
</section>''')

fig_slide("fits", "Template fit · example fits", "Example fits: one 10k-event pseudo-dataset at 487.5 GeV",
          "Data points with √n errors and the best-fit morphed template. All shapes are described well; the difference is how fast the shape changes with m.",
          "fits", "Four panels of pseudo-data histograms with best-fit templates for visible, supervised flow, SBI-DGPO and scoring-rule DGPO",
          "Quoted ± is the scan half-width. SBI-DGPO's 0.50 is much narrower than its true spread of 2.2: see coverage.", h=660)
fig_slide("scans", "Template fit · likelihood scans", "Likelihood scans: four pseudo-datasets per method at 487.5 GeV",
          "Width of each parabola = claimed precision; scatter of the minima = actual precision. They agree only for the visible and fixed flows.",
          "scans", "Small multiples of minus two delta log likelihood versus mass for four pseudo-datasets, six methods",
          "Mass-conditioned flow: very narrow parabolas whose minima scatter by several GeV, i.e. badly over-confident. SBI-DGPO: narrow parabolas, scattered minima from per-dataset adaptation.", h=660)

# ---------- SBI
text_slide("sbi", "Inference · SBI", "SBI: a three-template classifier projected onto its moment curve",
  f'''<div style="display:flex;gap:28px">
{card("Estimator", eq(["classifier on 400 / 500 / 600 templates (100k each)", "u(D) = ( ⟨log p₁ − log p₀⟩, ⟨log p₂ − log p₁⟩ )", "anchors: u at each template, held-out folds", "q(m): quadratic through the 3 anchors", "m̂ = argmin_m ‖u(D) − q(m)‖²,  ±50 GeV window"], 26), flex=1.4)}
{card("Classifiers", txt("<b>Linear</b>: logistic regression on 20 visible features (+ 9 reconstructed: log of both parent masses, min, max, ν energies and pT).", 25) + txt("<b>MLP</b>: [128, 256, 128], 20 epochs, same inputs.", 25) + txt("5-fold cross-fit, grouped by 10k chunk, so adapted reconstructions never leak between folds.", 25))}
</div>
{card("Known issue", txt("The MLP moment curve is mis-calibrated: response slope 1.16, bias −13 GeV at 437.5 and +3 GeV at 537.5 (slide 16). σ is slope-corrected, but the estimator needs calibration before use.", 26), bg=BG2)}''',
  "For a reconstruction, the classifier is retrained on reconstructed template events, which absorbs the reconstruction's bias and resolution, as the mentor suggested.")

# ---------- diagnostics
fig_slide("massdist", "Physics diagnostics · per event", "Per-event reconstructed mass versus the truth (true mass 487.5 GeV)",
          "The flows reconstruct the right centre but with ~100 GeV per-event spread. Truth-reward DGPO is biased low (median 471).",
          "mass", "Six panels of per-event mean reconstructed mass distributions for each reconstruction against the true-neutrino distribution",
          "The true-neutrino distribution is a spike at 487.5 (shaded, truncated). The mass-conditioned flow is narrow (IQR 27) because the mass is given to it; random neutrinos are flat.", h=650)
fig_slide("estimates", "Physics diagnostics · estimates", "Distribution of fitted masses: 90 pseudo-datasets per method",
          "SBI MLP: three clusters, one per truth, at −13, −2 and +4 GeV, i.e. a calibration problem shared by all methods. Template fit: centred, widths differ.",
          "est", "Strip plots of fitted mass minus truth for six methods, SBI MLP and template fit",
          "Seed 0. Bars mark medians. SBI-DGPO under SBI MLP smears the clusters together: per-dataset adaptation noise.", h=640)
fig_slide("response", "Physics diagnostics · response", "Response: bias versus true mass",
          "SBI MLP over-responds (slope 1.16); SBI-DGPO flattens it, the mass-conditioned flow steepens it. Template fits are unbiased within 0.4 GeV.",
          "resp", "Mean fitted mass minus truth versus truth for four methods, SBI MLP and template fit, mean and sd over 3 seeds",
          "Error bars: sd over 3 seeds of the per-truth mean bias.", h=640)
fig_slide("coverage", "Physics diagnostics · coverage", "Does the scan width tell the truth? Pulls and coverage",
          "Fixed flows and visible: slightly over-confident (pull sd 1.3). Per-dataset methods badly: SBI-DGPO 3.4, mass-conditioned flow claims ≈ 0.",
          "cov", "Bar charts of pull standard deviation and one-sigma coverage of the template-fit scan width per method",
          "Pulls use the template-fit scan half-width, pooled over 3 seeds and 3 truths (270 per method). Target sd 1 and coverage 0.68.", h=640)

# ---------- results
rt = json.loads(Path("/Users/Unnat/UW/SBI-reasoning/outputs/slides/ratio_table.json").read_text())
def cell(k):
    s, r = rt[k]
    return f"{s:.2f} ({r:.2f}×)" if not k.startswith("visible") else f"{s:.2f}"
names = [("visible", "Visible only"), ("noise", "Random ν"), ("sft", "Supervised flow"), ("truth_dgpo", "Truth-reward DGPO"),
         ("cond_sft", "Mass-conditioned flow"), ("sbi_dgpo", "SBI-DGPO"), ("score_dgpo", "Scoring-rule DGPO"), ("oracle", "True ν")]
text_slide("table", "Results", "σ in GeV, and ratio to visible-only with the same inference",
  table(["Reconstruction", "SBI, linear", "SBI, MLP", "Template fit"],
        [[n, cell(f"{k}/sbi_lin"), cell(f"{k}/sbi_mlp"), cell(f"{k}/hist")] for k, n in names],
        [31, 23, 23, 23], size=28)
  + txt("Best possible (matrix-element floor): 0.31 / 0.34 / 0.36 GeV at the three truths. Mean over 3 seeds; seed sd ≈ 0.03–0.08 GeV.", 26, MUTE),
  "Reconstruction helps only the linear classifier, by handing it nonlinear features it cannot build (log reconstructed parent masses). The MLP builds them itself, so the gain is zero. The template fit loses because mean l+nu mass is a worse 1D variable than mT2.")

fig_slide("noise", "Results · SBI-DGPO", "SBI-DGPO’s extra spread is fine-tune seed noise",
          "Averaging K fine-tunes per dataset follows √(V_data + V_seed/K). With the noise removed (K → ∞) SBI-DGPO sits at visible-only: 1.07× [0.92, 1.23] for the MLP.",
          "noise", "Sigma ratio versus number of averaged fine-tunes with model curves, and bars comparing supervised fine-tune, SBI-DGPO single seed and infinite-seed limit",
          "Seed share of the excess variance: 105% [88, 122] (MLP). The supervised fine-tune control has the same per-dataset randomness and gives 0.996 [0.95, 1.04], so the noise is specific to the SBI reward, not to per-dataset fine-tuning. 3 simulation seeds x 4 fine-tune seeds; t intervals over seeds.", h=640)
fig_slide("floor", "Results · information floor", "The room exists: the exact likelihood reaches 0.31–0.36 GeV",
          "Left: Cramér–Rao floor vs the measured spread of a maximum-likelihood fit with the exact likelihood, and visible SBI MLP. Right: MLE closure at N = 500.",
          "floor", "Floor versus truth mass with closure points and SBI MLP line, and histograms of MLE minus truth with the floor prediction",
          "Fisher information from 20k events per truth (score-squared and curvature agree to 1-3 percent; mean score consistent with zero). Converged in grid and samples. Closure: 40 datasets x 500 events per truth, scaled to 10k. Every neural method on the raw observables stalls at about 2x the floor.", h=640)
fig_slide("score", "Results · scoring-rule reward", "The reward works; the DGPO optimiser did not realise it",
          "Left: scoring-rule DGPO barely moves the reward in 20k steps. Right: the same reward optimised directly gives a 1D variable 30% better than mT2.",
          "score", "Training curves of expected log q for three seeds with reference lines, and template-fit sigma bars for four variables",
          "Learned 1D summary: 0.66/0.67/0.68 GeV vs mT2 0.96/0.87/1.01 on identical data. It matches visible SBI MLP (0.72) but not the floor. Its scan width (0.40) under-covers its spread (0.66).", h=640)

# ---------- takeaways
add("takeaways", f'''<section id="takeaways" data-transition="fade" style="background:{DARK};color:{LIGHT};{B};padding:128px;display:flex;flex-direction:column;justify-content:center;gap:56px">
<p style="{H};font-size:28px;font-weight:600;letter-spacing:3px;text-transform:uppercase;color:#8fb8ec">What we learned</p>
<div style="display:flex;flex-direction:column;gap:40px">
<p style="{H};font-size:48px;font-weight:500;line-height:1.2;color:{LIGHT}">1 · No reconstruction beats the best visible-only analysis: SBI MLP, 0.72 GeV.</p>
<p style="{H};font-size:48px;font-weight:500;line-height:1.2;color:{LIGHT}">2 · Reconstruction helps restricted analyses: linear SBI −17%, and a learned 1D variable beats mT2 by 30%.</p>
<p style="{H};font-size:48px;font-weight:500;line-height:1.2;color:{LIGHT}">3 · The room is real: best possible 0.34 GeV, and every neural method stalls near 2× that.</p>
</div>
<aside>Point 2's mT2 comparison is the learned summary, not a reconstruction; scoring-rule DGPO itself has not yet reached it.</aside>
</section>''')

# ---------- next
text_slide("next", "Plan", "Next steps, ordered by how much they decide",
  table(["Step", "What", "Decides", "Cost"], [
    ["1", "Why do neural methods stall at 2× the floor? Larger visible SBI, more simulation, physics-motivated inputs", "Whether a physics-structured reconstruction has an opening at all", "~$3"],
    ["2", "Make DGPO optimise: higher lr, weaker KL, more steps, per-event SBI reward", "Whether DGPO can reach the learned-summary level (0.67)", "~$1 / try"],
    ["3", "Calibrate: SBI MLP response (slope 1.16) and scan coverage (pull sd 1.3)", "Trustworthy σ and intervals", "small"],
    ["4", "Add a nuisance parameter (lepton energy scale) and profile it", "Whether reconstruction helps once profiling matters", "~$5"],
    ["5", "Optimise the template-fit variable through ν̂ with the scoring rule", "A reconstruction-based histogram analysis near the floor", "~$5"],
  ], [6, 46, 36, 12], size=25),
  "Steps 1 and 2 can run in parallel. Step 4 is the realistic regime the mentor raised: profile likelihood with nuisances.")

# ---------- write
for sid, body in files.items():
    (S / f"{sid}.html").write_text(body)
deck = {"v": 4, "createdOnFiles": {"v": 1, "at": "2026-11-05T19:30:00Z"}, "lists": "css",
        "title": "SBI-DGPO: does reconstruction add mass information?", "order": order, "cover": "cover",
        "sections": {"s1": {"description": "Where we stand", "start": "cover"},
                     "s2": {"description": "Methods, rewards and metrics", "start": "setup"},
                     "s3": {"description": "Template fitting and SBI inference", "start": "tvis"},
                     "s4": {"description": "Physics distributions and diagnostics", "start": "massdist"},
                     "s5": {"description": "Results", "start": "table"},
                     "s6": {"description": "Takeaways and plan", "start": "takeaways"}},
        "faces": {"space-grotesk": {"family": "Space Grotesk", "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&display=swap"},
                  "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"},
                  "jetbrains-mono": {"family": "JetBrains Mono", "href": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&display=swap"}},
        "designSystems": []}
(ROOT / "project/deck.json").write_text(json.dumps(deck, ensure_ascii=False, indent=1))
print(len(order), order)
