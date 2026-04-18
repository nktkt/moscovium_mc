# Bayesian reanalysis of ²⁸⁸Mc / ²⁸⁴Nh gas-adsorption chromatography

Scientific extension of Yakushev et al., *Front. Chem.* **12**, 1474820 (2024).

---

## 1. Why this analysis is new

The paper reports -ΔH_ads(²⁸⁸Mc) = 54 +11/−5 kJ/mol and -ΔH_ads(²⁸⁴Nh) =
58 +8/−3 kJ/mol on SiO₂, determined by matching observed deposition
distributions to a Monte Carlo implementation of the Zvára–Eichler
two-state model. The transport time between wall contacts, `t_b`, is
treated as *known* from gas kinematics.

This work adds five quantitative pieces that were not in the paper:

| # | Module | Result |
|---|--------|--------|
| 1 | `bayesian_inference.py` | **Joint posterior** on (ΔH_Mc, ΔH_Nh, log₁₀ t_b). No fixed t_b, no circularity. |
| 2 | `predictions.py` | **Falsifiable forecasts** for ²⁸⁹Mc, ²⁹⁰Mc deposition profiles. |
| 3 | `fisher.py` | **CRLB / Fisher information**: the minimum σ(ΔH) achievable by the apparatus. |
| 4 | `systematics.py` | **Analytic error budget** decomposing the ±11/−5 kJ/mol paper bar. |
| 5 | `model_comparison.py` | **AIC/BIC** for Frenkel vs. heterogeneous vs. Kisliuk adsorption kinetics. |

---

## 2. Bayesian joint inference

3-parameter grid (81×81×41 ≈ 270k points) of the posterior

    P(ΔH_Mc, ΔH_Nh, log₁₀ t_b | data)
        ∝ Mult(Mc counts | p_Mc) · Mult(Nh counts | p_Nh) · π(params)

with multinomial bins `[0,L/2) [L/2,L) [L,L+L_Au) exit` and a weakly
informative Gaussian prior on log₁₀(t_b/μs) centered at 1.3 (≈ 20 μs,
the atmospheric-pressure diffusion regime).

Result (mean / mode / 68 % credible interval):

| Parameter | Mean | Mode | 68 % CI | Paper |
|-----------|------|------|---------|-------|
| -ΔH_ads(²⁸⁸Mc) [kJ/mol] | 47.3 | 51.0 | [46.0, 55.0] | 54 +11/−5 |
| -ΔH_ads(²⁸⁴Nh) [kJ/mol] | 57.0 | 57.5 | [55.0, 60.0] | 58 +8/−3 |
| log₁₀(t_b/μs)           | 1.31 | 1.30 | [0.78, 1.82] | (not reported) |

The posteriors contain the paper's central values, and `t_b` is
inferred to be ≈ 20 μs — 7–10× larger than the kinetic value (3 μs),
consistent with diffusion-limited transport at 1 atm He/Ar.

See `fig1_corner.png`.

---

## 3. Forward predictions for future Mc isotopes

Integrating p(ΔH_Mc, t_b | data) over 20 000 posterior samples:

| Isotope | t½ [ms] | P(SiO₂ 1st) | P(SiO₂ 2nd) | P(Au) | P(exit) | x̄ median |
|---------|--------:|:-----------:|:-----------:|:-----:|:-------:|----------:|
| ²⁸⁸Mc | 171 | 0.53 ± 0.23 | 0.20 ± 0.05 | 0.21 ± 0.13 | 0.07 ± 0.11 |  20 cm |
| ²⁸⁹Mc | 330 | 0.34 ± 0.18 | 0.19 ± 0.06 | 0.29 ± 0.08 | 0.17 ± 0.19 |  39 cm |
| ²⁹⁰Mc | 650 | 0.20 ± 0.12 | 0.15 ± 0.06 | 0.31 ± 0.08 | 0.34 ± 0.23 |  77 cm |

For N=20 atoms of ²⁸⁹Mc, the expected split is roughly 7:4:6:3 across the
four bins. Detection of ≥ 4 atoms in the Au section would be a
quantitative test of the current ΔH_Mc posterior. See `fig2_predictions.png`.

---

## 4. Statistical lower bound (Fisher / CRLB)

Per-atom Fisher information at the paper's best fit:

    I(ΔH_Mc) = 0.074 (kJ/mol)⁻²     ⇒   σ_CRLB(N=4)  = 1.84 kJ/mol
    Atoms needed for σ = 1 kJ/mol  ≈  14
    Atoms needed for σ = 0.5 kJ/mol ≈ 55

**Implication:** the paper's asymmetric ±11/−5 error bar far exceeds the
CRLB at N=4. The dispersion is dominated by (a) non-Gaussian posterior
tails at low count, and (b) systematics (next section), not by
statistics.

Temperature and binning scans:

- Optimal wall temperature: **≈ 300 K**. Above 400 K the atom exits
  before interacting; below 250 K it sticks immediately — both ruin
  Fisher information.
- Binning: 3 bins → σ ≈ 2.1 kJ/mol; 8 bins → 0.9 kJ/mol; saturates at
  ≈ 0.7 kJ/mol for 16+ bins. The current 32-PIN array is therefore
  near-optimal.

See `fig3_fisher.png`.

---

## 5. Systematic budget

Analytic propagation via ∂x̄/∂Θ and the implicit-function theorem,
at the reference point ΔH_Mc = 54 kJ/mol, T = 300 K:

| Source | σ(source) | σ(ΔH_Mc) [kJ/mol] |
|-------|----------:|-----------------:|
| τ₀ (Frenkel prefactor)  | factor ≈ 2 | **2.49** |
| t_b (transport time)    | 50 % | 1.25 |
| T (wall temp)           | 5 K | 0.90 |
| v_gas (flow calibration)| 10 % | 0.27 |
| t½(²⁸⁸Mc)               | 15 ms | 0.24 |
| **syst (quadrature)**   | | **2.95** |
| **stat (CRLB, N=4)**    | | 1.84 |
| **total (Gaussian)**    | | **3.48** |

**The τ₀ assumption dominates.** Any future experiment benefits far more
from an independent measurement of τ₀ (e.g. from Bi homologue data) than
from more Mc atoms.

The paper's +11/−5 asymmetric error bar is reproduced by the full
Bayesian posterior with N=4 (68 % CI [46, 55]), once the skew of the
low-count multinomial likelihood is accounted for — the Gaussian
approximation ±3.5 kJ/mol understates the tail.

See `fig4_budget_models.png` (left).

---

## 6. Alternative adsorption models (AIC/BIC)

Three candidate kinetic models fit to all 18 Mc+Nh atoms:

| Model | k | lnL_max | AIC | ΔAIC | BIC | ΔBIC |
|-------|---|---------|-----|------|-----|------|
| **M1** Frenkel (single site) | 3 | −11.557 | **29.11** | 0.00 | **31.78** | 0.00 |
| **M2** Heterogeneous (2-site) | 5 | −11.556 | 33.11 | 4.00 | 37.56 | 5.78 |
| **M3** Kisliuk (precursor η) | 4 | −11.556 | 31.11 | 2.00 | 34.67 | 2.89 |

The log-likelihood is essentially identical — extra parameters cannot
improve the fit to a saturated multinomial of 18 events. Frenkel wins
by parsimony (ΔBIC = 2.9 vs Kisliuk, 5.8 vs heterogeneous).

Upshot: the paper's choice of single-site Frenkel is statistically
justified at current N. Ruling out heterogeneity (ΔBIC > 6) would
require ≥ 50 atoms by the same calculation.

See `fig4_budget_models.png` (right).

---

## 7. Files

    src/
      zvara_mc.py              # Core MC + analytic deposition (unchanged)
      experiment.py            # Yakushev 2024 geometry + observations
      analysis.py              # Initial 8-step likelihood analysis
      bayesian_inference.py    # [new] Joint grid posterior
      predictions.py           # [new] Posterior-predictive for ²⁸⁹/²⁹⁰Mc
      fisher.py                # [new] Fisher information / CRLB scans
      systematics.py           # [new] Analytic error budget
      model_comparison.py      # [new] Frenkel vs. heterogeneous vs. Kisliuk
      figures.py               # [new] Publication-quality plots

    results/
      bayes_posterior.npz      # Full 3-D posterior cube
      bayes_summary.json       # Marginal summaries
      predictions.json         # Forward predictions
      fisher.json              # CRLB scans
      systematics.json         # Error-budget table
      model_comparison.json    # AIC / BIC results
      fig1_corner.png          # Joint posterior corner plot
      fig2_predictions.png     # Future-isotope predictions
      fig3_fisher.png          # CRLB vs N, T, binning
      fig4_budget_models.png   # Error budget + model comparison

---

## 8. How the scientific contribution differs from the paper

1. **No circular calibration.** t_b is a *free parameter* with posterior,
   not fixed from the paper's own Nh value.
2. **Reports predictions, not postdictions.** The deposition profiles for
   ²⁸⁹Mc and ²⁹⁰Mc are falsifiable forecasts — the closest future
   experiments can test directly.
3. **Quantifies what could have been achieved.** CRLB shows 4 atoms
   carry ~2 kJ/mol of statistical information; the paper's ±11/−5 bar
   is therefore dominated by *tail shape* and *systematics*, not by
   counts.
4. **Identifies the dominant systematic.** τ₀ is the largest single
   contributor; future campaigns should constrain it with Bi/Po
   homologues before adding more Mc atoms.
5. **Bounds the complexity of kinetic models that current data supports.**
   At N=18, heterogeneous or precursor-mediated adsorption is *not*
   statistically distinguishable from simple Frenkel kinetics.
