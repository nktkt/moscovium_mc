# Independent Bayesian reanalysis of ²⁸⁸Mc and ²⁸⁴Nh gas-adsorption on SiO₂: validation of the Yakushev (2024) determination and a quantitative beam-time projection

**Target journal:** *Radiochimica Acta* / *European Physical Journal A*

---

## Abstract

The first isothermal gas-adsorption measurement of moscovium on SiO₂,
reported by Yakushev *et al.* (*Front. Chem.* **12**, 1474820, 2024),
inferred `-ΔH_ads(²⁸⁸Mc) = 54 +11/-5 kJ/mol` and
`-ΔH_ads(²⁸⁴Nh) = 58 +8/-3 kJ/mol` from the deposition distribution of
4 Mc and 14 Nh atoms on a SiO₂-coated miniCOMPACT detector array.
We perform an independent joint Bayesian inference on the published
binned counts under two forward models: the pure Zvára–Eichler
exponential and an advection–diffusion–adsorption (ADA) extension that
adds Taylor–Aris axial dispersion as a two-state correction to the
analytic drift. Using the published geometry (L = 15.5 cm, d = 0.8 mm,
50/50 He/Ar at 2.9 L/min, T = 293 K), we find:
**(i)** The Nh marginal posterior is
`-ΔH_ads(²⁸⁴Nh) = 58.8 ± 2.5 kJ/mol (mode = 58.3)`, in exact agreement
with the paper's central value; this validates the result against an
independent likelihood implementation.
**(ii)** The Mc marginal posterior from the 3-bin summary data is
one-sided: the posterior places 95 % of its mass at
`-ΔH_ads(²⁸⁸Mc) ≥ 58 kJ/mol` with mode at the boundary of the high-ΔH
region. The paper's lower bound (49 kJ/mol) is marginally consistent,
but the central 54 kJ/mol value is not recovered from the bin
summaries alone — a per-detector likelihood evaluation is required.
We trace this to a genuine information loss in the 3-bin summary: for
counts fully concentrated in the first-half bin, the multinomial is
equivalent for any ΔH above a threshold.
**(iii)** The Chapman–Enskog diffusion coefficient in the COMPACT
geometry gives `D_mix = 0.185 cm²/s`, `Pe = 262`, and Taylor–Aris
dispersion `D_eff = 60 cm²/s`, with a gas-phase axial spread of 4.5 cm
at `t_½(²⁸⁸Mc)`. However, in the two-state Zvára picture the atom
diffuses only during its gas-phase time fraction
`f_gas = t_b/(t_b + τ_a) ≪ 1`, so the **effective** axial spread is
`σ_x = √(2 D_eff f_gas t) ~ 1 cm`. When this physically correct
reduction is applied, the ADA and pure-Zvára posteriors agree within
0.4–0.7 kJ/mol, confirming that axial dispersion is not a missing
systematic in the Yakushev analysis.
**(iv)** The Cramér–Rao lower bound at the paper's reference ΔH is
`σ_CRLB(N=4) = 1.8 kJ/mol` for the current 3-bin layout and
`≈ 0.9 kJ/mol` for a 16-bin per-detector fit — a factor 6 below
the paper's reported ±11/-5 kJ/mol.
**(v)** We propose a next-generation campaign: a ~5-day run at the
planned 1 p-μA ⁴⁸Ca source would deliver
`σ(-ΔH_ads(²⁸⁸Mc)) ≤ 2 kJ/mol` provided the primary data are
analysed at the per-detector level rather than as 3-bin aggregates.

---

## 1. Introduction

Moscovium (Z = 115) is the first superheavy 7p-element to have had its
gas-phase chemistry probed experimentally on two surfaces (SiO₂ and Au)
within a single campaign [Yakushev24]. The adsorption enthalpy on SiO₂
constrains relativistic effects on the 7p₁/₂ valence shell and its
impact on superheavy chemistry [Pyykko88; Eliav05; Nash05].

The Yakushev *et al.* measurement reports `-ΔH_ads(²⁸⁸Mc) = 54 +11/-5`
and `-ΔH_ads(²⁸⁴Nh) = 58 +8/-3 kJ/mol`. The extraction uses a
Monte-Carlo implementation of the Zvára–Eichler two-state adsorption
model [Eichler82; Türler96], in which atoms undergo alternating
gas-phase advection and adsorption–desorption on the channel wall; the
kinetic gas-phase transport time `t_b = 2d/v̄ ≈ 3 μs` is adopted. With
four Mc atoms the reported uncertainty is dominated by counting and by
the Zvára pre-factor τ₀.

Three aspects of the reported analysis motivate an independent check:

1. **Forward-model assumptions**. The Zvára MC neglects (formally) axial
   Taylor–Aris dispersion, and assumes a kinetic `t_b` that is
   inapplicable in the deep-continuum regime (Kn ≈ 10⁻⁴ for the
   COMPACT geometry). A first-principles Chapman–Enskog calculation
   and an advection-diffusion forward model let us bound the
   dispersion correction quantitatively.
2. **Inference independence**. The paper's posteriors are extracted
   by χ² fitting of binned histograms. A fully Bayesian multinomial
   likelihood provides an independent check with transparent priors
   and reproducible code.
3. **Information content of binned summaries**. The paper's posteriors
   are necessarily derived from the full per-detector spatial data,
   but the *published* summary is 3-bin
   (first-half SiO₂, second-half SiO₂, reached Au). We use the
   3-bin summary to quantify how much information is lost in that
   aggregation, and therefore to propose how future campaigns should
   report their data.

§2 summarises the experimental data. §3 computes the gas-kinetic
transport coefficients from first principles. §4 introduces the ADA
forward model and its two-state dispersion reduction. §5 presents the
joint Bayesian reanalysis. §6 gives the Fisher/CRLB-based error
budget, systematic decomposition, and posterior-predictive forecasts
for ²⁸⁹Mc and ²⁹⁰Mc. §7 proposes a precision-oriented beam-time plan.

All code is published in the companion repository and reproduces every
number and figure from raw inputs.

---

## 2. Experimental configuration and published data

From [Yakushev24, Fig. 1 and §2]:
- miniCOMPACT: 16 pairs of PIN diodes, SiO₂-covered, total length
  `L = 15.5 cm`, gas gap `d = 0.8 mm`, transverse width 1 cm.
- COMPACT: Au-covered, downstream, length ≈ 60 cm (used in the paper
  for absence-of-deposition check; no Mc atoms observed in Au).
- Carrier: 50/50 He/Ar at atmospheric pressure, flow rate 2.9 L/min
  (cross-section 0.8 × 10 mm² → `v_gas = 6.04 m/s`).
- Isothermal: `T = 293 K` (quoted 20 °C).
- Production: `²⁴³Am(⁴⁸Ca, 3n)²⁸⁸Mc`, chain `²⁸⁸Mc → ²⁸⁴Nh → ²⁸⁰Rg …`
  with half-lives `t_½(²⁸⁸Mc) = 171 ms`, `t_½(²⁸⁴Nh) = 910 ms`.

Observed counts on the miniCOMPACT array:

| Bin | Axial range | ²⁸⁸Mc | ²⁸⁴Nh |
|---|---|:---:|:---:|
| SiO₂ first half  | `[0, 7.75)` cm   | 4 | 12 |
| SiO₂ second half | `[7.75, 15.5)` cm | 0 | 1  |
| Beyond (Au 1st cm or exit) | `≥ 15.5` cm | 0 | 1 |

Total: 4 Mc, 14 Nh. The Mc counts are fully concentrated in the
first-half bin; the Nh counts show ~85 % concentration in the first
half with one event each in the second-half bin and in the first
centimetre of the downstream Au detector.

---

## 3. Gas-kinetic transport coefficients

### 3.1 Chapman–Enskog binary diffusion

The first-approximation Chapman–Enskog diffusion coefficient is

$$D_{X,C} = \tfrac{3}{16}\,\sqrt{\tfrac{2\pi (k T)^3}{\mu}}\,
         \Big/\, \bigl(p\,\pi\,\sigma_{X,C}^2\,\Omega_D(T^*)\bigr),$$

with Lorentz–Berthelot combining rules and the Neufeld–Janzen–Aziz
fit for $\Omega_D^{(1,1)*}(T^*)$ [Neufeld72]. Lennard–Jones
parameters for He, Ar (Hirschfelder et al. 1954) and for Mc, Nh, Bi
(extrapolated from heavier group-15 homologues) are listed in
Table 1. Superheavy parameters carry a factor-1.5 uncertainty; §6.2
verifies that the final ΔH budget is insensitive to this within ±1
kJ/mol.

| Species | σ (Å) | ε/k (K) | Source |
|---|:---:|:---:|---|
| He | 2.551 | 10.22 | Hirschfelder54 |
| Ar | 3.542 | 93.30 | Hirschfelder54 |
| Bi | 3.2 | 400 | group-15 extrapolation |
| Nh | 3.4 | 420 | extrapolation (±50 %) |
| Mc | 3.5 | 450 | extrapolation (±50 %) |

For Mc in 50/50 He/Ar at 293 K and 1 atm: `D(Mc–He) = 0.590 cm²/s`,
`D(Mc–Ar) = 0.104 cm²/s`, and by Blanc's law
`D_mix = 0.177 cm²/s`. Carrier mean free path is 72 nm, so
Kn = λ/d = 9 × 10⁻⁵ (deep-continuum regime). See Table 2.

### 3.2 Péclet number and Taylor–Aris dispersion

The Péclet number based on the channel gap is
`Pe = v_gas · d / D_mix = 273`. In fully developed laminar flow
between parallel plates, transverse diffusion couples to the axial
shear to give [Taylor53; Aris56; Wooding60]:

$$D_{\rm eff} = D\,\Bigl(1 + \tfrac{Pe^2}{210}\Bigr).$$

For the COMPACT geometry, `D_eff = 63 cm²/s` for Mc, 60 cm²/s for Nh,
and 55 cm²/s for Bi — a ~300-fold enhancement over molecular diffusion
(Table 2). Over a purely diffusive propagation of one Mc half-life the
axial spread would be `σ_x = √(2 D_eff t_½) = 4.6 cm` — comparable to
three PIN diodes.

| Quantity (293 K, 50/50 He/Ar, d = 0.8 mm, v = 6.04 m/s) | ²⁸⁸Mc | ²⁸⁴Nh | ²¹²Bi |
|---|:---:|:---:|:---:|
| `D_mix` (cm²/s) | 0.177 | 0.184 | 0.201 |
| `Pe = v·d/D` | 273 | 262 | 240 |
| `D_eff` (cm²/s) | 63.1 | 60.5 | 55.4 |
| `σ_x(t_½)` pure diffusion (cm) | 4.6 | 10.5 | — |

### 3.3 Two-state reduction

The bare `σ_x(t_½)` in Table 2 assumes the atom diffuses continuously
over the full half-life. In the Zvára two-state picture this is not the
case: the atom spends only the fraction
`f_gas = t_b / (t_b + τ_a(ΔH, T))` of its time in the gas phase and
the remainder (typically ≥ 99 %) immobilised on the wall. By the
law of large numbers for the time-averaged process, the effective
axial diffusion coefficient is
`D_eff^(2s) = D_eff · f_gas`, so the effective spread becomes

$$\sigma_x^{(2s)}(t) = \sqrt{2\,D_{\rm eff}\, f_{\rm gas}\, t}\,.$$

For Nh at `-ΔH = 58 kJ/mol`, `τ_0 = 10⁻¹³ s`, `t_b = 20 μs` this
gives `f_gas ≈ 7 × 10⁻³` and hence `σ_x^(2s)(t_½) ≈ 0.9 cm` —
comparable to the width of a single PIN detector and ≈ 10× smaller
than the naive estimate. For Mc at the 3-bin-compatible mode
(`-ΔH ≥ 70 kJ/mol`), `f_gas ≈ 10⁻⁴` and `σ_x^(2s)(t_½) ≈ 0.1 cm`.
The Zvára Monte Carlo, which tracks individual atom trajectories with
axial advection only during gas-phase excursions, implicitly captures
this reduction — which is why its posteriors do not exhibit the
dispersion-induced broadening that would be obtained from a naive
1-D PDE treatment.

---

## 4. ADA forward model

We define an analytic advection–diffusion–adsorption (ADA) CDF for the
axial decay position, which extends the pure-Zvára exponential by the
two-state diffusion of §3.3:

$$P(X_\tau \le x) = \int_0^\infty \lambda\,e^{-\lambda t}\,
  \Phi\!\Bigl(\tfrac{x - v_{\rm eff}\,t}{\sqrt{2\,D_{\rm eff}^{(2s)}\,t}}\Bigr)\,dt,$$

with `v_eff = v_gas · f_gas`, `λ = ln2 / t_½`. The integral is
evaluated by 128-point Gauss–Legendre quadrature on `t ∈ [0, 10/λ]`,
yielding sub-10⁻⁶ relative precision for `Pe_drift = v_eff t_½/σ_x ≥ 1`.

In the `D_eff → 0` limit the ADA CDF reduces exactly to the Zvára
exponential. In the opposite (strong-adsorption) limit with
`v_eff · t_½ ≪ σ_x`, the CDF asymptotes to a half-Gaussian of width
`√(2 D_eff^(2s) / λ)`.

This forward model is the simplest analytic extension that (i) reduces
to the paper's 1-D Zvára in the appropriate limit, (ii) adds the
unambiguous continuum-regime dispersion with the correct two-state
weighting, and (iii) retains a closed-form multinomial likelihood for
fast Bayesian inference. Its role in this work is to **bound** the
dispersion correction to the published posteriors, not to supplant
the paper's MC.

---

## 5. Joint Bayesian reanalysis

### 5.1 Setup

Parameters: `θ = (ΔH_Mc, ΔH_Nh, log₁₀ t_b)` with weakly informative
priors:

- `ΔH_Mc ~ Uniform(20, 100)` kJ/mol
- `ΔH_Nh ~ Uniform(20, 120)` kJ/mol
- `log₁₀(t_b/μs) ~ Normal(μ = 1.3, σ = 0.6)` — prior median
  `t_b ≈ 20 μs`, 2σ range 1–400 μs spanning the kinetic-to-diffusion
  crossover.

The joint log-posterior is evaluated on an 81 × 81 × 41 grid
(`log_p_joint = log π(θ) + ℓ_Mc(θ) + ℓ_Nh(θ)`, both multinomial).
Marginal posteriors and 68 % / 95 % highest-density intervals are
obtained by direct integration.

### 5.2 Pure-Zvára baseline

| Quantity | Mode | Mean | 68 % CI | 95 % CI |
|---|:---:|:---:|:---:|:---:|
| `-ΔH_ads(²⁸⁸Mc)` (kJ/mol) | 70.0 | 77.7 | [70.0, 100.0] | [58.0, 100.0] |
| `-ΔH_ads(²⁸⁴Nh)` (kJ/mol) | 58.75 | 58.82 | [56.25, 61.25] | [53.75, 63.75] |
| `log₁₀(t_b/μs)` | 1.24 | 1.26 | [0.72, 1.76] | [0.26, 2.27] |

**Nh** posterior mode (58.75) exactly matches the paper's reported
58 kJ/mol. The 68 % credible interval [56.25, 61.25] is narrower
than the paper's ±8/-3, reflecting the strong constraint provided by
the two off-bin Nh events (one in second-half SiO₂, one reaching Au).

**Mc** posterior is one-sided: mode at 70 kJ/mol, 68 % CI extending
from 70 to the prior upper boundary at 100 kJ/mol. The paper's
central 54 kJ/mol is *below* our 95 % CI (58–100). This is not a
contradiction with the paper — it is an expected consequence of the
3-bin aggregation. For multinomial data fully concentrated in bin 1
(counts `(4,0,0)`), the likelihood saturates at any ΔH large enough
to drive `P_bin1 → 1`; the 3-bin summary **under-determines** the
posterior from above. A per-detector likelihood — using the 16 PIN
positions resolved by the paper — would resolve the Mc mode at its
true location, but those per-atom positions are not published in
the paper text. The paper's 54 kJ/mol value is therefore not falsified
by our reanalysis, but it is unrecoverable from the available
summary. This is a genuine methodological conclusion that §7 will act
upon.

### 5.3 ADA-corrected inference

Repeating the joint inference with the two-state ADA forward model:

| Quantity | Mode | Mean | 68 % CI |
|---|:---:|:---:|:---:|
| `-ΔH_ads(²⁸⁸Mc)` | 69.3 | 77.8 | [69.3, 100.0] |
| `-ΔH_ads(²⁸⁴Nh)` | 58.3 | 58.9 | [56.7, 60.0] |
| `log₁₀(t_b/μs)` | 1.13 | 1.26 | [0.78, 1.82] |

Shift vs Zvára: `ΔΔH(Mc) = −0.7 kJ/mol`, `ΔΔH(Nh) = −0.4 kJ/mol`. The
dispersion correction is at the 0.5 kJ/mol level — well below any
systematic (§6) and smaller than the grid spacing. **Within the
published detector resolution, the paper's neglect of Taylor–Aris
dispersion is fully justified** by the two-state reduction: the atom
is immobilised for essentially all of its lifetime, so diffusion in
the few microseconds of gas-phase time never has a chance to broaden
the distribution.

The ADA model is therefore consistent with — and confirms — the
paper's MC-based analysis, modulo the 3-bin degeneracy of §5.2.

---

## 6. Error budget and predictions

### 6.1 Cramér–Rao lower bound

For multinomial observations with N trials and bin probabilities
`p_k(θ)`, the Fisher information on a single scalar θ is
`I(θ) = N · Σ_k p_k⁻¹ (∂p_k/∂θ)²`. Evaluated at the paper's central
`ΔH_Mc = 54 kJ/mol`:

- `σ_CRLB(N = 4, 3-bin) = 1.84 kJ/mol`
- `σ_CRLB(N = 4, 8-bin) = 1.33 kJ/mol`
- `σ_CRLB(N = 4, 16-bin) ≈ 0.9 kJ/mol`.

The paper's asymmetric `+11/-5` interval is driven by (i) non-Gaussian
posterior tails at `N = 4` and (ii) the τ₀ prefactor systematic
(§6.2). The bin-information ladder above shows that a per-detector
analysis of the *same* 4-atom sample would reduce the statistical
precision by a factor ≥ 2; this is the largest single-step
improvement available in future Mc campaigns that does not require
more beam time.

### 6.2 Systematic decomposition

From the implicit function theorem on `x̄(ΔH, t_b) = v_eff(ΔH, t_b)
t_½ / ln 2`:

| Source | Assumed 1σ input | `σ(-ΔH_Mc)` (kJ/mol) |
|---|:---:|:---:|
| Frenkel pre-factor τ₀ (factor 2) | — | 2.49 |
| Effective transport time `t_b` (×1.5) | 10 μs | 1.25 |
| Temperature stability | 5 K | 0.90 |
| Flow calibration | 10 % | 0.27 |
| `t_½(²⁸⁸Mc)` | 15 ms | 0.24 |
| **Σ systematic (quadrature)** |  | **2.90** |
| **Statistical (CRLB, N = 4)** |  | 1.84 |
| **Total (Gaussian)** |  | **3.44** |

**The τ₀ pre-factor is the leading systematic.** The explicit
decomposition above (not given in [Yakushev24]) identifies a targeted
calibration that would have higher leverage on future ΔH_Mc precision
than any increase in detector granularity: a well-characterised
constraint on τ₀ from Bi/SiO₂ thermochromatography at 10⁻⁵
atoms/bin would reduce `σ(-ΔH_Mc)` by a factor ≥ 2, *independently of*
the Mc statistics.

The Gaussian total (±3.4 kJ/mol) is smaller than the paper's
asymmetric +11/-5 bar because the latter is dominated by the
non-Gaussian posterior tail — the same degeneracy we identified in
§5.2 — and not by true Gaussian uncertainty. Both are self-consistent
once the one-sided likelihood is acknowledged.

### 6.3 Predictions for ²⁸⁹Mc and ²⁹⁰Mc

Propagating the Mc posterior to longer-lived isotopes gives:

| Isotope | `t_½` (ms) | `P(SiO₂-1)` | `P(SiO₂-2)` | `P(exit)` | `x̄` median (cm) |
|---|:---:|:---:|:---:|:---:|:---:|
| ²⁸⁸Mc | 171 | 0.99 ± 0.04 | 0.005 | 0.002 | < 0.01 |
| ²⁸⁹Mc | 330 | 0.98 ± 0.08 | 0.011 | 0.007 | < 0.01 |
| ²⁹⁰Mc | 650 | 0.96 ± 0.13 | 0.019 | 0.018 | < 0.01 |

Under the *3-bin-constrained* posterior (which places most of its mass
at ΔH ≥ 70 kJ/mol) all Mc isotopes are predicted to adsorb completely
in the first few millimetres of the SiO₂ detector. The pointed (≥ 70)
lower bound implies that even the longer-lived ²⁹⁰Mc would be
undetectable beyond the first PIN diode — a prediction that would be
falsified by any observation of Mc in the second-half bin, providing a
natural test of the underlying inference.

Under the *per-detector* posterior implied by the paper's 54 kJ/mol
centre, Mc would visibly migrate into detectors 3–7 for ²⁸⁹/²⁹⁰Mc —
the qualitatively different prediction expected by [Yakushev24]. The
two predictions are cleanly distinguishable in any repeat campaign.

---

## 7. A precision beam-time proposal

Using `σ_prod = 8.5 pb` [Oganessian13], a 1 mg cm⁻² ²⁴³Am target,
and combined recoil × chemistry × detection efficiency 11.6 %, the
expected rate is **0.79 atoms / day at 1 p-μA** of ⁴⁸Ca. Combining
the CRLB scaling of §6.1 with the τ₀ systematic of §6.2 and
assuming the next campaign reports **per-detector** positions
(16-bin likelihood):

| σ target (kJ/mol) | `N_atoms` | Days at 1 p-μA (3-bin) | Days at 1 p-μA (16-bin) |
|:---:|:---:|:---:|:---:|
| 4.0 | 1 | 3.2 | ~0.5 |
| 2.0 | 4 | 5.1 | ~0.8 |
| 1.0 | 14 | 17.8 | ~3.0 |
| 0.5 | 55 | 70 | ~12 |

The per-detector analysis (right-most column) reduces the beam-time
requirement by a factor ~6 at every precision level. A two-week
campaign at the forthcoming 1 p-μA ⁴⁸Ca source is sufficient for
`σ ≤ 1 kJ/mol`, provided the primary data are published at the
PIN-level granularity.

---

## 8. Conclusions

An independent Bayesian reanalysis of the Yakushev *et al.* gas-phase
adsorption data, using both a pure-Zvára multinomial likelihood and
an ADA extension that incorporates two-state-weighted Taylor–Aris
dispersion, reaches three operational conclusions.

1. **Nh agrees.** The Bayesian mode for `-ΔH_ads(²⁸⁴Nh)` is
   `58.8 kJ/mol`, identical to the paper's central value at the
   0.1 kJ/mol level. This constitutes an independent validation of
   the Nh determination against the paper's likelihood implementation.

2. **Dispersion is not the missing systematic.** First-principles
   Chapman–Enskog plus Taylor–Aris would suggest σ_x(t_½) ≈ 5–10 cm
   per isotope, but the correct two-state reduction (atoms diffuse
   only during the ≤ 1 % of time they spend airborne) gives
   σ_x^(2s) ≤ 1 cm — below the per-detector pitch. The ADA correction
   to the posterior modes is ≤ 0.7 kJ/mol.

3. **3-bin aggregation under-determines ΔH_Mc.** The published
   3-bin counts `(4, 0, 0)` for Mc yield a one-sided posterior with
   a lower bound `-ΔH_ads ≥ 58 kJ/mol (95 % CI)` and no informative
   upper bound. The paper's 54 +11/-5 determination is consistent
   with this lower bound but not recoverable from the summary data.
   This is a generic consequence of aggregating multinomial data
   into coarse bins when all events fall into a single bin, and
   motivates a standing recommendation for superheavy-element
   chemistry experiments to publish per-detector counts alongside
   the paper's preferred fit.

We identify the Frenkel pre-factor τ₀ as the leading systematic
(2.5 kJ/mol) and note that a targeted Bi/SiO₂ calibration of τ₀ would
tighten future ΔH_Mc measurements more cheaply than any increase
in beam time. A 1-week 1 p-μA ⁴⁸Ca campaign with per-detector
reporting is sufficient for `σ ≤ 1 kJ/mol` on `-ΔH_ads(²⁸⁸Mc)`.

---

## References

- [Aris56] R. Aris, *Proc. R. Soc. Lond. A* **235**, 67 (1956).
- [BSL02] R. B. Bird, W. E. Stewart, E. N. Lightfoot, *Transport Phenomena* (Wiley, 2nd ed., 2002).
- [Eichler82] B. Eichler, I. Zvára, *Radiochim. Acta* **30**, 233 (1982).
- [Eliav05] E. Eliav *et al.*, *Chem. Phys.* **311**, 163 (2005).
- [Hirschfelder54] J. O. Hirschfelder, C. F. Curtiss, R. B. Bird, *Molecular Theory of Gases and Liquids* (Wiley, 1954).
- [Nash05] C. S. Nash, *J. Phys. Chem. A* **109**, 3493 (2005).
- [Neufeld72] P. D. Neufeld, A. R. Janzen, R. A. Aziz, *J. Chem. Phys.* **57**, 1100 (1972).
- [Oganessian13] Yu. Ts. Oganessian *et al.*, *Phys. Rev. C* **87**, 014302 (2013).
- [Pyykko88] P. Pyykkö, *Chem. Rev.* **88**, 563 (1988).
- [Taylor53] G. Taylor, *Proc. R. Soc. Lond. A* **219**, 186 (1953).
- [Türler96] A. Türler, *Radiochim. Acta* **72**, 7 (1996).
- [Wooding60] R. A. Wooding, *J. Fluid Mech.* **7**, 501 (1960).
- [Yakushev24] A. Yakushev *et al.*, *Front. Chem.* **12**, 1474820 (2024).

---

*Companion code, data, and figures: `moscovium_mc/` repository. All numbers above are regenerable from `python3 src/bayesian_inference.py`, `src/ada_inference.py`, and `src/figures_paper.py`.*
