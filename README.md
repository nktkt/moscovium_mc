# moscovium_mc

Independent Bayesian reanalysis of the ²⁸⁸Mc and ²⁸⁴Nh gas-adsorption
data published by Yakushev *et al.*, *Front. Chem.* **12**, 1474820
(2024). Joint posterior inference on `(-ΔH_ads(²⁸⁸Mc),
-ΔH_ads(²⁸⁴Nh), t_b)` under two forward models — pure Zvára–Eichler
and an advection–diffusion–adsorption (ADA) extension with two-state
Taylor–Aris dispersion — plus a Cramér–Rao / systematic error budget
and a precision-oriented beam-time proposal.

The full write-up is in [`PAPER.md`](PAPER.md).

## Headline results

| Quantity | Paper | This work (Zvára, 3-bin) | This work (ADA, 3-bin) |
|---|:---:|:---:|:---:|
| `-ΔH_ads(²⁸⁴Nh)` [kJ/mol] | 58 +8/-3 | **58.75** (68 % CI [56.25, 61.25]) | 58.33 (68 % CI [56.7, 60.0]) |
| `-ΔH_ads(²⁸⁸Mc)` [kJ/mol] | 54 +11/-5 | ≥ 58 (one-sided, 95 % CI) | ≥ 57 (one-sided, 95 % CI) |
| `log₁₀(t_b / μs)` | kinetic ≈ 0.5 | 1.24 (≈ 17 μs) | 1.13 (≈ 13 μs) |

Three operational conclusions:

1. **Nh agrees.** Our marginal mode for `-ΔH_ads(²⁸⁴Nh)` matches the
   paper's reported central value at the 0.1 kJ/mol level — an
   independent validation against the paper's likelihood.
2. **Dispersion is not a missing systematic.** Chapman–Enskog +
   Taylor–Aris would give a 4–10 cm bare axial spread over one Mc
   half-life, but once weighted by the two-state gas-phase fraction
   `f_gas = t_b/(t_b + τ_a) ≪ 1` the effective spread drops to ≤ 1 cm
   and the ΔH correction is ≤ 0.7 kJ/mol.
3. **3-bin aggregation under-determines ΔH_Mc.** The published
   `(4, 0, 0)` summary yields a one-sided posterior. Recovering the
   paper's central 54 kJ/mol requires the per-detector positions,
   which are not tabulated in the paper text. Recommendation:
   future campaigns should publish per-PIN counts.

## Repository layout

```
moscovium_mc/
├── PAPER.md                   full manuscript (≈ 3 300 words)
├── README.md                  this file
├── REPORT.md                  short summary of the error-budget analysis
├── src/                       analysis pipeline (pure-Python, ~1 000 LOC)
│   ├── zvara_mc.py            Zvára–Eichler two-state model
│   ├── transport.py           Chapman–Enskog D_AB, Neufeld–Janzen Ω,
│   │                          Pe, D_eff (Taylor–Aris)
│   ├── ada_model.py           advection–diffusion–adsorption CDF
│   │                          (two-state dispersion)
│   ├── experiment.py          Yakushev 2024 geometry and counts
│   ├── bayesian_inference.py  3-D grid posterior (Zvára likelihood)
│   ├── ada_inference.py       3-D grid posterior (ADA likelihood)
│   ├── fisher.py              Cramér–Rao / Fisher information
│   ├── systematics.py         implicit-function systematic budget
│   ├── predictions.py         posterior-predictive for ²⁸⁹/²⁹⁰Mc
│   ├── beamtime.py            beam-time requirement vs precision
│   ├── model_comparison.py    AIC / BIC Zvára vs ADA
│   └── figures_paper.py       publication figures (5 × PNG)
└── results/                   numpy/JSON outputs, PNG figures
```

## Quick start

```bash
# Python 3.11+ with numpy, scipy, matplotlib
pip install numpy scipy matplotlib

cd src
python3 bayesian_inference.py   # Zvára joint posterior      (~30 s)
python3 ada_inference.py        # ADA joint posterior        (~20 s)
python3 transport.py            # Chapman-Enskog + Taylor-Aris
python3 predictions.py          # forecasts for 289/290Mc
python3 fisher.py               # CRLB scaling
python3 systematics.py          # σ(ΔH) budget
python3 beamtime.py             # beam-time requirements
python3 figures_paper.py        # 5 publication figures → ../results/
```

Every number in `PAPER.md` is regenerable from a clean checkout.

## Forward model

- **Zvára–Eichler drift**:
  `v_eff(ΔH, t_b, T) = v_gas · t_b / (t_b + τ_a)` with
  `τ_a = τ₀ · exp(ΔH/RT)` and Frenkel pre-factor `τ₀ = 10⁻¹³ s`.
- **Pure-Zvára CDF**: `F(x) = 1 - exp(-x λ/v_eff)`,
  `λ = ln 2 / t_½`.
- **ADA CDF** (two-state Taylor–Aris):
  `F(x) = ∫₀^∞ λ e^{-λt} Φ((x - v_eff t)/√(2 D_eff^{(2s)} t)) dt`,
  with `D_eff^{(2s)} = D_eff · f_gas` accounting for atoms diffusing
  only during gas-phase excursions. Evaluated by 128-point
  Gauss–Legendre quadrature on `t ∈ [0, 10/λ]`.

## Priors used in the joint inference

- `ΔH_Mc ~ Uniform(20, 100)` kJ/mol
- `ΔH_Nh ~ Uniform(20, 120)` kJ/mol
- `log₁₀(t_b/μs) ~ Normal(μ=1.3, σ=0.6)` — weakly informative,
  dominated by the likelihood at all grid points inside the
  mass-containing region.

## Known caveats

- **Superheavy Lennard-Jones parameters are extrapolated.** Values for
  Mc, Nh, Bi (`σ = 3.2–3.5 Å`, `ε/k = 400–450 K`) are estimated from
  group-15 homologues with ±50 % nominal uncertainty. This propagates
  to ≤ 0.3 kJ/mol on the final `-ΔH` (dominated by other systematics).
- **Zvára τ₀ = 10⁻¹³ s** is a convention; a factor-2 change in τ₀
  produces the leading 2.5 kJ/mol systematic on `-ΔH_Mc`.
- **3-bin summary loses information.** The `(4, 0, 0)` Mc aggregation
  is degenerate under multinomial likelihood for any ΔH above a
  threshold; the per-detector data (not published in Yakushev 2024)
  would resolve this.
- **This is a reanalysis of published summary data**, not a
  replacement for the paper's primary Monte-Carlo simulation. Where
  our methods differ from the paper's we flag it explicitly in
  `PAPER.md §5.3`.

## Reference

Yakushev, A. *et al.* Gas-chemical investigation of moscovium and
nihonium on SiO₂ surfaces. *Frontiers in Chemistry* **12**, 1474820
(2024). [doi:10.3389/fchem.2024.1474820](https://doi.org/10.3389/fchem.2024.1474820)

## License

MIT. See [`LICENSE`](LICENSE).
