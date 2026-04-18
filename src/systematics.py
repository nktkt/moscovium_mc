"""
Full systematic error budget for -ΔH_ads(Mc) in the Yakushev 2024
experiment.

Approach: implicit-function theorem on the mean-position equation

    x̄(ΔH, Θ) = v_gas · t_b / (t_b + τ₀·exp(ΔH·1000/RT)) · t_1/2 / ln2

Holding x̄ fixed (matched to data), dΔH/dΘ is computed analytically for
each nuisance parameter Θ ∈ {τ₀, T, v_gas, L_gap, flow, t_1/2}. The
corresponding systematic contribution is σ_stat = |dΔH/dΘ| · σ_Θ.

Total systematic = quadrature sum.  Combined with statistical σ (CRLB)
to produce a realistic total uncertainty comparable to the paper's
+11/-5 kJ/mol.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from zvara_mc import R_GAS, TAU_0_DEFAULT, LN2
from experiment import make_full_channel, MC288


# ------------------------------------------------------------------
# Analytic sensitivities
# ------------------------------------------------------------------
def sensitivities(dH_kJ: float, t_half: float, channel,
                   t_b: float, tau_0: float = TAU_0_DEFAULT) -> dict:
    """
    Compute dΔH/dΘ for each nuisance parameter at the reference point.

    Derivation:
      x̄ = v_gas · (t_b / (t_b + τ_a)) · t_half / ln2
      with τ_a = τ₀·exp(β), β = ΔH·1000/RT.
      ∂x̄/∂β = -x̄ · τ_a / (t_b + τ_a)       =>  dΔH/dβ = RT/1000
      For any Θ, dΔH = -(∂x̄/∂Θ) / (∂x̄/∂ΔH) · dΘ
      ∂x̄/∂ΔH = ∂x̄/∂β · 1000/RT  =  -x̄ · τ_a·1000 / [(t_b+τ_a)·RT]
    """
    T = channel.T
    v_gas = channel.v_gas
    tau_a = tau_0 * np.exp(dH_kJ * 1000.0 / (R_GAS * T))
    f = t_b / (t_b + tau_a)
    x_bar = v_gas * f * t_half / LN2

    # Partial of x_bar with respect to ΔH (in kJ/mol)
    dxbar_ddH = -x_bar * (tau_a / (t_b + tau_a)) * (1000.0 / (R_GAS * T))

    # Partial of x_bar w.r.t. each nuisance param
    dxbar_dtau0 = -x_bar * (tau_a / (t_b + tau_a)) / tau_0
    dxbar_dT = x_bar * (tau_a / (t_b + tau_a)) * \
               (dH_kJ * 1000.0 / (R_GAS * T ** 2))     # via τ_a temperature dep
    # plus channel.v_gas depends on T only through gas density (negligible here;
    # volumetric flow assumed fixed).  v_thermal enters t_b, handled separately.
    dxbar_dvgas = x_bar / v_gas
    dxbar_dtb = x_bar * (tau_a / (t_b * (t_b + tau_a)))  # via f_gas
    dxbar_dthalf = x_bar / t_half

    def propagate(dxbar_dtheta):
        if abs(dxbar_ddH) < 1e-30:
            return float("inf")
        return -dxbar_dtheta / dxbar_ddH

    return {
        "x_bar_m": x_bar,
        "tau_a_s": tau_a,
        "dDH_dtau0_per_s": propagate(dxbar_dtau0),
        "dDH_dT_per_K": propagate(dxbar_dT),
        "dDH_dvgas_per_mps": propagate(dxbar_dvgas),
        "dDH_dtb_per_s": propagate(dxbar_dtb),
        "dDH_dthalf_per_s": propagate(dxbar_dthalf),
    }


# ------------------------------------------------------------------
# Nuisance parameter uncertainties (informed estimates; references below)
# ------------------------------------------------------------------
NUISANCE = {
    # Frenkel pre-factor: typically 1e-13 s, but ranges 1e-14 to 1e-12
    # depending on adsorption site. Take factor-of-2 uncertainty as 1σ.
    "tau_0":  {"value": 1e-13, "sigma": 1e-13},       # log-normal; σ ≈ value
    # Isothermal temperature stability (typical ±5 K)
    "T":       {"value": 300.0, "sigma": 5.0},
    # v_gas uncertainty: from flow rate 1.5 L/min ±10% systematic
    "v_gas":   {"value": None, "sigma_rel": 0.10},
    # Effective t_b: diffusion model uncertain by factor ~2 (1σ)
    "t_b":     {"value": 20e-6, "sigma_rel": 0.5},
    # 288Mc half-life: 171 ±15 ms (reported uncertainty)
    "t_half":  {"value": 0.171, "sigma": 0.015},
}


def budget(dH_kJ: float = 54.0, results_dir: str = "../results") -> dict:
    chan = make_full_channel()
    t_half = MC288.t_half
    sens = sensitivities(dH_kJ, t_half, chan,
                          t_b=NUISANCE["t_b"]["value"])

    contribs = {}
    # τ₀ (kJ/mol per unit s — absolute scale; uncertainty ≈ value)
    contribs["tau_0"] = abs(sens["dDH_dtau0_per_s"]) * NUISANCE["tau_0"]["sigma"]
    # T
    contribs["T"] = abs(sens["dDH_dT_per_K"]) * NUISANCE["T"]["sigma"]
    # v_gas
    v_gas_sigma = NUISANCE["v_gas"]["sigma_rel"] * chan.v_gas
    contribs["v_gas"] = abs(sens["dDH_dvgas_per_mps"]) * v_gas_sigma
    # t_b
    tb_sigma = NUISANCE["t_b"]["sigma_rel"] * NUISANCE["t_b"]["value"]
    contribs["t_b"] = abs(sens["dDH_dtb_per_s"]) * tb_sigma
    # t_half
    contribs["t_half"] = abs(sens["dDH_dthalf_per_s"]) * NUISANCE["t_half"]["sigma"]

    syst_total = float(np.sqrt(sum(c ** 2 for c in contribs.values())))

    # Statistical from CRLB (Fisher I per atom = 0.0736 → σ_stat(N=4)=1.84)
    stat_N4 = 1.0 / np.sqrt(0.0736 * 4)

    total = float(np.sqrt(syst_total ** 2 + stat_N4 ** 2))

    report = {
        "dH_reference_kJ": dH_kJ,
        "sensitivities": sens,
        "nuisance_inputs": {k: v for k, v in NUISANCE.items()},
        "contributions_kJ": contribs,
        "syst_quadrature_kJ": syst_total,
        "stat_CRLB_N4_kJ": stat_N4,
        "total_kJ": total,
        "paper_reported_kJ_plus": 11.0,
        "paper_reported_kJ_minus": 5.0,
    }

    # Persist
    out = Path(results_dir) / "systematics.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=float)

    print("=== Systematic error budget on -ΔH_ads(Mc) ===\n")
    print(f"Reference point:  ΔH = {dH_kJ} kJ/mol, N = 4 atoms")
    print(f"x̄ at reference:  {sens['x_bar_m']*100:.2f} cm\n")
    print(f"{'Source':12s}  {'σ(source)':>15s}  {'→ σ(ΔH) [kJ/mol]':>20s}")
    print(f"{'-'*50}")
    print(f"{'τ₀':12s}  {NUISANCE['tau_0']['sigma']:>15.2e}  "
          f"{contribs['tau_0']:>20.2f}")
    print(f"{'T':12s}  {NUISANCE['T']['sigma']:>15.2f}  "
          f"{contribs['T']:>20.2f}")
    print(f"{'v_gas':12s}  {v_gas_sigma:>15.3e}  {contribs['v_gas']:>20.2f}")
    print(f"{'t_b':12s}  {tb_sigma:>15.3e}  {contribs['t_b']:>20.2f}")
    print(f"{'t_1/2':12s}  {NUISANCE['t_half']['sigma']:>15.3f}  "
          f"{contribs['t_half']:>20.2f}")
    print(f"{'-'*50}")
    print(f"{'Syst sum':12s}  {'':>15s}  {syst_total:>20.2f}")
    print(f"{'Stat (N=4)':12s}  {'':>15s}  {stat_N4:>20.2f}")
    print(f"{'Total':12s}  {'':>15s}  {total:>20.2f}")
    print(f"\nPaper reported: 54 +11 / -5 kJ/mol")
    print(f"Reproduced total (Gaussian approx): ± {total:.1f} kJ/mol")
    print(f"\nDominant syst: τ₀ ({contribs['tau_0']:.1f}) > "
          f"t_b ({contribs['t_b']:.1f}) > T ({contribs['T']:.1f})")
    print(f"\nSaved → {out}")
    return report


if __name__ == "__main__":
    budget()
