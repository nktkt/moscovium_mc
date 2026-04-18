"""
Joint Bayesian inference under the ADA (advection + Taylor-Aris
dispersion + Zvára adsorption) model.

Parameters: (ΔH_Mc, ΔH_Nh, log10 t_b).  Same priors as in
bayesian_inference.py.  The only change is the forward model:
exponential → ADA CDF.

Output: posterior grid, marginal summaries, and side-by-side comparison
with the pure-Zvára posterior.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from zvara_mc import R_GAS, LN2
from experiment import MC288, NH284
from transport import report as transport_report
from ada_model import ada_bin_probabilities
from bayesian_inference import (BIN_EDGES_TOTAL, MC_COUNTS, NH_COUNTS,
                                  multinomial_loglik,
                                  summarize_marginal, credible_interval,
                                  normalize_posterior)


# Precompute transport properties (species-specific D)
_TR_MC = transport_report("Mc")
_TR_NH = transport_report("Nh")
_D_EFF_MC = _TR_MC["D_eff_m2_s"]
_D_EFF_NH = _TR_NH["D_eff_m2_s"]
_V_GAS = _TR_MC["v_gas_m_s"]
_T = _TR_MC["T_K"]


# ------------------------------------------------------------------
# Prior: Gaussian on log10(t_b/μs) μ=1.3 σ=0.6, flat on ΔH in (20,120)
# ------------------------------------------------------------------
def log_prior(dH_mc, dH_nh, log10_tb_us):
    if not (20.0 <= dH_mc <= 100.0):  return -np.inf
    if not (20.0 <= dH_nh <= 120.0):  return -np.inf
    return -0.5 * ((log10_tb_us - 1.3) / 0.6) ** 2


def log_likelihood(dH_mc, dH_nh, t_b):
    p_mc = ada_bin_probabilities(dH_mc, MC288.t_half, _V_GAS, t_b,
                                   _D_EFF_MC, _T, BIN_EDGES_TOTAL)
    p_nh = ada_bin_probabilities(dH_nh, NH284.t_half, _V_GAS, t_b,
                                   _D_EFF_NH, _T, BIN_EDGES_TOTAL)
    return multinomial_loglik(MC_COUNTS, p_mc) + \
           multinomial_loglik(NH_COUNTS, p_nh)


def grid_posterior(n_dh: int = 61, n_tb: int = 31, verbose: bool = True):
    dH_mc = np.linspace(20.0, 100.0, n_dh)
    dH_nh = np.linspace(20.0, 120.0, n_dh)
    log_tb = np.linspace(0.0, 2.6, n_tb)
    logp = np.empty((n_dh, n_dh, n_tb))
    for i in range(n_dh):
        for j in range(n_dh):
            for k in range(n_tb):
                tb = 10.0 ** log_tb[k] * 1e-6
                logp[i, j, k] = (log_prior(dH_mc[i], dH_nh[j], log_tb[k]) +
                                  log_likelihood(dH_mc[i], dH_nh[j], tb))
        if verbose and (i + 1) % 10 == 0:
            print(f"  row {i+1}/{n_dh}")
    return dH_mc, dH_nh, log_tb, logp


def run(results_dir: str = "../results") -> dict:
    print("=== ADA Bayesian joint inference (Mc + Nh) ===")
    print(f"D_eff(Mc) = {_D_EFF_MC*1e4:.2f} cm²/s   "
          f"D_eff(Nh) = {_D_EFF_NH*1e4:.2f} cm²/s")
    dH_mc, dH_nh, log_tb, logp = grid_posterior()
    post = normalize_posterior(logp)

    m_mc = post.sum(axis=(1, 2))
    m_nh = post.sum(axis=(0, 2))
    m_tb = post.sum(axis=(0, 1))

    summary = {
        "model": "ADA (Zvára + Taylor-Aris dispersion)",
        "D_eff_Mc_cm2_s": float(_D_EFF_MC * 1e4),
        "D_eff_Nh_cm2_s": float(_D_EFF_NH * 1e4),
        "dH_Mc_kJ": summarize_marginal(dH_mc, m_mc),
        "dH_Nh_kJ": summarize_marginal(dH_nh, m_nh),
        "log10_tb_us": summarize_marginal(log_tb, m_tb),
    }

    # Compare with Zvára-only from previous inference
    zvara_file = Path(results_dir) / "bayes_summary.json"
    if zvara_file.exists():
        zv = json.load(open(zvara_file))
        summary["zvara_dH_Mc"] = zv["dH_Mc_kJ"]
        summary["zvara_dH_Nh"] = zv["dH_Nh_kJ"]
        summary["delta_dH_Mc_mode"] = (summary["dH_Mc_kJ"]["mode"]
                                         - zv["dH_Mc_kJ"]["mode"])
        summary["delta_dH_Nh_mode"] = (summary["dH_Nh_kJ"]["mode"]
                                         - zv["dH_Nh_kJ"]["mode"])

    out = Path(results_dir)
    np.savez(out / "ada_posterior.npz",
             dH_mc=dH_mc, dH_nh=dH_nh, log_tb=log_tb,
             posterior=post, marg_mc=m_mc, marg_nh=m_nh, marg_tb=m_tb)
    with open(out / "ada_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    def fmt(d):
        return (f"mean={d['mean']:.2f}  mode={d['mode']:.2f}  "
                f"68%CI=[{d['ci68_low']:.2f},{d['ci68_high']:.2f}]")
    print(f"\nADA:   -ΔH(Mc) = {fmt(summary['dH_Mc_kJ'])}")
    print(f"ADA:   -ΔH(Nh) = {fmt(summary['dH_Nh_kJ'])}")
    print(f"ADA:   log10 t_b = {fmt(summary['log10_tb_us'])}")
    if "zvara_dH_Mc" in summary:
        print(f"\nZvára: -ΔH(Mc) = {fmt(summary['zvara_dH_Mc'])}")
        print(f"Zvára: -ΔH(Nh) = {fmt(summary['zvara_dH_Nh'])}")
        print(f"\nShift in Mc mode: "
              f"{summary['delta_dH_Mc_mode']:+.2f} kJ/mol")
        print(f"Shift in Nh mode: "
              f"{summary['delta_dH_Nh_mode']:+.2f} kJ/mol")
    print(f"\nSaved → {out/'ada_posterior.npz'}, {out/'ada_summary.json'}")
    return summary


if __name__ == "__main__":
    run()
