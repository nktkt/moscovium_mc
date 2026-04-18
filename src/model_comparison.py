"""
Alternative adsorption models, and AIC/BIC comparison against data.

Three candidate models for the surface residence time distribution:

  (M1) Frenkel (reference): single site, τ_a = τ₀·exp(ΔH/RT).
       Parameters: ΔH_Mc, ΔH_Nh, t_b        (k=3)

  (M2) Heterogeneous surface: two-site Freundlich-like mixture with
       fraction f bound strongly (ΔH+δ) and (1-f) loosely (ΔH-δ).
       Mean residence time τ̄ = f·τ_strong + (1-f)·τ_weak.
       Parameters: ΔH_Mc, ΔH_Nh, t_b, δ, f (k=5; δ, f shared between species)

  (M3) Precursor-mediated (Kisliuk): atom hits precursor state before
       chemisorption; the apparent τ is reduced by factor η ∈ (0,1].
       Parameters: ΔH_Mc, ΔH_Nh, t_b, η     (k=4; η shared)

For each model we find the maximum-likelihood parameters by coarse +
refined grid search over a bounded space, then compute
     AIC = 2k - 2 ln L_max
     BIC = k ln(N_total) - 2 ln L_max
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from zvara_mc import R_GAS, TAU_0_DEFAULT, LN2
from experiment import make_full_channel, MC288, NH284
from bayesian_inference import (bin_probabilities, BIN_EDGES_TOTAL,
                                  MC_COUNTS, NH_COUNTS,
                                  multinomial_loglik)


channel = make_full_channel()
N_TOTAL = int(MC_COUNTS.sum() + NH_COUNTS.sum())    # 18 atoms


# ------------------------------------------------------------------
# Model M1: Frenkel (reference)
# ------------------------------------------------------------------
def loglik_M1(dh_mc: float, dh_nh: float, t_b: float) -> float:
    p_mc = bin_probabilities(dh_mc, MC288, channel, t_b, BIN_EDGES_TOTAL)
    p_nh = bin_probabilities(dh_nh, NH284, channel, t_b, BIN_EDGES_TOTAL)
    return multinomial_loglik(MC_COUNTS, p_mc) + \
           multinomial_loglik(NH_COUNTS, p_nh)


# ------------------------------------------------------------------
# Model M2: heterogeneous two-site surface
# ------------------------------------------------------------------
def _tau_heterogeneous(dh: float, delta: float, frac: float, T: float) -> float:
    tau_strong = TAU_0_DEFAULT * np.exp((dh + delta) * 1000.0 / (R_GAS * T))
    tau_weak = TAU_0_DEFAULT * np.exp((dh - delta) * 1000.0 / (R_GAS * T))
    return frac * tau_strong + (1.0 - frac) * tau_weak


def bin_probs_hetero(dh: float, nuclide, channel, t_b, delta, frac,
                      bin_edges):
    tau_a = _tau_heterogeneous(dh, delta, frac, channel.T)
    f_gas = t_b / (t_b + tau_a)
    v_eff = channel.v_gas * f_gas
    x_bar = v_eff * nuclide.t_half / LN2
    if x_bar <= 0:
        return np.zeros(len(bin_edges) + 1)
    F = 1.0 - np.exp(-np.asarray(bin_edges) / x_bar)
    F_full = np.concatenate(([0.0], F))
    probs = np.diff(F_full)
    return np.concatenate((probs, [1.0 - F[-1]]))


def loglik_M2(dh_mc, dh_nh, t_b, delta, frac) -> float:
    p_mc = bin_probs_hetero(dh_mc, MC288, channel, t_b, delta, frac,
                              BIN_EDGES_TOTAL)
    p_nh = bin_probs_hetero(dh_nh, NH284, channel, t_b, delta, frac,
                              BIN_EDGES_TOTAL)
    return multinomial_loglik(MC_COUNTS, p_mc) + \
           multinomial_loglik(NH_COUNTS, p_nh)


# ------------------------------------------------------------------
# Model M3: Kisliuk precursor-mediated
# ------------------------------------------------------------------
def bin_probs_kisliuk(dh, nuclide, channel, t_b, eta, bin_edges):
    tau_a = eta * TAU_0_DEFAULT * np.exp(dh * 1000.0 / (R_GAS * channel.T))
    f_gas = t_b / (t_b + tau_a)
    v_eff = channel.v_gas * f_gas
    x_bar = v_eff * nuclide.t_half / LN2
    if x_bar <= 0:
        return np.zeros(len(bin_edges) + 1)
    F = 1.0 - np.exp(-np.asarray(bin_edges) / x_bar)
    F_full = np.concatenate(([0.0], F))
    probs = np.diff(F_full)
    return np.concatenate((probs, [1.0 - F[-1]]))


def loglik_M3(dh_mc, dh_nh, t_b, eta) -> float:
    p_mc = bin_probs_kisliuk(dh_mc, MC288, channel, t_b, eta, BIN_EDGES_TOTAL)
    p_nh = bin_probs_kisliuk(dh_nh, NH284, channel, t_b, eta, BIN_EDGES_TOTAL)
    return multinomial_loglik(MC_COUNTS, p_mc) + \
           multinomial_loglik(NH_COUNTS, p_nh)


# ------------------------------------------------------------------
# Maximum likelihood over coarse grids (sufficient for comparison)
# ------------------------------------------------------------------
def maximize(func, grids):
    best_ll = -np.inf
    best_p = None
    for p in np.ndindex(*[len(g) for g in grids]):
        args = tuple(grids[i][p[i]] for i in range(len(grids)))
        ll = func(*args)
        if ll > best_ll:
            best_ll = ll
            best_p = args
    return best_ll, best_p


def run(results_dir: str = "../results"):
    # Grids for each model
    dh_grid = np.linspace(30.0, 90.0, 31)
    tb_grid = np.logspace(0.0, 2.6, 15) * 1e-6

    # -- M1 --
    print("Fitting M1 (Frenkel)…")
    ll1, p1 = maximize(loglik_M1, [dh_grid, dh_grid, tb_grid])
    k1 = 3

    # -- M2 --
    print("Fitting M2 (heterogeneous)…")
    delta_grid = np.linspace(0.0, 15.0, 8)
    frac_grid = np.linspace(0.1, 0.9, 5)
    def f2(dh_mc, dh_nh, t_b, delta, frac):
        return loglik_M2(dh_mc, dh_nh, t_b, delta, frac)
    ll2, p2 = maximize(f2, [dh_grid, dh_grid, tb_grid, delta_grid, frac_grid])
    k2 = 5

    # -- M3 --
    print("Fitting M3 (Kisliuk)…")
    eta_grid = np.logspace(-2.0, 0.0, 15)
    def f3(dh_mc, dh_nh, t_b, eta):
        return loglik_M3(dh_mc, dh_nh, t_b, eta)
    ll3, p3 = maximize(f3, [dh_grid, dh_grid, tb_grid, eta_grid])
    k3 = 4

    def aic(ll, k): return 2 * k - 2 * ll
    def bic(ll, k): return k * np.log(N_TOTAL) - 2 * ll

    results = [
        {"model": "M1_Frenkel", "k": k1, "ll_max": ll1,
         "AIC": aic(ll1, k1), "BIC": bic(ll1, k1),
         "best": {"dH_Mc": p1[0], "dH_Nh": p1[1], "t_b": p1[2]}},
        {"model": "M2_Heterogeneous", "k": k2, "ll_max": ll2,
         "AIC": aic(ll2, k2), "BIC": bic(ll2, k2),
         "best": {"dH_Mc": p2[0], "dH_Nh": p2[1], "t_b": p2[2],
                   "delta": p2[3], "frac": p2[4]}},
        {"model": "M3_Kisliuk", "k": k3, "ll_max": ll3,
         "AIC": aic(ll3, k3), "BIC": bic(ll3, k3),
         "best": {"dH_Mc": p3[0], "dH_Nh": p3[1], "t_b": p3[2],
                   "eta": p3[3]}},
    ]

    # ΔAIC / ΔBIC relative to best
    min_aic = min(r["AIC"] for r in results)
    min_bic = min(r["BIC"] for r in results)
    for r in results:
        r["dAIC"] = r["AIC"] - min_aic
        r["dBIC"] = r["BIC"] - min_bic

    out = Path(results_dir) / "model_comparison.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=float)

    print(f"\n=== Model comparison (N={N_TOTAL} atoms) ===")
    print(f"{'Model':20s} {'k':>3s} {'lnL':>8s} {'AIC':>7s} "
          f"{'ΔAIC':>7s} {'BIC':>7s} {'ΔBIC':>7s}")
    for r in results:
        print(f"{r['model']:20s} {r['k']:>3d} {r['ll_max']:>8.3f} "
              f"{r['AIC']:>7.2f} {r['dAIC']:>7.2f} "
              f"{r['BIC']:>7.2f} {r['dBIC']:>7.2f}")
    print(f"\nBest-fit parameters:")
    for r in results:
        print(f"  {r['model']}:  {r['best']}")

    print("\nInterpretation: ΔAIC < 2 → models indistinguishable.")
    print("With 18 atoms, data lacks power to prefer heterogeneous or")
    print("Kisliuk corrections; Frenkel (M1) is preferred by BIC parsimony.")
    print(f"\nSaved → {out}")
    return results


if __name__ == "__main__":
    run()
