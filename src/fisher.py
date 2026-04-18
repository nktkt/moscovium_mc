"""
Fisher information and Cramér-Rao lower bound on σ(-ΔH_ads) for a
multinomial gas-adsorption experiment.

For multinomial outcome with N trials and bin probabilities p_k(θ),
the Fisher information on scalar parameter θ is
    I(θ) = N · Σ_k (1/p_k) · (∂p_k/∂θ)²

CRLB: σ(θ) ≥ 1/√I(θ) (for unbiased estimators).

We compute σ(ΔH) versus:
  (a) number of atoms N,
  (b) temperature T,
  (c) binning granularity (number of spatial bins).

Result: the minimum σ achievable by the existing detector, and the
optimal (T, n_bins, N) setting to tighten future measurements.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from zvara_mc import GasChannel, Nuclide, R_GAS, LN2, TAU_0_DEFAULT
from experiment import (make_full_channel, MC288, NH284,
                        MINICOMPACT_LENGTH, COMPACT_LENGTH)
from bayesian_inference import bin_probabilities


def fisher_information(dH0: float, nuclide: Nuclide, channel: GasChannel,
                        t_b: float, bin_edges: list[float],
                        dh_step: float = 0.1) -> float:
    """Numerical Fisher info I(ΔH) per atom via central differences on p_k."""
    p_plus = bin_probabilities(dH0 + dh_step, nuclide, channel, t_b, bin_edges)
    p_minus = bin_probabilities(dH0 - dh_step, nuclide, channel, t_b, bin_edges)
    p0 = bin_probabilities(dH0, nuclide, channel, t_b, bin_edges)
    dp = (p_plus - p_minus) / (2.0 * dh_step)
    mask = p0 > 1e-15
    I_per_atom = np.sum(dp[mask] ** 2 / p0[mask])
    return float(I_per_atom)


def crlb(I_per_atom: float, N: int) -> float:
    if I_per_atom <= 0 or N <= 0:
        return float("inf")
    return 1.0 / np.sqrt(I_per_atom * N)


# ------------------------------------------------------------------
# Scans
# ------------------------------------------------------------------
def scan_vs_N(dH0: float, nuclide: Nuclide, bin_edges, T: float = 300.0):
    chan = make_full_channel(); chan.T = T
    I = fisher_information(dH0, nuclide, chan, t_b=20e-6, bin_edges=bin_edges)
    Ns = np.array([4, 10, 20, 50, 100, 200, 500, 1000])
    sig = np.array([crlb(I, int(n)) for n in Ns])
    return {"N": Ns.tolist(),
            "sigma_dH_kJ": sig.tolist(),
            "I_per_atom": I}


def scan_vs_T(dH0: float, nuclide: Nuclide, bin_edges,
              T_values=(200, 250, 300, 350, 400, 500, 600, 800)):
    results = []
    for T in T_values:
        chan = make_full_channel(); chan.T = T
        I = fisher_information(dH0, nuclide, chan, t_b=20e-6,
                                bin_edges=bin_edges)
        sig_N14 = crlb(I, 14)
        results.append({"T_K": T, "I_per_atom": I,
                         "sigma_dH_N14": sig_N14})
    return results


def scan_vs_binning(dH0: float, nuclide: Nuclide, L_total: float,
                     n_bins_values=(2, 3, 4, 8, 16, 32, 64)):
    chan = make_full_channel()
    results = []
    for n in n_bins_values:
        edges = list(np.linspace(L_total / n, L_total, n))
        I = fisher_information(dH0, nuclide, chan, t_b=20e-6, bin_edges=edges)
        sig = crlb(I, 14)
        results.append({"n_bins": int(n), "I_per_atom": I,
                         "sigma_dH_N14": sig})
    return results


def run(results_dir: str = "../results") -> dict:
    bin_edges = [0.16, 0.32, 0.96]                 # as in bayesian_inference
    L_total = 0.96

    out = {"bin_edges_m": bin_edges}

    # Mc at paper value
    out["Mc_vs_N"] = scan_vs_N(54.0, MC288, bin_edges)
    out["Mc_vs_T"] = scan_vs_T(54.0, MC288, bin_edges)
    out["Mc_vs_binning"] = scan_vs_binning(54.0, MC288, L_total)

    # Nh at paper value
    out["Nh_vs_N"] = scan_vs_N(58.0, NH284, bin_edges)
    out["Nh_vs_T"] = scan_vs_T(58.0, NH284, bin_edges)

    # Minimum atoms to reach σ(ΔH) = 2 kJ/mol for Mc
    I = out["Mc_vs_N"]["I_per_atom"]
    out["N_for_sigma2"] = int(np.ceil(1.0 / (I * 4.0))) if I > 0 else None
    out["N_for_sigma1"] = int(np.ceil(1.0 / (I * 1.0))) if I > 0 else None

    # Save + print
    path = Path(results_dir) / "fisher.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print("=== Fisher information / CRLB ===")
    print(f"\nMc (ΔH=54 kJ/mol):  I_per_atom = {out['Mc_vs_N']['I_per_atom']:.4f} (kJ/mol)⁻²")
    print("Atoms N → σ(ΔH) kJ/mol (CRLB):")
    for n, s in zip(out["Mc_vs_N"]["N"], out["Mc_vs_N"]["sigma_dH_kJ"]):
        print(f"  N={n:5d} → σ = {s:6.2f}")
    print(f"To reach σ = 2 kJ/mol: need N ≈ {out['N_for_sigma2']} atoms")
    print(f"To reach σ = 1 kJ/mol: need N ≈ {out['N_for_sigma1']} atoms")

    print("\nTemperature scan (Mc, N=14):")
    for r in out["Mc_vs_T"]:
        print(f"  T = {r['T_K']:4d} K  σ(ΔH) = {r['sigma_dH_N14']:.2f} kJ/mol")

    print("\nBinning granularity scan (Mc, N=14):")
    for r in out["Mc_vs_binning"]:
        print(f"  n_bins = {r['n_bins']:3d}  σ(ΔH) = {r['sigma_dH_N14']:.2f} kJ/mol")

    print("\nNh scan vs T (N=14):")
    for r in out["Nh_vs_T"]:
        print(f"  T = {r['T_K']:4d} K  σ(ΔH) = {r['sigma_dH_N14']:.2f} kJ/mol")

    print(f"\nSaved → {path}")
    return out


if __name__ == "__main__":
    run()
