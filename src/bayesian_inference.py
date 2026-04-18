"""
Bayesian joint inference for -ΔH_ads(Mc), -ΔH_ads(Nh), and effective t_b.

Key scientific upgrade: all three parameters are inferred jointly from the
combined Mc+Nh count data, rather than calibrating t_b from Nh and then
fitting ΔH — which is circular. This produces a self-consistent posterior
that propagates transport-time uncertainty into the adsorption enthalpy.

Model:
  For each nuclide, the analytic 2-state exponential deposition model gives
  mean deposition position x̄(ΔH, t_b). Given channel length L and bin
  boundaries, the fraction in each bin is obtained from the CDF
    F(x) = 1 - exp(-x/x̄)
  which yields multinomial probabilities (including "exit" bin).
  The joint log-likelihood is the sum of Mc and Nh multinomial log-PMFs.

Priors:
  - ΔH_Mc ~ Uniform(20, 100) kJ/mol  (covers all theoretical predictions)
  - ΔH_Nh ~ Uniform(20, 120) kJ/mol
  - log10(t_b / 1 μs) ~ Normal(μ=1.3, σ=0.6)  — weakly informative,
    centered on ~20 μs (diffusion-limited at 1 atm, He/Ar) with enough
    width to cover kinetic (3 μs) through strong-diffusion regimes.

Inference:
  3D grid evaluation (dense, deterministic, robust for low-D problems).
  Marginal posteriors and credible intervals computed by integration.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from zvara_mc import GasChannel, Nuclide, TAU_0_DEFAULT, R_GAS, LN2
from experiment import (
    make_minicompact, make_full_channel,
    MC288, NH284,
    MINICOMPACT_LENGTH, COMPACT_LENGTH, TOTAL_LENGTH,
    N_MC_OBSERVED, N_NH_OBSERVED,
)


# ------------------------------------------------------------------
# Forward model: deposition bin probabilities
# ------------------------------------------------------------------
def bin_probabilities(dH_kJ: float,
                      nuclide: Nuclide,
                      channel: GasChannel,
                      t_b: float,
                      bin_edges: list[float],
                      tau_0: float = TAU_0_DEFAULT) -> np.ndarray:
    """
    Return normalized probabilities for an atom to decay in each spatial bin.

    bin_edges: list of axial boundaries [x0, x1, ..., xN]. The last bin
    ("exited / lost") is appended implicitly for atoms that reach x > xN.

    Returns array of length len(bin_edges) (= N_bins + 1 including exit).
    """
    tau_a = tau_0 * np.exp(dH_kJ * 1000.0 / (R_GAS * channel.T))
    f_gas = t_b / (t_b + tau_a)
    v_eff = channel.v_gas * f_gas
    x_bar = v_eff * nuclide.t_half / LN2
    if x_bar <= 0:
        return np.zeros(len(bin_edges))
    # CDF of exponential: F(x) = 1 - exp(-x/x_bar)
    F = 1.0 - np.exp(-np.asarray(bin_edges) / x_bar)
    # Probability inside each bin: differences of CDF with 0 at the start
    F_full = np.concatenate(([0.0], F))
    probs = np.diff(F_full)             # len = N_edges (N_bins without exit)
    p_exit = 1.0 - F[-1]                # atoms decaying beyond last edge
    return np.concatenate((probs, [p_exit]))


def multinomial_loglik(counts: np.ndarray, probs: np.ndarray,
                        floor: float = 1e-15) -> float:
    """Log-likelihood of multinomial counts under probs (up to const)."""
    p = np.clip(probs, floor, 1.0)
    return float(np.sum(counts * np.log(p)))


# ------------------------------------------------------------------
# Binning choice (matches Yakushev 2024 detector layout)
# ------------------------------------------------------------------
#   Bin 0: first half of SiO₂  [0,    L/2)              (L = 15.5 cm)
#   Bin 1: second half of SiO₂ [L/2,  L)
#   Bin 2: reached Au / exited past miniCOMPACT
L_SIO2 = MINICOMPACT_LENGTH             # 0.155 m
BIN_EDGES_TOTAL = [L_SIO2 / 2.0, L_SIO2]  # 2 edges → 3 bins (last = exit)

# Counts as extracted from paper text (Yakushev 2024):
#   "All four 288Mc ... in the first half of the SiO2-covered miniCOMPACT"
#   "about 85% of 14 = 12 Nh in first half; 1 in second half; 1 in first cm Au"
MC_COUNTS = np.array([4, 0, 0])
NH_COUNTS = np.array([12, 1, 1])


# ------------------------------------------------------------------
# Log-posterior evaluation
# ------------------------------------------------------------------
def log_prior(dH_mc: float, dH_nh: float, log10_tb_us: float) -> float:
    if not (20.0 <= dH_mc <= 100.0):  return -np.inf
    if not (20.0 <= dH_nh <= 120.0):  return -np.inf
    # Gaussian on log10(t_b/μs): μ=1.3 (~20 μs), σ=0.6
    return -0.5 * ((log10_tb_us - 1.3) / 0.6) ** 2


def log_likelihood(dH_mc: float, dH_nh: float, t_b: float,
                    channel: GasChannel) -> float:
    p_mc = bin_probabilities(dH_mc, MC288, channel, t_b, BIN_EDGES_TOTAL)
    p_nh = bin_probabilities(dH_nh, NH284, channel, t_b, BIN_EDGES_TOTAL)
    return multinomial_loglik(MC_COUNTS, p_mc) + \
           multinomial_loglik(NH_COUNTS, p_nh)


# ------------------------------------------------------------------
# 3-D grid posterior
# ------------------------------------------------------------------
def grid_posterior(n_dh: int = 81, n_tb: int = 41, verbose: bool = True):
    """
    Dense 3-D grid: (dH_Mc) × (dH_Nh) × (log10 t_b).
    Returns axes + log-posterior cube.
    """
    channel = make_full_channel()

    dH_mc_axis = np.linspace(20.0, 100.0, n_dh)
    dH_nh_axis = np.linspace(20.0, 120.0, n_dh)
    log_tb_axis = np.linspace(0.0, 2.6, n_tb)        # t_b 1 μs → ~400 μs

    logp = np.empty((n_dh, n_dh, n_tb))
    for i, dh_mc in enumerate(dH_mc_axis):
        for j, dh_nh in enumerate(dH_nh_axis):
            for k, lt in enumerate(log_tb_axis):
                tb = 10.0 ** lt * 1e-6
                logp[i, j, k] = (log_prior(dh_mc, dh_nh, lt) +
                                  log_likelihood(dh_mc, dh_nh, tb, channel))
        if verbose and (i + 1) % 10 == 0:
            print(f"  grid row {i+1}/{n_dh}")
    return dH_mc_axis, dH_nh_axis, log_tb_axis, logp


def normalize_posterior(logp: np.ndarray) -> np.ndarray:
    """Subtract max, exponentiate, normalize to unit sum."""
    m = np.nanmax(logp)
    p = np.exp(logp - m)
    p[~np.isfinite(p)] = 0.0
    s = p.sum()
    return p / s if s > 0 else p


def credible_interval(axis: np.ndarray, marg: np.ndarray, level: float = 0.68):
    """Highest-density interval at the requested credibility level."""
    order = np.argsort(marg)[::-1]
    cum = np.cumsum(marg[order])
    mask = cum <= level * marg.sum()
    if not mask.any():
        mask[0] = True
    idx = np.sort(order[mask])
    return float(axis[idx[0]]), float(axis[idx[-1]])


def summarize_marginal(axis: np.ndarray, marg: np.ndarray) -> dict:
    m = marg / marg.sum()
    mean = float(np.sum(axis * m))
    var = float(np.sum((axis - mean) ** 2 * m))
    mode = float(axis[np.argmax(m)])
    ci68 = credible_interval(axis, m, 0.68)
    ci95 = credible_interval(axis, m, 0.95)
    return {
        "mean": mean,
        "std": float(np.sqrt(var)),
        "mode": mode,
        "ci68_low": ci68[0], "ci68_high": ci68[1],
        "ci95_low": ci95[0], "ci95_high": ci95[1],
    }


# ------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------
def run(save_dir: str = "../results") -> dict:
    print("=== Bayesian joint inference (Mc + Nh, 3-D grid) ===")
    dH_mc_axis, dH_nh_axis, log_tb_axis, logp = grid_posterior()
    post = normalize_posterior(logp)

    # Marginal distributions
    marg_mc = post.sum(axis=(1, 2))
    marg_nh = post.sum(axis=(0, 2))
    marg_tb = post.sum(axis=(0, 1))

    # 2-D joint for corner plot
    joint_mc_nh = post.sum(axis=2)
    joint_mc_tb = post.sum(axis=1)
    joint_nh_tb = post.sum(axis=0)

    summary = {
        "dH_Mc_kJ": summarize_marginal(dH_mc_axis, marg_mc),
        "dH_Nh_kJ": summarize_marginal(dH_nh_axis, marg_nh),
        "log10_tb_us": summarize_marginal(log_tb_axis, marg_tb),
        "paper_dH_Mc": 54.0,
        "paper_dH_Nh": 58.0,
        "N_Mc": int(MC_COUNTS.sum()),
        "N_Nh": int(NH_COUNTS.sum()),
        "counts_Mc_by_bin": MC_COUNTS.tolist(),
        "counts_Nh_by_bin": NH_COUNTS.tolist(),
        "bins": "[0,L/2) [L/2,L) exit ; L=0.155m (miniCOMPACT SiO2)",
    }

    # Persist grid + marginals
    out = Path(save_dir)
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / "bayes_posterior.npz",
             dH_mc_axis=dH_mc_axis,
             dH_nh_axis=dH_nh_axis,
             log_tb_axis=log_tb_axis,
             posterior=post,
             marg_mc=marg_mc,
             marg_nh=marg_nh,
             marg_tb=marg_tb,
             joint_mc_nh=joint_mc_nh,
             joint_mc_tb=joint_mc_tb,
             joint_nh_tb=joint_nh_tb,
             mc_counts=MC_COUNTS,
             nh_counts=NH_COUNTS)
    with open(out / "bayes_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    def fmt(d):
        return (f"mean={d['mean']:.2f}  mode={d['mode']:.2f}  "
                f"68%CI=[{d['ci68_low']:.2f},{d['ci68_high']:.2f}]  "
                f"95%CI=[{d['ci95_low']:.2f},{d['ci95_high']:.2f}]")
    print(f"\n-ΔH_ads(Mc)  [kJ/mol] : {fmt(summary['dH_Mc_kJ'])}")
    print(f"-ΔH_ads(Nh)  [kJ/mol] : {fmt(summary['dH_Nh_kJ'])}")
    print(f"log10(t_b/μs)         : {fmt(summary['log10_tb_us'])}")
    print(f"\nPaper Mc: 54 +11/-5 kJ/mol   Paper Nh: 58 +8/-3 kJ/mol")
    print(f"Saved posterior → {out/'bayes_posterior.npz'}")
    print(f"Saved summary   → {out/'bayes_summary.json'}")
    return summary


if __name__ == "__main__":
    run()
