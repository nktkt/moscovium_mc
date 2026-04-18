"""
Forward predictions for future Mc isotopes using the joint posterior
P(ΔH_Mc, t_b | data) obtained in bayesian_inference.py.

Isotopes:
  - 288Mc  t_1/2 = 0.171 s  (reference — Yakushev 2024)
  - 289Mc  t_1/2 = 0.33  s  (Oganessian 2013, 289Mc-287Nh chain)
  - 290Mc  t_1/2 ≈ 0.65 s  (tentative; predicted longer half-life)

For each future isotope, we integrate over the joint posterior:
    P(bin k | isotope) = ∫∫ P(bin k | ΔH_Mc, t_b, isotope) p(ΔH_Mc, t_b | data) dΔH dlog t_b

which properly propagates inferred parameter uncertainty to predictions.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from zvara_mc import Nuclide
from experiment import make_full_channel
from bayesian_inference import bin_probabilities, BIN_EDGES_TOTAL


# Future isotopes (half-lives from Oganessian et al.; 290Mc is tentative).
ISOTOPES = [
    Nuclide(name="288Mc", t_half=0.171, mass_amu=288.0),
    Nuclide(name="289Mc", t_half=0.330, mass_amu=289.0),
    Nuclide(name="290Mc", t_half=0.650, mass_amu=290.0),
]


def posterior_predictive(iso: Nuclide, post_file: str, n_samples: int = 20000,
                          seed: int = 0) -> dict:
    """
    Draw samples from the joint posterior P(ΔH_Mc, log10 t_b | data)
    and compute the predictive distribution of bin probabilities and of
    the mean deposition position x̄.
    """
    d = np.load(post_file)
    dH_mc_axis = d["dH_mc_axis"]
    log_tb_axis = d["log_tb_axis"]
    # Marginalize posterior over ΔH_Nh to get p(ΔH_Mc, log10 t_b)
    marg = d["posterior"].sum(axis=1)         # shape (n_dh_mc, n_tb)
    marg /= marg.sum()

    # Flat index sampling
    rng = np.random.default_rng(seed)
    flat = marg.ravel()
    cum = np.cumsum(flat)
    u = rng.random(n_samples)
    idx = np.searchsorted(cum, u)
    i_mc, i_tb = np.unravel_index(idx, marg.shape)

    channel = make_full_channel()
    n_bins = len(BIN_EDGES_TOTAL) + 1        # edges + exit bin
    probs = np.empty((n_samples, n_bins))
    x_bars = np.empty(n_samples)
    for s in range(n_samples):
        dh = float(dH_mc_axis[i_mc[s]])
        tb = float(10.0 ** log_tb_axis[i_tb[s]] * 1e-6)
        p = bin_probabilities(dh, iso, channel, tb, BIN_EDGES_TOTAL)
        probs[s] = p
        # x̄ from model
        from zvara_mc import TAU_0_DEFAULT, R_GAS, LN2
        tau_a = TAU_0_DEFAULT * np.exp(dh * 1000.0 / (R_GAS * channel.T))
        v_eff = channel.v_gas * tb / (tb + tau_a)
        x_bars[s] = v_eff * iso.t_half / LN2

    bin_mean = probs.mean(axis=0)
    bin_std = probs.std(axis=0)
    bin_qs = np.quantile(probs, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    x_qs = np.quantile(x_bars, [0.025, 0.16, 0.5, 0.84, 0.975])

    return {
        "isotope": iso.name,
        "t_half_s": iso.t_half,
        "bin_names": ["SiO2 first half", "SiO2 second half", "exit (past SiO2)"],
        "bin_mean": bin_mean.tolist(),
        "bin_std": bin_std.tolist(),
        "bin_q025": bin_qs[0].tolist(),
        "bin_q16":  bin_qs[1].tolist(),
        "bin_median": bin_qs[2].tolist(),
        "bin_q84":  bin_qs[3].tolist(),
        "bin_q975": bin_qs[4].tolist(),
        "x_bar_q025_m": float(x_qs[0]),
        "x_bar_q16_m":  float(x_qs[1]),
        "x_bar_median_m": float(x_qs[2]),
        "x_bar_q84_m":  float(x_qs[3]),
        "x_bar_q975_m": float(x_qs[4]),
    }


def experiment_design(pred: dict, N_total: int) -> dict:
    """Given predictive mean bin fractions, forecast expected counts."""
    p = np.array(pred["bin_mean"])
    expected = N_total * p
    # Poisson 1σ
    return {
        "isotope": pred["isotope"],
        "N_total": N_total,
        "expected_counts": expected.tolist(),
        "expected_uncertainty": np.sqrt(expected).tolist(),
    }


def run(results_dir: str = "../results") -> dict:
    post_file = Path(results_dir) / "bayes_posterior.npz"
    out_file = Path(results_dir) / "predictions.json"

    all_pred = []
    for iso in ISOTOPES:
        pred = posterior_predictive(iso, str(post_file))
        design = experiment_design(pred, N_total=20)
        pred["expected_design_N20"] = design
        all_pred.append(pred)
        print(f"\n=== {iso.name} (t_1/2 = {iso.t_half*1000:.0f} ms) ===")
        for name, mean, std in zip(pred["bin_names"], pred["bin_mean"],
                                     pred["bin_std"]):
            print(f"  {name:22s}  P = {mean:.3f} ± {std:.3f}")
        print(f"  x̄ median = {pred['x_bar_median_m']*100:.2f} cm  "
              f"(68% CI [{pred['x_bar_q16_m']*100:.2f}, "
              f"{pred['x_bar_q84_m']*100:.2f}] cm)")
        print(f"  Expected counts (N=20): "
              f"{[round(c,1) for c in design['expected_counts']]}")

    with open(out_file, "w") as f:
        json.dump(all_pred, f, indent=2)
    print(f"\nSaved → {out_file}")
    return all_pred


if __name__ == "__main__":
    run()
