"""
Publication-quality figures summarising the Bayesian reanalysis of the
Yakushev 2024 ²⁸⁸Mc / ²⁸⁴Nh adsorption measurement.
"""

from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


RES = Path("../results")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                      "figure.dpi": 140})


# ==================================================================
# Figure 1 — corner plot of joint posterior
# ==================================================================
def fig_corner():
    d = np.load(RES / "bayes_posterior.npz")
    dH_mc = d["dH_mc_axis"]; dH_nh = d["dH_nh_axis"]; lt = d["log_tb_axis"]
    post = d["posterior"]
    marg_mc = post.sum(axis=(1, 2)); marg_mc /= marg_mc.sum()
    marg_nh = post.sum(axis=(0, 2)); marg_nh /= marg_nh.sum()
    marg_tb = post.sum(axis=(0, 1)); marg_tb /= marg_tb.sum()
    j_mcnh = post.sum(axis=2)
    j_mctb = post.sum(axis=1)
    j_nhtb = post.sum(axis=0)

    fig, axes = plt.subplots(3, 3, figsize=(8.5, 8.5))

    # Diagonal: marginals
    axes[0, 0].plot(dH_mc, marg_mc, 'C0')
    axes[0, 0].axvline(54.0, ls='--', c='k', lw=1, label='Paper 54')
    axes[0, 0].set_xlabel("-ΔH_ads(Mc) [kJ/mol]")
    axes[0, 0].set_ylabel("p")
    axes[0, 0].legend(fontsize=7)

    axes[1, 1].plot(dH_nh, marg_nh, 'C1')
    axes[1, 1].axvline(58.0, ls='--', c='k', lw=1, label='Paper 58')
    axes[1, 1].set_xlabel("-ΔH_ads(Nh) [kJ/mol]")
    axes[1, 1].legend(fontsize=7)

    axes[2, 2].plot(lt, marg_tb, 'C2')
    axes[2, 2].axvline(np.log10(20.0), ls='--', c='k', lw=1, label='20 μs prior')
    axes[2, 2].set_xlabel("log₁₀(t_b / μs)")
    axes[2, 2].legend(fontsize=7)

    # Off-diagonals: joint contours
    axes[1, 0].imshow(j_mcnh.T, origin='lower', aspect='auto',
                       extent=[dH_mc[0], dH_mc[-1], dH_nh[0], dH_nh[-1]],
                       cmap='viridis')
    axes[1, 0].axvline(54, ls='--', c='w', lw=0.8)
    axes[1, 0].axhline(58, ls='--', c='w', lw=0.8)
    axes[1, 0].set_xlabel("-ΔH_ads(Mc)")
    axes[1, 0].set_ylabel("-ΔH_ads(Nh)")

    axes[2, 0].imshow(j_mctb.T, origin='lower', aspect='auto',
                       extent=[dH_mc[0], dH_mc[-1], lt[0], lt[-1]],
                       cmap='viridis')
    axes[2, 0].set_xlabel("-ΔH_ads(Mc)")
    axes[2, 0].set_ylabel("log₁₀(t_b / μs)")

    axes[2, 1].imshow(j_nhtb.T, origin='lower', aspect='auto',
                       extent=[dH_nh[0], dH_nh[-1], lt[0], lt[-1]],
                       cmap='viridis')
    axes[2, 1].set_xlabel("-ΔH_ads(Nh)")
    axes[2, 1].set_ylabel("log₁₀(t_b / μs)")

    # Blank upper triangle
    for a in (axes[0, 1], axes[0, 2], axes[1, 2]):
        a.axis("off")

    fig.suptitle("Joint posterior of adsorption enthalpies and transport time\n"
                  "(Mc: 4 atoms, Nh: 14 atoms; Yakushev 2024 reanalysis)")
    fig.tight_layout()
    fig.savefig(RES / "fig1_corner.png")
    plt.close(fig)


# ==================================================================
# Figure 2 — predictions for 288/289/290 Mc
# ==================================================================
def fig_predictions():
    preds = json.load(open(RES / "predictions.json"))
    bins = preds[0]["bin_names"]
    n = len(bins); x = np.arange(n)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, p in enumerate(preds):
        m = np.array(p["bin_mean"])
        lo = m - np.array(p["bin_q16"])
        hi = np.array(p["bin_q84"]) - m
        ax.errorbar(x + (i - 1) * 0.22, m, yerr=[lo, hi], fmt='o',
                    capsize=3, label=f"{p['isotope']} (t½={p['t_half_s']*1000:.0f} ms)")
    ax.set_xticks(x); ax.set_xticklabels(bins, rotation=15)
    ax.set_ylabel("Predicted deposition fraction")
    ax.set_title("Posterior-predictive deposition for Mc isotopes")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "fig2_predictions.png")
    plt.close(fig)


# ==================================================================
# Figure 3 — Fisher / CRLB scaling
# ==================================================================
def fig_fisher():
    fd = json.load(open(RES / "fisher.json"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

    # (a) σ vs N
    ax = axes[0]
    N = fd["Mc_vs_N"]["N"]; s_mc = fd["Mc_vs_N"]["sigma_dH_kJ"]
    s_nh = fd["Nh_vs_N"]["sigma_dH_kJ"]
    ax.loglog(N, s_mc, 'o-', label="Mc")
    ax.loglog(N, s_nh, 's-', label="Nh")
    ax.axhline(2.0, ls=':', c='gray'); ax.axhline(1.0, ls=':', c='gray')
    ax.set_xlabel("N atoms"); ax.set_ylabel("σ(ΔH) [kJ/mol] (CRLB)")
    ax.set_title("Statistical precision vs. atom count"); ax.grid(alpha=0.3)
    ax.legend()

    # (b) σ vs T
    ax = axes[1]
    T = [r["T_K"] for r in fd["Mc_vs_T"]]
    s = [r["sigma_dH_N14"] for r in fd["Mc_vs_T"]]
    ax.semilogy(T, s, 'o-', label='Mc N=14')
    T = [r["T_K"] for r in fd["Nh_vs_T"]]
    s = [r["sigma_dH_N14"] for r in fd["Nh_vs_T"]]
    ax.semilogy(T, s, 's-', label='Nh N=14')
    ax.set_xlabel("T [K]"); ax.set_ylabel("σ(ΔH) [kJ/mol]")
    ax.set_title("Optimal wall temperature"); ax.grid(alpha=0.3); ax.legend()

    # (c) σ vs binning
    ax = axes[2]
    nb = [r["n_bins"] for r in fd["Mc_vs_binning"]]
    s = [r["sigma_dH_N14"] for r in fd["Mc_vs_binning"]]
    ax.semilogx(nb, s, 'o-'); ax.axvline(3, ls='--', c='r', lw=1,
                                           label='current (3 bins)')
    ax.set_xlabel("Number of spatial bins")
    ax.set_ylabel("σ(ΔH) [kJ/mol] (Mc, N=14)")
    ax.set_title("Detector granularity"); ax.grid(alpha=0.3); ax.legend()

    fig.suptitle("Fisher-information / Cramér-Rao bound on ΔH precision",
                  y=1.02)
    fig.tight_layout()
    fig.savefig(RES / "fig3_fisher.png", bbox_inches='tight')
    plt.close(fig)


# ==================================================================
# Figure 4 — systematic budget + model comparison
# ==================================================================
def fig_budget_and_models():
    sy = json.load(open(RES / "systematics.json"))
    mc = json.load(open(RES / "model_comparison.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # (a) stacked bar: systematic + statistical contributions
    ax = axes[0]
    keys = list(sy["contributions_kJ"].keys())
    vals = [sy["contributions_kJ"][k] for k in keys]
    labels = keys + ["stat(N=4)"]
    vals_all = vals + [sy["stat_CRLB_N4_kJ"]]
    colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
    ax.bar(labels, vals_all, color=colors)
    ax.axhline(sy["total_kJ"], color='k', ls='--', lw=1,
                label=f"Quadrature sum = {sy['total_kJ']:.2f}")
    ax.set_ylabel("Contribution to σ(ΔH_Mc) [kJ/mol]")
    ax.set_title("Error budget at ΔH_Mc = 54 kJ/mol")
    ax.legend(); ax.grid(alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')

    # (b) model comparison (AIC bars)
    ax = axes[1]
    mods = [r["model"] for r in mc]
    daic = [r["dAIC"] for r in mc]
    dbic = [r["dBIC"] for r in mc]
    x = np.arange(len(mods))
    ax.bar(x - 0.2, daic, 0.4, label="ΔAIC", color='C0')
    ax.bar(x + 0.2, dbic, 0.4, label="ΔBIC", color='C1')
    ax.axhline(2, ls=':', c='gray'); ax.axhline(6, ls=':', c='gray')
    ax.set_xticks(x); ax.set_xticklabels([m.split('_')[0] for m in mods])
    ax.set_ylabel("Information criterion (ref = best)")
    ax.set_title("Model comparison (N=18 atoms)")
    ax.legend(); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RES / "fig4_budget_models.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_corner(); print("fig1_corner.png")
    fig_predictions(); print("fig2_predictions.png")
    fig_fisher(); print("fig3_fisher.png")
    fig_budget_and_models(); print("fig4_budget_models.png")
    print("\nAll figures saved to", RES.resolve())
