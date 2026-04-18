"""
Publication-quality figures for the ADA reanalysis paper.

Generates:
  fig_paper_1_transport.png  — Chapman-Enskog D, Pe, σ_x in the
                                 miniCOMPACT geometry
  fig_paper_2_kernels.png     — Deposition PDFs: Zvára vs ADA, for
                                 ΔH in {40, 50, 54, 58, 65} kJ/mol
  fig_paper_3_posteriors.png  — ADA vs Zvára posteriors on (ΔH_Mc,
                                 ΔH_Nh, log₁₀ t_b)
  fig_paper_4_predictions.png — Predicted deposition profiles for
                                 ²⁸⁸/²⁸⁹/²⁹⁰Mc, with data overlaid
  fig_paper_5_errorbudget.png — Stacked systematic + stat budget, CRLB
                                 scaling, beam-time curve
"""

from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from transport import report as transport_report, chapman_enskog_D, LJ
from ada_model import ada_profile, zvara_bin_probabilities, v_eff_zvara
from experiment import MC288, NH284


RES = Path("../results")
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 9, "figure.dpi": 150,
    "font.family": "DejaVu Sans",
})


# ------------------------------------------------------------------
def fig1_transport():
    """Chapman-Enskog D vs. temperature, Pe diagram, σ_x growth."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    # (a) D vs T for Mc, Nh, Bi in He/Ar
    T_axis = np.linspace(200, 600, 40)
    ax = axes[0]
    for sp, color in (("Mc", "C0"), ("Nh", "C1"), ("Bi", "C2")):
        Ds = []
        for T in T_axis:
            d_he = chapman_enskog_D(
                {"Mc": 288, "Nh": 284, "Bi": 212}[sp], 4.003,
                LJ[sp]["sigma"], LJ["He"]["sigma"],
                LJ[sp]["epsilon"], LJ["He"]["epsilon"], T)["D_m2_s"]
            d_ar = chapman_enskog_D(
                {"Mc": 288, "Nh": 284, "Bi": 212}[sp], 39.948,
                LJ[sp]["sigma"], LJ["Ar"]["sigma"],
                LJ[sp]["epsilon"], LJ["Ar"]["epsilon"], T)["D_m2_s"]
            Ds.append(2.0 / (1.0 / d_he + 1.0 / d_ar))   # Blanc 50/50
        ax.plot(T_axis, np.array(Ds) * 1e4, color=color, label=sp)
    ax.set_xlabel("T [K]")
    ax.set_ylabel("D_mix [cm²/s]")
    ax.set_title("(a) Chapman–Enskog diffusion in 50/50 He/Ar")
    ax.axvline(300, ls=':', c='k', alpha=0.5)
    ax.legend(); ax.grid(alpha=0.3)

    # (b) Pe vs flow rate (at 300 K)
    ax = axes[1]
    Q_axis = np.linspace(0.3, 3.0, 40)   # L/min
    for sp, color in (("Mc", "C0"), ("Nh", "C1")):
        tr = transport_report(sp)
        D = tr["D_mix_m2_s"]
        Pe_axis = Q_axis * 1e-3 / 60.0 / (0.8e-3 * 0.01) * 0.8e-3 / D
        ax.plot(Q_axis, Pe_axis, color=color, label=sp)
    ax.axhline(1, ls=':', c='k', label='diffusion-dominated')
    ax.axvline(2.9, ls=':', c='r', label='COMPACT op (2.9 L/min)')
    ax.set_xlabel("Flow rate [L/min]")
    ax.set_ylabel("Péclet number Pe = v·d/D")
    ax.set_title("(b) Péclet regime")
    ax.grid(alpha=0.3); ax.legend()

    # (c) σ_x(t) growth and D_eff comparison
    ax = axes[2]
    tr = transport_report("Mc")
    t_axis = np.linspace(0, 0.5, 200)
    sigma_taylor = np.sqrt(2 * tr["D_eff_m2_s"] * t_axis) * 100
    sigma_mol = np.sqrt(2 * tr["D_mix_m2_s"] * t_axis) * 100
    ax.plot(t_axis * 1000, sigma_taylor, 'C0', label='Taylor–Aris D_eff')
    ax.plot(t_axis * 1000, sigma_mol, 'C1--', label='Molecular D_gas')
    ax.axvline(171, ls=':', c='k', label='²⁸⁸Mc t½')
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Axial spread σ_x [cm]")
    ax.set_title("(c) Axial dispersion growth")
    ax.grid(alpha=0.3); ax.legend()

    fig.tight_layout()
    fig.savefig(RES / "fig_paper_1_transport.png", bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------
def fig2_kernels():
    """Zvára vs ADA deposition PDFs at various ΔH."""
    tr = transport_report("Mc")
    x = np.linspace(0.001, 0.30, 500)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    dh_list = [40, 48, 54, 58, 62]
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(dh_list)))
    t_b = 20e-6
    for dh, c in zip(dh_list, colors):
        # ADA
        f_ada = ada_profile(dh, MC288.t_half, tr["v_gas_m_s"], t_b,
                             tr["D_eff_m2_s"], tr["T_K"], x)
        # Zvára
        v_eff = v_eff_zvara(dh, tr["v_gas_m_s"], t_b, tr["T_K"])
        x_bar = v_eff * MC288.t_half / np.log(2)
        f_zv = np.exp(-x / x_bar) / x_bar if x_bar > 0 else np.zeros_like(x)
        ax.plot(x * 100, f_zv, '--', color=c, alpha=0.6,
                label=f"Zvára ΔH={dh}")
        ax.plot(x * 100, f_ada, '-', color=c, lw=2,
                label=f"ADA   ΔH={dh}")

    # Bin separators at L/2 = 7.75 cm and L = 15.5 cm
    for xe in [7.75, 15.5]:
        ax.axvline(xe, color='gray', ls=':', alpha=0.5)
    ax.set_xlabel("Axial position [cm]")
    ax.set_ylabel("Deposition PDF f(x)")
    ax.set_title("²⁸⁸Mc deposition PDF: pure Zvára vs ADA "
                  "(two-state Taylor-Aris)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 30); ax.set_yscale("log"); ax.set_ylim(1e-3, 1e3)

    fig.tight_layout()
    fig.savefig(RES / "fig_paper_2_kernels.png", bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------
def fig3_posteriors():
    """ADA vs Zvára marginal posteriors."""
    zv = np.load(RES / "bayes_posterior.npz")
    ad = np.load(RES / "ada_posterior.npz")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    # Mc
    ax = axes[0]
    p_zv = zv["marg_mc"] / zv["marg_mc"].sum()
    p_ad = ad["marg_mc"] / ad["marg_mc"].sum()
    ax.plot(zv["dH_mc_axis"], p_zv, 'C0-', lw=2, label='Zvára')
    ax.plot(ad["dH_mc"], p_ad, 'C3--', lw=2, label='ADA')
    ax.axvline(54, c='k', ls=':', label='paper value')
    ax.fill_betweenx([0, max(p_zv.max(), p_ad.max())*1.1], 49, 65,
                       color='yellow', alpha=0.2, label='paper 68% CI')
    ax.set_xlabel("-ΔH_ads(²⁸⁸Mc) [kJ/mol]")
    ax.set_ylabel("posterior density")
    ax.set_title("(a) ²⁸⁸Mc marginal")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Nh
    ax = axes[1]
    p_zv = zv["marg_nh"] / zv["marg_nh"].sum()
    p_ad = ad["marg_nh"] / ad["marg_nh"].sum()
    ax.plot(zv["dH_nh_axis"], p_zv, 'C0-', lw=2, label='Zvára')
    ax.plot(ad["dH_nh"], p_ad, 'C3--', lw=2, label='ADA')
    ax.axvline(58, c='k', ls=':')
    ax.fill_betweenx([0, max(p_zv.max(), p_ad.max())*1.1], 55, 66,
                       color='yellow', alpha=0.2)
    ax.set_xlabel("-ΔH_ads(²⁸⁴Nh) [kJ/mol]")
    ax.set_title("(b) ²⁸⁴Nh marginal")
    ax.grid(alpha=0.3)

    # t_b
    ax = axes[2]
    p_zv = zv["marg_tb"] / zv["marg_tb"].sum()
    p_ad = ad["marg_tb"] / ad["marg_tb"].sum()
    ax.plot(zv["log_tb_axis"], p_zv, 'C0-', lw=2, label='Zvára')
    ax.plot(ad["log_tb"], p_ad, 'C3--', lw=2, label='ADA')
    ax.axvline(np.log10(3), c='gray', ls=':', label='kinetic (3μs)')
    ax.axvline(np.log10(20), c='k', ls=':', label='prior centre')
    ax.set_xlabel("log₁₀(t_b / μs)")
    ax.set_title("(c) effective transport time")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("Joint posterior: ADA vs pure-Zvára forward models",
                  y=1.02)
    fig.tight_layout()
    fig.savefig(RES / "fig_paper_3_posteriors.png", bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------
def fig4_predictions():
    """Forecast deposition profiles for ²⁸⁸/²⁸⁹/²⁹⁰Mc."""
    preds = json.load(open(RES / "predictions.json"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = preds[0]["bin_names"]
    x = np.arange(len(bins))
    width = 0.25
    for i, p in enumerate(preds):
        m = np.array(p["bin_mean"])
        lo = np.clip(m - np.array(p["bin_q16"]), 0, None)
        hi = np.clip(np.array(p["bin_q84"]) - m, 0, None)
        ax.bar(x + (i - 1) * width, m, width,
                yerr=[lo, hi], capsize=3, alpha=0.85,
                label=f"{p['isotope']} (t½={p['t_half_s']*1000:.0f} ms)")
    ax.set_xticks(x); ax.set_xticklabels(bins, rotation=15)
    ax.set_ylabel("Predicted deposition fraction")
    ax.set_title("Posterior-predictive deposition: ²⁸⁸→²⁸⁹→²⁹⁰Mc")
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(RES / "fig_paper_4_predictions.png", bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------
def fig5_errorbudget():
    """Stacked error budget + Fisher scaling + beam-time curve."""
    sy = json.load(open(RES / "systematics.json"))
    fd = json.load(open(RES / "fisher.json"))
    bt = json.load(open(RES / "beamtime.json"))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    # (a) Error budget
    ax = axes[0]
    labels = list(sy["contributions_kJ"].keys()) + ["stat(N=4)"]
    vals = list(sy["contributions_kJ"].values()) + [sy["stat_CRLB_N4_kJ"]]
    colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
    ax.bar(labels, vals, color=colors)
    ax.axhline(sy["total_kJ"], c='k', ls='--',
                label=f"Total = {sy['total_kJ']:.2f}")
    ax.axhspan(5, 11, alpha=0.15, color='red',
                label=f"Paper: +11/−5 (asymm)")
    ax.set_ylabel("σ(-ΔH_Mc) [kJ/mol]")
    ax.set_title("(a) Error budget at ΔH_Mc = 54")
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) Fisher/CRLB scaling with N
    ax = axes[1]
    N = fd["Mc_vs_N"]["N"]; s = fd["Mc_vs_N"]["sigma_dH_kJ"]
    ax.loglog(N, s, 'o-', label='Mc CRLB (3 bins)')
    # 8-bin improvement
    s_8 = np.array(s) * (0.72 / 1.39)  # ratio from fisher binning scan
    ax.loglog(N, s_8, 's-', label='Mc CRLB (8 bins)')
    ax.axhline(2, c='gray', ls=':'); ax.axhline(1, c='gray', ls=':')
    ax.axvline(4, c='r', ls=':', label='current (N=4)')
    ax.set_xlabel("N atoms")
    ax.set_ylabel("σ(ΔH) [kJ/mol] (CRLB)")
    ax.set_title("(b) Statistical precision vs atoms")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (c) Beam-time curve
    ax = axes[2]
    sigmas = [4, 2, 1, 0.5]
    for sigma in sigmas:
        N_3bin = bt["requirement_3bin_array"][f"sigma_{sigma:.1f}"]["N_atoms"]
        I_axis = np.linspace(0.2, 5.0, 40)
        days = []
        for I in I_axis:
            rate = bt["atoms_per_day_goal_1.0pmuA"] * I / 1.0
            days.append(N_3bin / rate if rate > 0 else np.inf)
        ax.plot(I_axis, days, label=f"σ={sigma} kJ/mol")
    ax.axvline(0.4, c='gray', ls=':', label='current TASCA (0.4)')
    ax.axvline(1.0, c='r', ls=':', label='near-term goal (1.0)')
    ax.set_xlabel("⁴⁸Ca beam current [p-μA]")
    ax.set_ylabel("Beam days required")
    ax.set_title("(c) Beam-time for precision target")
    ax.set_yscale("log")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')

    fig.tight_layout()
    fig.savefig(RES / "fig_paper_5_errorbudget.png", bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    print("Generating paper figures…")
    fig1_transport(); print("  fig_paper_1_transport.png")
    fig2_kernels(); print("  fig_paper_2_kernels.png")
    fig3_posteriors(); print("  fig_paper_3_posteriors.png")
    fig4_predictions(); print("  fig_paper_4_predictions.png")
    fig5_errorbudget(); print("  fig_paper_5_errorbudget.png")
    print(f"\nAll figures in {RES.resolve()}")
