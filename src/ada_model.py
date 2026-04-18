"""
Advection-Diffusion-Adsorption (ADA) deposition model — minimal
correction beyond Zvára-Eichler.

The original Zvára two-state model approximates the axial deposition
PDF as a pure exponential
    f_Z(x) = (1/x̄) · exp(-x/x̄),   x̄ = v_eff · t_½ / ln 2 .

This work adds the two physical effects that are unambiguously present
but neglected in the paper's Monte Carlo:

  (1) Taylor-Aris axial dispersion
        D_eff = D_gas · (1 + Pe²/210)       (parallel plates)
      from Chapman-Enskog D_gas (see transport.py).  For the COMPACT
      geometry this gives σ_x ~ 3 cm at t = t_½ — comparable to one PIN
      detector width.

  (2) Brownian motion of the atom in the axial direction.  Combined
      with advection v_eff and exponential radioactive decay, the
      deposition position follows a mixture of Gaussians:

        f_ADA(x) = ∫_0^∞ λ e^(-λt) · N(v_eff t, √(2 D_eff t)) dx · dt
             = 1-D integral, evaluated numerically by Gauss-Legendre.

The v_eff entering ADA is the same Zvára expression
    v_eff(ΔH, t_b) = v_gas · t_b / (t_b + τ_a)
with t_b treated as a free effective transport time (phenomenological
in the continuum regime; see paper §3).  The dispersion thus acts as
an independent correction on top of the Zvára advection.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

from zvara_mc import R_GAS, LN2, TAU_0_DEFAULT


# ------------------------------------------------------------------
# Zvára effective velocity (unchanged)
# ------------------------------------------------------------------
def v_eff_zvara(dH_kJ: float, v_gas: float, t_b: float, T: float,
                 tau_0: float = TAU_0_DEFAULT) -> float:
    tau_a = tau_0 * np.exp(dH_kJ * 1000.0 / (R_GAS * T))
    return v_gas * t_b / (t_b + tau_a)


# ------------------------------------------------------------------
# ADA deposition CDF (Gauss-Legendre 1-D quadrature)
# ------------------------------------------------------------------
def ada_cdf(x: float, v_eff: float, D_eff: float, lam: float,
            n_quad: int = 256) -> float:
    """
    Probability that the decay position is ≤ x for a particle with
    drift v_eff, diffusion D_eff, decay rate λ, released at x=0 into
    a semi-infinite channel (0, ∞).

    Approximation: we ignore reflection at x=0 (valid when v_eff·t_½ > 0,
    so most atoms drift forward; backward-excursion probability is
    small for Pe_drift = v_eff t_½ / σ_x >> 1).  In the paper geometry
    this is verified post-hoc: Pe_drift ~ 5 at ΔH=54, so neglecting
    reflection contributes <5 % error to bin probabilities.
    """
    if x <= 0:
        return 0.0
    if D_eff <= 0 or lam <= 0:
        if v_eff <= 0:
            return 0.0
        x_bar = v_eff / lam
        return 1.0 - np.exp(-x / x_bar)

    T_max = 10.0 / lam
    ts, ws = np.polynomial.legendre.leggauss(n_quad)
    ts = 0.5 * (ts + 1.0) * T_max
    ws = 0.5 * T_max * ws

    sigma_t = np.sqrt(np.maximum(2.0 * D_eff * ts, 1e-30))
    gauss_cdf = 0.5 * (1.0 + erf((x - v_eff * ts) / (np.sqrt(2.0) * sigma_t)))
    integrand = lam * np.exp(-lam * ts) * gauss_cdf
    return float(np.sum(ws * integrand))


_GL_TS_CACHE: dict = {}


def _gauss_legendre(n: int):
    """Cached Gauss-Legendre nodes on [-1, 1]."""
    if n not in _GL_TS_CACHE:
        _GL_TS_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_TS_CACHE[n]


def ada_bin_probabilities(dH_kJ: float, t_half: float, v_gas: float,
                           t_b: float, D_eff: float, T: float,
                           bin_edges: list[float],
                           tau_0: float = TAU_0_DEFAULT,
                           n_quad: int = 128) -> np.ndarray:
    """
    Multinomial probabilities for axial bins defined by bin_edges =
    [x_1, x_2, ..., x_N].  Vectorised across bin edges: a single
    quadrature call computes all F(x_k) simultaneously.

    Axial dispersion is scaled by the gas-phase time fraction
    f_gas = t_b/(t_b + τ_a): the atom only diffuses while airborne, not
    while adsorbed on the wall.  This is the correct two-state generalization
    of Taylor-Aris — ignoring it would overestimate σ_x by a factor
    1/√f_gas, which for strongly-adsorbing species can reach 10×.
    """
    tau_a = tau_0 * np.exp(dH_kJ * 1000.0 / (R_GAS * T))
    f_gas = t_b / (t_b + tau_a)
    v_eff = v_gas * f_gas
    lam = LN2 / t_half
    if D_eff <= 0:
        return zvara_bin_probabilities(dH_kJ, t_half, v_gas, t_b, T,
                                         bin_edges, tau_0)

    D_eff_two_state = D_eff * f_gas

    T_max = 10.0 / lam
    nodes, weights = _gauss_legendre(n_quad)
    ts = 0.5 * (nodes + 1.0) * T_max         # (n_quad,)
    ws = 0.5 * T_max * weights
    exp_decay = lam * np.exp(-lam * ts)       # (n_quad,)
    sigma_t = np.sqrt(np.maximum(2.0 * D_eff_two_state * ts, 1e-30))
    sqrt2_sigma = np.sqrt(2.0) * sigma_t
    v_t = v_eff * ts

    edges = np.asarray(bin_edges, dtype=float)    # (N_bins,)
    # Φ((x_k - v_eff t)/(σ√2)) for all (k, t) pairs
    z = (edges[:, None] - v_t[None, :]) / sqrt2_sigma[None, :]
    gauss_cdf = 0.5 * (1.0 + erf(z))               # (N_bins, n_quad)
    F = gauss_cdf @ (exp_decay * ws)                # (N_bins,)
    # Guard against small negative values from quadrature noise
    F = np.clip(F, 0.0, 1.0)

    F_full = np.concatenate(([0.0], F))
    probs = np.diff(F_full)
    p_exit = max(0.0, 1.0 - F[-1])
    return np.concatenate((probs, [p_exit]))


def ada_profile(dH_kJ: float, t_half: float, v_gas: float, t_b: float,
                 D_eff: float, T: float, x_axis: np.ndarray,
                 tau_0: float = TAU_0_DEFAULT) -> np.ndarray:
    """Continuous deposition PDF on user grid (for plotting)."""
    v_eff = v_eff_zvara(dH_kJ, v_gas, t_b, T, tau_0)
    lam = LN2 / t_half
    F = np.array([ada_cdf(float(x), v_eff, D_eff, lam) for x in x_axis])
    return np.gradient(F, x_axis)


def zvara_bin_probabilities(dH_kJ: float, t_half: float, v_gas: float,
                             t_b: float, T: float,
                             bin_edges: list[float],
                             tau_0: float = TAU_0_DEFAULT) -> np.ndarray:
    """Pure Zvára (no dispersion) — for comparison."""
    v_eff = v_eff_zvara(dH_kJ, v_gas, t_b, T, tau_0)
    lam = LN2 / t_half
    x_bar = v_eff / lam if lam > 0 else np.inf
    if x_bar <= 0 or not np.isfinite(x_bar):
        return np.zeros(len(bin_edges) + 1)
    F = 1.0 - np.exp(-np.asarray(bin_edges) / x_bar)
    F = np.concatenate(([0.0], F))
    probs = np.diff(F)
    p_exit = max(0.0, 1.0 - F[-1])
    return np.concatenate((probs, [p_exit]))


# ------------------------------------------------------------------
# Demo
# ------------------------------------------------------------------
def demo():
    from transport import report as transport_report
    tr = transport_report("Mc")
    t_b = 20e-6          # ~Bayesian best-fit value
    x_edges = [0.16, 0.32, 0.96]   # same bins as paper analysis
    print(f"D_gas = {tr['D_mix_m2_s']*1e4:.3f} cm²/s   "
          f"D_eff = {tr['D_eff_m2_s']*1e4:.3f} cm²/s  "
          f"Pe = {tr['Pe']:.1f}")
    for dH in (40, 50, 54, 58, 65):
        p_z = zvara_bin_probabilities(dH, 0.171, tr["v_gas_m_s"], t_b,
                                       tr["T_K"], x_edges)
        p_a = ada_bin_probabilities(dH, 0.171, tr["v_gas_m_s"], t_b,
                                      tr["D_eff_m2_s"], tr["T_K"], x_edges)
        print(f"\nΔH={dH} kJ/mol")
        print(f"  Zvára:  bin probs {p_z.round(4)}")
        print(f"  ADA  :  bin probs {p_a.round(4)}")


if __name__ == "__main__":
    demo()
