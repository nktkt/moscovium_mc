"""
Gas-kinetic transport properties for the COMPACT / miniCOMPACT channel,
computed from first principles.

Implemented physics:
  1. Chapman-Enskog binary gas diffusion D_AB(T, p) with Lennard-Jones
     collision integral Ω_D^(1,1)* evaluated from the Neufeld-Janzen
     empirical fit (Neufeld et al., J. Chem. Phys. 57, 1100, 1972).
  2. Mixture diffusion via Blanc's law for trace species in multicomponent
     carrier (Poling, Prausnitz & O'Connell, 5th ed., §11-4).
  3. Mean thermal speed v̄ and mean free path λ.
  4. Knudsen number Kn = λ/d and regime classification.
  5. Péclet number Pe = v_gas·d/D and Taylor-Aris effective axial
     dispersion D_eff = D·(1 + Pe²/210) for parallel-plate laminar flow
     (Wooding, J. Fluid Mech. 7, 501, 1960; exact coefficient 1/210).

All SI unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# ------------------------------------------------------------------
# Physical constants
# ------------------------------------------------------------------
K_B = 1.380649e-23        # J/K
N_A = 6.02214076e23       # /mol
R_GAS = 8.31446261815     # J/(mol·K)
AMU = 1.66053906660e-27   # kg
ANG = 1.0e-10             # Å → m


# ------------------------------------------------------------------
# Lennard-Jones parameters (σ in Å, ε/k_B in K)
# Sources:
#   - He, Ar, N2: Hirschfelder, Curtiss, Bird, "Molecular Theory of
#     Gases and Liquids" (1954), Table I-A.
#   - Superheavy pnictogens (Mc, Nh): no experimental data; estimated
#     from analogy with Bi (σ ≈ 3.2 Å, ε/k ≈ 400 K) scaled by covalent
#     radius and polarizability. Conservative factor-1.5 uncertainty.
# ------------------------------------------------------------------
LJ = {
    "He":  dict(sigma=2.551, epsilon=10.22),
    "Ar":  dict(sigma=3.542, epsilon=93.30),
    "N2":  dict(sigma=3.798, epsilon=71.40),
    "Bi":  dict(sigma=3.2,   epsilon=400.0),   # rough
    "Nh":  dict(sigma=3.4,   epsilon=420.0),   # estimate
    "Mc":  dict(sigma=3.5,   epsilon=450.0),   # estimate
}


def omega_d_neufeld(T_star: float) -> float:
    """
    Collision integral Ω_D^(1,1)* as a function of T* = kT/ε_AB.
    Neufeld, Janzen & Aziz, J. Chem. Phys. 57, 1100 (1972).
    Accurate to <0.1 % for 0.3 < T* < 100.
    """
    A, B = 1.06036, 0.15610
    C, D = 0.19300, 0.47635
    E, F = 1.03587, 1.52996
    G, H = 1.76474, 3.89411
    return (A / T_star ** B
            + C / np.exp(D * T_star)
            + E / np.exp(F * T_star)
            + G / np.exp(H * T_star))


def chapman_enskog_D(M_A: float, M_B: float,
                     sigma_A: float, sigma_B: float,
                     eps_A: float, eps_B: float,
                     T: float, p_Pa: float = 101_325.0) -> dict:
    """
    Binary gas diffusion coefficient D_AB [m²/s].

    Chapman-Enskog equation (Bird, Stewart, Lightfoot "Transport Phenomena"
    2nd ed., Eq. 17.3-10):

        D_AB = (3/16) · √(2π (kT)³ / μ) / (n π σ_AB² Ω_D)

    with μ the reduced mass, σ_AB = (σ_A + σ_B)/2, ε_AB = √(ε_A·ε_B)
    (Lorentz-Berthelot combining rules).
    """
    # Reduced mass and collision parameters
    mu = (M_A * M_B) / (M_A + M_B) * AMU          # kg
    sigma_AB = 0.5 * (sigma_A + sigma_B) * ANG     # m
    eps_AB = np.sqrt(eps_A * eps_B)                # K
    T_star = T / eps_AB
    omega = omega_d_neufeld(T_star)

    # Number density
    n = p_Pa / (K_B * T)                           # /m³

    prefactor = 3.0 / 16.0
    kinetic = np.sqrt(2.0 * np.pi * (K_B * T) ** 3 / mu)   # units: √(J³/kg) = J·m/s
    collision_area = n * np.pi * sigma_AB ** 2 * omega      # /m

    D = prefactor * kinetic / (collision_area * K_B * T)    # → m²/s
    # Simplify using p = n kT: n kT π σ² Ω = p π σ² Ω; and 1/(kT) in kinetic.
    # But above form is already correct; simpler rearrangement:
    D = (3.0 / 16.0) * np.sqrt(2 * np.pi * (K_B * T) ** 3 / mu) \
        / (p_Pa * np.pi * sigma_AB ** 2 * omega)

    return dict(D_m2_s=D, T_star=T_star, omega_D=omega,
                sigma_AB_A=sigma_AB / ANG, eps_AB_K=eps_AB)


def blanc_law_D(D_partials: list[float], mole_fracs: list[float]) -> float:
    """
    Mixture diffusion coefficient for a trace species in a multicomponent
    carrier, Blanc's law:
        1/D_mix = Σ_i (x_i / D_tracer-i)
    Valid for dilute tracer (Mc is always < 1 atom / m³).
    """
    inv = sum(x / D for x, D in zip(mole_fracs, D_partials))
    return 1.0 / inv


def mean_free_path(M_carrier: float, sigma_carrier_A: float,
                    T: float = 300.0, p_Pa: float = 101_325.0) -> float:
    """λ = kT / (√2 · p · π σ²)  [m]."""
    sigma = sigma_carrier_A * ANG
    return K_B * T / (np.sqrt(2.0) * p_Pa * np.pi * sigma ** 2)


@dataclass
class TransportRegime:
    D_m2_s: float
    v_gas_m_s: float
    gap_m: float
    length_m: float

    @property
    def tau_diff(self) -> float:
        """Transverse diffusion time across the gap [s]."""
        return self.gap_m ** 2 / self.D_m2_s

    @property
    def tau_res(self) -> float:
        """Gas residence time in the channel [s]."""
        return self.length_m / self.v_gas_m_s

    @property
    def Pe(self) -> float:
        """Péclet number based on channel gap."""
        return self.v_gas_m_s * self.gap_m / self.D_m2_s

    @property
    def D_eff_m2_s(self) -> float:
        """Taylor-Aris effective axial dispersion (parallel plates, 1/210)."""
        return self.D_m2_s * (1.0 + self.Pe ** 2 / 210.0)

    def dispersion_sigma(self, t: float) -> float:
        """1σ axial spread after time t [m] under Taylor-Aris dispersion."""
        return np.sqrt(2.0 * self.D_eff_m2_s * t)


# ------------------------------------------------------------------
# Driver: compute + report everything for the COMPACT geometry
# ------------------------------------------------------------------
def report(species: str = "Mc", T: float = 293.15,
            gap: float = 0.8e-3, length: float = 0.155,
            v_gas: float = 6.04) -> dict:
    M_map = {"Mc": 288.0, "Nh": 284.0, "Bi": 212.0}
    M_X = M_map[species]

    # D in pure He
    D_He = chapman_enskog_D(
        M_X, 4.003, LJ[species]["sigma"], LJ["He"]["sigma"],
        LJ[species]["epsilon"], LJ["He"]["epsilon"], T)["D_m2_s"]
    # D in pure Ar
    D_Ar = chapman_enskog_D(
        M_X, 39.948, LJ[species]["sigma"], LJ["Ar"]["sigma"],
        LJ[species]["epsilon"], LJ["Ar"]["epsilon"], T)["D_m2_s"]
    # Mixture: 50 % He, 50 % Ar mole fraction (typical COMPACT)
    D_mix = blanc_law_D([D_He, D_Ar], [0.5, 0.5])

    # Mean free path of carrier (use Ar as the limiting component)
    lam = mean_free_path(39.948, LJ["Ar"]["sigma"], T)
    Kn = lam / gap

    tr = TransportRegime(D_m2_s=D_mix, v_gas_m_s=v_gas,
                          gap_m=gap, length_m=length)

    out = dict(
        species=species, T_K=T, gap_m=gap, length_m=length, v_gas_m_s=v_gas,
        D_He_m2_s=D_He, D_Ar_m2_s=D_Ar, D_mix_m2_s=D_mix,
        mean_free_path_m=lam, Kn=Kn,
        tau_diff_s=tr.tau_diff, tau_res_s=tr.tau_res,
        Pe=tr.Pe, D_eff_m2_s=tr.D_eff_m2_s,
        sigma_x_at_tau_res_m=tr.dispersion_sigma(tr.tau_res),
    )
    return out


if __name__ == "__main__":
    import json
    for sp in ("Mc", "Nh", "Bi"):
        r = report(sp)
        print(f"\n=== {sp} @ 293 K, 0.8 mm gap, v=6.04 m/s, 50/50 He/Ar ===")
        print(f"  D(He)  = {r['D_He_m2_s']*1e4:.3f} cm²/s")
        print(f"  D(Ar)  = {r['D_Ar_m2_s']*1e4:.3f} cm²/s")
        print(f"  D(mix) = {r['D_mix_m2_s']*1e4:.3f} cm²/s")
        print(f"  λ (carrier)     = {r['mean_free_path_m']*1e9:.1f} nm")
        print(f"  Kn = λ/d        = {r['Kn']:.2e}   "
              f"(regime: {'continuum' if r['Kn']<0.01 else 'transitional' if r['Kn']<1 else 'Knudsen'})")
        print(f"  τ_diff = d²/D   = {r['tau_diff_s']*1e3:.2f} ms")
        print(f"  τ_res  = L/v    = {r['tau_res_s']*1e3:.1f} ms")
        print(f"  Pe = v·d/D      = {r['Pe']:.1f}")
        print(f"  D_eff = D(1+Pe²/210) = {r['D_eff_m2_s']*1e4:.3f} cm²/s  "
              f"(enhancement ×{r['D_eff_m2_s']/r['D_mix_m2_s']:.1f})")
        print(f"  σ_x @ τ_res     = {r['sigma_x_at_tau_res_m']*100:.2f} cm")
