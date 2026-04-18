"""
Microscopic Monte Carlo simulation of isothermal gas adsorption chromatography
for superheavy element studies (COMPACT/miniCOMPACT geometry).

Physics model (Eichler-Zvára formalism):
  - Atom is advected by carrier gas at velocity v_gas along a rectangular channel
  - At each wall contact, it adsorbs with Frenkel residence time drawn from
    exponential distribution with mean τ_a(T) = τ_0 · exp(-ΔH_ads / RT)
  - Between wall contacts, mean flight time is t_g (diffusion-limited at 1 atm)
  - Atom undergoes radioactive decay with half-life t_1/2 at any time
  - Position at decay = deposition position (α-decay detected in-place on PIN array)

References:
  - Eichler B., Zvára I., Radiochim. Acta 30, 233 (1982)
  - Türler A., Radiochim. Acta 72, 7 (1996)
  - Yakushev A. et al., Front. Chem. 12, 1474820 (2024) — target experiment
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# Physical constants
R_GAS = 8.31446  # J/(mol·K)
LN2 = np.log(2.0)
K_B = 1.38065e-23  # J/K
N_A = 6.02214e23
TAU_0_DEFAULT = 1.0e-13  # s, Frenkel vibrational period (standard convention)


@dataclass
class GasChannel:
    """Rectangular gas chromatography channel with carrier flow."""
    length: float          # channel length [m]
    gap: float             # channel gap (distance between parallel surfaces) [m]
    width: float           # transverse width [m]
    flow_rate_Lmin: float  # volumetric flow rate [L/min]
    T: float = 300.0       # isothermal wall temperature [K]
    gas_M: float = 0.022   # molar mass of carrier gas [kg/mol] (He/Ar 1:1 → ~22 g/mol)

    @property
    def cross_section(self) -> float:
        return self.gap * self.width  # m²

    @property
    def v_gas(self) -> float:
        """Mean axial gas velocity [m/s]."""
        Q = self.flow_rate_Lmin * 1e-3 / 60.0  # m³/s
        return Q / self.cross_section

    @property
    def v_thermal(self) -> float:
        """Mean thermal speed of carrier gas molecules [m/s]."""
        return np.sqrt(8.0 * R_GAS * self.T / (np.pi * self.gas_M))

    def mean_flight_time(self, sticking: float = 1.0) -> float:
        """
        Mean time between wall contacts [s] — Zvára kinetic convention.

        t_b = (4·V/A) / (v̄·s)
        For a flat rectangular channel of gap d, the volume-to-surface ratio
        V/A = d/2 (both plates adsorb), giving t_b = 2d / (v̄·s).
        s is the sticking coefficient, taken = 1 (convention for adsorption studies).

        Reference: Türler A., Radiochim. Acta 72, 7 (1996), Eq. (4).
        """
        return 2.0 * self.gap / (self.v_thermal * sticking)


@dataclass
class Nuclide:
    """Short-lived isotope being transported."""
    name: str
    t_half: float  # s
    mass_amu: float

    @property
    def lam(self) -> float:
        return LN2 / self.t_half


def simulate_one(dH_ads_kJ: float,
                 nuclide: Nuclide,
                 channel: GasChannel,
                 t_flight: float,
                 tau_0: float = TAU_0_DEFAULT,
                 rng: np.random.Generator | None = None,
                 max_steps: int = 10_000_000) -> tuple[float, bool]:
    """
    Simulate a single atom through the isothermal channel.

    Returns:
        (x_decay, decayed_inside):
            x_decay : axial position at decay [m] (or channel.length if exited)
            decayed_inside : True if atom decayed before exiting the channel
    """
    if rng is None:
        rng = np.random.default_rng()

    # Mean surface residence time per adsorption event (Frenkel equation)
    # For adsorption, ΔH_ads < 0, but the paper reports -ΔH_ads > 0 (adsorption enthalpy magnitude)
    # Here dH_ads_kJ is the magnitude (|-ΔH_ads|) in kJ/mol.
    tau_a = tau_0 * np.exp(dH_ads_kJ * 1000.0 / (R_GAS * channel.T))

    lam = nuclide.lam
    v_gas = channel.v_gas
    L = channel.length

    x = 0.0
    for _ in range(max_steps):
        # --- Gas-phase flight segment ---
        # During flight of duration t_flight, atom advances v_gas·t_flight
        # and has decay probability 1 - exp(-λ·t_flight).
        # If it decays, the decay time within the segment is exponentially
        # distributed, conditioned on decay occurring in (0, t_flight).
        if rng.random() < 1.0 - np.exp(-lam * t_flight):
            # Decay time within flight segment, conditional on decay happening
            # Uses inverse CDF of truncated exponential on [0, t_flight]
            u = rng.random()
            dt_decay = -np.log(1.0 - u * (1.0 - np.exp(-lam * t_flight))) / lam
            x_decay = x + v_gas * dt_decay
            return (min(x_decay, L), True)

        x += v_gas * t_flight
        if x >= L:
            return (L, False)  # exited without decay

        # --- Wall adsorption event ---
        # Sample residence time from exponential(1/tau_a)
        tau = rng.exponential(tau_a)
        # Check decay during adsorption; atom is stationary at position x
        if rng.random() < 1.0 - np.exp(-lam * tau):
            return (x, True)
        # Otherwise desorbs and continues

    # Unreached under normal conditions
    return (L, False)


def simulate_ensemble(dH_ads_kJ: float,
                       nuclide: Nuclide,
                       channel: GasChannel,
                       n_atoms: int = 10_000,
                       t_flight: float | None = None,
                       tau_0: float = TAU_0_DEFAULT,
                       seed: int | None = None,
                       method: str = "analytic") -> dict:
    """
    Generate an ensemble of deposition positions.

    method:
        "analytic" — sample from exponential deposition PDF derived from the
                     two-state Markov model (fast, accurate for τ_a >> decay
                     time is NOT required; valid whenever N_cycles >> 1,
                     which holds here: >1000 cycles per atom).
        "mc"       — step-by-step Monte Carlo (exact but slow; for validation).
    """
    if t_flight is None:
        t_flight = channel.mean_flight_time()
    rng = np.random.default_rng(seed)

    if method == "analytic":
        ana = deposition_pdf_analytic(dH_ads_kJ, nuclide, channel,
                                       t_flight=t_flight, tau_0=tau_0)
        x_bar = ana["x_bar_m"]
        L = channel.length
        # Decay position is exponential with mean x_bar, truncated by exit at L.
        # Sample raw exponential then clip/flag those exiting.
        raw = rng.exponential(x_bar, size=n_atoms)
        positions = np.minimum(raw, L)
        decayed = raw < L
    elif method == "mc":
        positions = np.empty(n_atoms)
        decayed = np.empty(n_atoms, dtype=bool)
        for i in range(n_atoms):
            x, d = simulate_one(dH_ads_kJ, nuclide, channel, t_flight, tau_0, rng)
            positions[i] = x
            decayed[i] = d
    else:
        raise ValueError(f"unknown method: {method}")

    inside = decayed & (positions < channel.length)
    return {
        "positions_m": positions,
        "decayed_inside": decayed,
        "frac_inside": float(inside.mean()),
        "mean_pos_m": float(positions[inside].mean()) if inside.any() else float("nan"),
        "params": {
            "dH_ads_kJ_per_mol": dH_ads_kJ,
            "nuclide": nuclide.name,
            "t_half_s": nuclide.t_half,
            "t_flight_s": t_flight,
            "v_gas_m_s": channel.v_gas,
            "L_m": channel.length,
            "T_K": channel.T,
            "tau_0_s": tau_0,
            "tau_a_s": tau_0 * np.exp(dH_ads_kJ * 1000.0 / (R_GAS * channel.T)),
            "method": method,
        },
    }


def deposition_pdf_analytic(dH_ads_kJ: float,
                              nuclide: Nuclide,
                              channel: GasChannel,
                              t_flight: float | None = None,
                              tau_0: float = TAU_0_DEFAULT) -> dict:
    """
    Closed-form approximation for the deposition density (Eichler-Zvára).

    For two-state Markov model (gas ↔ wall), the mean axial velocity is:
        v_eff = v_gas · t_g / (t_g + τ_a)
    and deposition position follows exponential(1/x̄) with:
        x̄ = v_eff · t_half / ln(2)
    """
    if t_flight is None:
        t_flight = channel.mean_flight_time()
    tau_a = tau_0 * np.exp(dH_ads_kJ * 1000.0 / (R_GAS * channel.T))
    f_gas = t_flight / (t_flight + tau_a)
    v_eff = channel.v_gas * f_gas
    x_bar = v_eff * nuclide.t_half / LN2
    return {
        "x_bar_m": x_bar,
        "v_eff_m_s": v_eff,
        "f_gas": f_gas,
        "tau_a_s": tau_a,
        "t_flight_s": t_flight,
    }


if __name__ == "__main__":
    # Sanity check: print timescales for Mc at 54 kJ/mol
    mc = Nuclide(name="288Mc", t_half=0.171, mass_amu=288.0)
    # miniCOMPACT approximate geometry (Yakushev 2024)
    chan = GasChannel(
        length=0.32,        # 32 PIN pairs × ~1 cm
        gap=0.8e-3,
        width=0.01,
        flow_rate_Lmin=1.5,  # typical COMPACT
        T=300.0,
    )
    print(f"v_gas        = {chan.v_gas:.3f} m/s")
    print(f"v_thermal    = {chan.v_thermal:.1f} m/s")
    print(f"t_flight     = {chan.mean_flight_time()*1e6:.2f} μs")
    print(f"Half-life    = {mc.t_half*1000:.1f} ms")
    for dH in [30, 40, 50, 54, 60, 70]:
        ana = deposition_pdf_analytic(dH, mc, chan)
        print(f"  ΔH={dH:3d} kJ/mol  τ_a={ana['tau_a_s']:.3e} s  "
              f"f_gas={ana['f_gas']:.3e}  x̄={ana['x_bar_m']*100:6.2f} cm")
