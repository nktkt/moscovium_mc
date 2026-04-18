"""
Experimental configuration reproducing Yakushev et al. Front. Chem. (2024).

Geometry and operating parameters for the TASCA/COMPACT setup used to study
Nh and Mc chemistry via 243Am(48Ca, xn) reaction.

Source: doi:10.3389/fchem.2024.1474820
"""

from __future__ import annotations

from zvara_mc import GasChannel, Nuclide


# --- Geometry (Yakushev 2024, verified from paper text) ---
# miniCOMPACT: 16 pairs of PIN diodes, 0.8 mm gas channel, SiO2-covered,
#   15-16 cm long total (paper quotes both).
# Connecting: 30 cm PTFE capillary (no adsorption assumed).
# COMPACT: Au-covered, downstream, ~60 cm long.
# Gas: 1:1 He/Ar at 1 bar, 2.9 L/min, isothermal 20°C.
MINICOMPACT_LENGTH = 0.155    # m  (midpoint of 15-16 cm; SiO₂ detection)
PTFE_CAPILLARY_LENGTH = 0.30  # m  (transport only; no adsorption)
COMPACT_LENGTH = 0.60         # m  (Au detection)
CHANNEL_GAP = 0.8e-3          # m
CHANNEL_WIDTH = 0.01          # m  (PIN diode transverse dimension)
FLOW_RATE_LMIN = 2.9          # L/min (paper-stated value, v = 6.04 m/s)
TEMPERATURE = 293.15          # K (room temp, 20°C)

# Total chromatography length (SiO2 + Au sections combined)
TOTAL_LENGTH = MINICOMPACT_LENGTH + COMPACT_LENGTH


def make_minicompact() -> GasChannel:
    """SiO2-covered section (detection array for Mc/Nh)."""
    return GasChannel(
        length=MINICOMPACT_LENGTH,
        gap=CHANNEL_GAP,
        width=CHANNEL_WIDTH,
        flow_rate_Lmin=FLOW_RATE_LMIN,
        T=TEMPERATURE,
    )


def make_full_channel() -> GasChannel:
    """Full miniCOMPACT + COMPACT combined channel."""
    return GasChannel(
        length=TOTAL_LENGTH,
        gap=CHANNEL_GAP,
        width=CHANNEL_WIDTH,
        flow_rate_Lmin=FLOW_RATE_LMIN,
        T=TEMPERATURE,
    )


# --- Nuclides ---
# 288Mc: main moscovium isotope from 243Am(48Ca,3n)
# t_1/2 ≈ 171 ms (Oganessian et al. 2013; Yakushev 2024 uses same value)
MC288 = Nuclide(name="288Mc", t_half=0.171, mass_amu=288.0)

# 284Nh: alpha-daughter of 288Mc, t_1/2 ≈ 0.91 s
# Rudolph 2013; Yakushev 2024
NH284 = Nuclide(name="284Nh", t_half=0.91, mass_amu=284.0)

# 212Bi: homologue of Mc (group 15), for comparison
# Very strong adsorption on SiO2 (-ΔH_ads ≈ 115 kJ/mol typical)
BI212 = Nuclide(name="212Bi", t_half=3630.0, mass_amu=212.0)  # 60.55 min

# Paper-reported adsorption enthalpies (best fit, +/- 1σ)
DH_MC_PAPER = 54.0      # kJ/mol, +11 -5
DH_MC_UPPER = 65.0      # +11
DH_MC_LOWER = 49.0      # -5
DH_NH_PAPER = 58.0      # kJ/mol, +8 -3
DH_NH_UPPER = 66.0
DH_NH_LOWER = 55.0


# --- Observed data (Yakushev 2024) ---
# Quoted: "All four events originating from 288Mc and about 85% of the 284Nh
#          events were registered in the first half of the SiO₂-covered
#          miniCOMPACT detector."  One Nh reached first cm of Au (COMPACT).
# Three-bin multinomial (bin_edges = [L/2, L, exit]) with L=MINICOMPACT_LENGTH:
N_MC_OBSERVED = 4
N_NH_OBSERVED = 14
# Bin counts (first-half, second-half mC, reaches-Au/exit)
MC_COUNTS_3BIN = (4, 0, 0)            # all 4 Mc in first half
NH_COUNTS_3BIN = (12, 1, 1)           # 85% = 12 in first half, 1 in 2nd half, 1 in Au
