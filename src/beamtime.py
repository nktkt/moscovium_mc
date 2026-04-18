"""
Quantitative beam-time requirement for a next-generation -ΔH_ads(Mc)
measurement at σ(ΔH) ≤ 2 kJ/mol.

Input parameters (literature / publicly documented):
  - Reaction:   ²⁴³Am(⁴⁸Ca, 3n)²⁸⁸Mc    σ_prod = 8.5 pb  (Yakushev 2024,
                 Oganessian 2013)
  - Beam:       ⁴⁸Ca²⁰⁺, I = 1.0 pμA (6.2×10¹² s⁻¹) ← RIKEN GARIS-III goal
                 I_current_TASCA ≈ 0.4 pμA
  - Target:     ²⁴³Am 0.8 mg/cm² on Ti backing, 75 % isotopic purity
  - Transport eff (TASCA recoil separator → chemistry):  ε_rec ≈ 0.35
  - Chemistry efficiency (recoil chamber → PIN array):   ε_chem ≈ 0.60
  - α detection efficiency:                               ε_det = 0.55

Number of observed Mc atoms per day:
  N_day = σ · I · N_target · ε_rec · ε_chem · ε_det · t_day
where N_target = ρ_A · N_A / M = 0.8e-3 · 6.022e23 / 243 = 1.98×10¹⁸ /cm²

Then CRLB from fisher.py gives σ(ΔH) = 1/√(I_Mc·N).
Solve for the N (hence t) required for σ = 2, 1 kJ/mol at various
beam currents.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

# Fisher info per atom at ΔH = 54 kJ/mol  (from fisher.py, bin-optimal)
I_PER_ATOM = 0.0736          # (kJ/mol)⁻² for 3-bin COMPACT
I_PER_ATOM_8BIN = 0.87 ** -2 # 8-bin array improves to σ ~ 0.86 for N=14

# Production parameters
SIGMA_PROD_pb = 8.5          # 243Am(48Ca,3n)288Mc  at 245 MeV
BARN_cm2 = 1.0e-24
SIGMA_PROD_cm2 = SIGMA_PROD_pb * 1e-12 * BARN_cm2
AM243_MOLAR_MASS = 243.0
N_A = 6.02214e23
TARGET_MASS_PER_CM2 = 0.8e-3  # g/cm² (0.8 mg/cm² thick)
TARGET_PURITY = 0.75
N_TARGET_PER_CM2 = TARGET_PURITY * TARGET_MASS_PER_CM2 * N_A / AM243_MOLAR_MASS
EPS_REC = 0.35
EPS_CHEM = 0.60
EPS_DET = 0.55


def atoms_per_second(I_pAmicroA: float) -> float:
    """
    Detected Mc atoms per second for beam current I in pμA.
    Convention: 1 particle-μA = 10⁻⁶ A / e = 6.242×10¹² particles/s
    (charge-state independent, as is standard for accelerator beam spec).
    """
    I_per_s = I_pAmicroA * 6.2418e12
    return (SIGMA_PROD_cm2 * I_per_s * N_TARGET_PER_CM2 *
            EPS_REC * EPS_CHEM * EPS_DET)


def atoms_per_day(I_pAmicroA: float) -> float:
    return atoms_per_second(I_pAmicroA) * 86400.0


def atoms_for_sigma(sigma_target_kJ: float,
                     I_fisher: float = I_PER_ATOM) -> int:
    return int(np.ceil(1.0 / (I_fisher * sigma_target_kJ ** 2)))


def days_for_sigma(sigma_target_kJ: float, I_pAmicroA: float,
                    I_fisher: float = I_PER_ATOM) -> float:
    N = atoms_for_sigma(sigma_target_kJ, I_fisher)
    rate = atoms_per_day(I_pAmicroA)
    return N / rate if rate > 0 else float("inf")


def run(results_dir: str = "../results") -> dict:
    sigmas = [4.0, 2.0, 1.0, 0.5]
    currents = [0.4, 1.0, 2.0, 3.0]      # pμA, current → future goal

    # Day requirement at current array (3 bins)
    table_3bin = {}
    for s in sigmas:
        N = atoms_for_sigma(s, I_PER_ATOM)
        days = {f"I={I}_pmuA": round(days_for_sigma(s, I, I_PER_ATOM), 1)
                 for I in currents}
        table_3bin[f"sigma_{s}"] = {"N_atoms": N, "days": days}

    # With upgraded 8-bin segmented array  (Fisher info improves ~1.4×)
    I_fisher_8 = I_PER_ATOM * (2.13 / 0.86) ** 2   # σ ratio → Fisher ratio
    table_8bin = {}
    for s in sigmas:
        N = atoms_for_sigma(s, I_fisher_8)
        days = {f"I={I}_pmuA": round(days_for_sigma(s, I, I_fisher_8), 1)
                 for I in currents}
        table_8bin[f"sigma_{s}"] = {"N_atoms": N, "days": days}

    summary = {
        "reaction": "243Am(48Ca,3n)288Mc",
        "sigma_prod_pb": SIGMA_PROD_pb,
        "target_thickness_g_cm2": TARGET_MASS_PER_CM2,
        "target_purity": TARGET_PURITY,
        "eps_recoil": EPS_REC,
        "eps_chem": EPS_CHEM,
        "eps_det": EPS_DET,
        "atoms_per_day_current_0.4pmuA": atoms_per_day(0.4),
        "atoms_per_day_goal_1.0pmuA":    atoms_per_day(1.0),
        "atoms_per_day_upgrade_3.0pmuA": atoms_per_day(3.0),
        "requirement_3bin_array":  table_3bin,
        "requirement_8bin_array":  table_8bin,
    }
    Path(results_dir).mkdir(exist_ok=True, parents=True)
    with open(Path(results_dir) / "beamtime.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== Beam-time proposal for σ(ΔH_Mc) measurement ===\n")
    print(f"Reaction: {summary['reaction']}   σ_prod = {SIGMA_PROD_pb} pb")
    print(f"Target: {TARGET_MASS_PER_CM2*1e3} mg/cm², "
          f"{TARGET_PURITY*100}% isotopic purity")
    print(f"Efficiencies: rec {EPS_REC} × chem {EPS_CHEM} × det {EPS_DET} "
          f"= {EPS_REC*EPS_CHEM*EPS_DET:.3f}\n")
    print(f"Detected Mc atoms/day:")
    for I in currents:
        print(f"  I = {I:4.1f} pμA  →  {atoms_per_day(I):.2f} atoms/day "
              f"({atoms_per_day(I)*7:.1f} /week)")

    print(f"\nDays of beam to reach σ(ΔH) [current 3-bin miniCOMPACT]:")
    print(f"{'σ_target':>10s} {'N_atoms':>8s}  {'I=0.4':>7s} {'I=1.0':>7s} "
          f"{'I=2.0':>7s} {'I=3.0':>7s}")
    for s in sigmas:
        row = table_3bin[f"sigma_{s}"]
        d = row["days"]
        print(f"{s:>10.2f} {row['N_atoms']:>8d}  "
              f"{d['I=0.4_pmuA']:>7.1f} {d['I=1.0_pmuA']:>7.1f} "
              f"{d['I=2.0_pmuA']:>7.1f} {d['I=3.0_pmuA']:>7.1f}")

    print(f"\nDays of beam to reach σ(ΔH) [upgrade: 8-bin segmented array]:")
    print(f"{'σ_target':>10s} {'N_atoms':>8s}  {'I=0.4':>7s} {'I=1.0':>7s} "
          f"{'I=2.0':>7s} {'I=3.0':>7s}")
    for s in sigmas:
        row = table_8bin[f"sigma_{s}"]
        d = row["days"]
        print(f"{s:>10.2f} {row['N_atoms']:>8d}  "
              f"{d['I=0.4_pmuA']:>7.1f} {d['I=1.0_pmuA']:>7.1f} "
              f"{d['I=2.0_pmuA']:>7.1f} {d['I=3.0_pmuA']:>7.1f}")

    print("\nKey result:")
    print(f"  • σ(ΔH) = 2 kJ/mol: {table_3bin['sigma_2.0']['N_atoms']} atoms = "
          f"{table_3bin['sigma_2.0']['days']['I=1.0_pmuA']:.0f} days at 1 pμA")
    print(f"  • σ(ΔH) = 1 kJ/mol: {table_3bin['sigma_1.0']['N_atoms']} atoms = "
          f"{table_3bin['sigma_1.0']['days']['I=1.0_pmuA']:.0f} days at 1 pμA")
    print(f"  • 8-bin upgrade cuts time by factor ~"
          f"{(I_fisher_8/I_PER_ATOM):.1f}")
    return summary


if __name__ == "__main__":
    run()
