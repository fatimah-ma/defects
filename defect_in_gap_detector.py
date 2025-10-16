
"""
defect_in_gap_detector.py  (updated)

- Adds optional JSON output from the Python API via output_json_path=...
- CLI now supports --out <path> (defaults to ./in_gap_report.json)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable, Any
import math
import json

@dataclass
class EigenvalData:
    n_electrons: float
    n_kpoints: int
    n_bands: int
    is_spin_polarized: bool
    # shape: [kpoint][band] -> (energies_by_spin, occs_by_spin)
    # where energies_by_spin is a list of 1 (ISPIN=1) or 2 (ISPIN=2) floats
    # and occs_by_spin is the same length list of occupations
    bands: List[List[Tuple[List[float], List[float]]]]  # [k][b] -> (energies[spin], occs[spin])

def parse_eigenval(path: str | Path) -> EigenvalData:
    """
    Parse a VASP EIGENVAL file.
    Supports ISPIN=1 and ISPIN=2 formats.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"EIGENVAL not found: {path}")

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f]

    if len(lines) < 7:
        raise ValueError("EIGENVAL appears truncated.")

    # Header: first 5 lines are comments; line 6 has nelect, nkpts, nbands
    try:
        # VASP often prints integers/floats with variable spacing
        parts = lines[5].split()
        if len(parts) < 3:
            raise ValueError
        n_electrons = float(parts[0])
        n_kpoints = int(parts[1])
        n_bands = int(parts[2])
    except Exception as e:
        raise ValueError(f"Could not parse nelect/nkpts/nbands from line 6: '{lines[5]}'") from e

    # We need to detect ISPIN. Heuristic:
    # For each k-point block, the nbands lines may have 3 columns (ISPIN=1) or 5 columns (ISPIN=2).
    # We'll peek into the first block to see column count.
    idx = 7
    # First k-point header line: kx ky kz weight
    k_header = lines[idx].split()
    if len(k_header) < 4:
        raise ValueError("Could not read first k-point header (kx ky kz weight).")
    idx += 1

    # Peek first band line
    band_cols = len(lines[idx].split())
    if band_cols == 3:
        is_spin_polarized = False
    elif band_cols == 5:
        is_spin_polarized = True
    else:
        # Sometimes VASP includes band index as a separate column; we rely on count
        # still 3 for non-spin, 5 for spin-pol with band index as first field.
        # If not 3 or 5, raise
        raise ValueError(f"Unexpected band line column count: {band_cols}. Line: '{lines[idx]}'")

    # Rewind to the first k-point header again to parse fully
    idx = 7
    bands: List[List[Tuple[List[float], List[float]]]] = []

    for k in range(n_kpoints):
        # kpoint header
        _kline = lines[idx].split()
        if len(_kline) < 4:
            raise ValueError(f"Malformed k-point header at block {k+1}.")
        idx += 1

        k_bands: List[Tuple[List[float], List[float]]] = []
        for b in range(n_bands):
            cols = lines[idx].split()
            if is_spin_polarized:
                # band_index, e_up, occ_up, e_dn, occ_dn
                if len(cols) < 5:
                    raise ValueError(f"Malformed ISPIN=2 band line at k={k+1}, b={b+1}: '{lines[idx]}'")
                # ignore the band index in column 0 if present
                e_up = float(cols[-4])
                occ_up = float(cols[-3])
                e_dn = float(cols[-2])
                occ_dn = float(cols[-1])
                k_bands.append(([e_up, e_dn], [occ_up, occ_dn]))
            else:
                # band_index, e, occ  OR just e, occ (VASP usually includes band#)
                if len(cols) < 3:
                    raise ValueError(f"Malformed ISPIN=1 band line at k={k+1}, b={b+1}: '{lines[idx]}'")
                e = float(cols[-2])
                occ = float(cols[-1])
                k_bands.append(([e], [occ]))
            idx += 1
        bands.append(k_bands)
        idx += 1 # skip blank line after each k-point block

    return EigenvalData(
        n_electrons=n_electrons,
        n_kpoints=n_kpoints,
        n_bands=n_bands,
        is_spin_polarized=is_spin_polarized,
        bands=bands,
    )

@dataclass
class InGapState:
    kpoint: int
    band: int
    spin_channel: str  # 'up', 'down', or 'nospin'
    energy: float
    occupation: float

@dataclass
class DetectionResult:
    charge: int
    aligned_vbm: float
    aligned_cbm: float
    in_gap_states: List[InGapState]

def detect_in_gap_states(
    eigenval_paths: Dict[int, str | Path],
    bulk_vbm: float,
    bulk_cbm: float,
    alignment: Optional[Dict[int, float]] = None,
    scissor: float = 0.0,
    gap_padding: float = 0.02,
    output_json_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Inspect multiple defect EIGENVALs (per charge) and detect Kohn–Sham states
    that fall inside the (aligned) bulk band gap.

    If output_json_path is provided, a JSON file will be written there.
    """
    if bulk_cbm <= bulk_vbm:
        raise ValueError("bulk_cbm must be greater than bulk_vbm.")
    if scissor < 0:
        raise ValueError("scissor must be >= 0.")

    vbm = bulk_vbm
    cbm = bulk_cbm + scissor
    if cbm <= vbm + 2*gap_padding:
        raise ValueError("Effective gap too small after padding; decrease gap_padding.")

    alignment = alignment or {}
    results: List[DetectionResult] = []
    states_by_charge: Dict[int, List[Dict[str, Any]]] = {}

    for charge, path in sorted(eigenval_paths.items(), key=lambda x: x[0]):
        data = parse_eigenval(path)
        dV = alignment.get(charge, 0.0)

        aligned_vbm = vbm
        aligned_cbm = cbm

        in_gap: List[InGapState] = []
        for k in range(data.n_kpoints):
            for b in range(data.n_bands):
                energies, occs = data.bands[k][b]

                if data.is_spin_polarized:
                    for s_idx, (E, occ) in enumerate(zip(energies, occs)):
                        E_aligned = E + dV
                        if (aligned_vbm + gap_padding) < E_aligned < (aligned_cbm - gap_padding):
                            spin_label = "up" if s_idx == 0 else "down"
                            in_gap.append(InGapState(k+1, b+1, spin_label, E_aligned, occ))
                else:
                    E_aligned = energies[0] + dV
                    occ = occs[0]
                    if (aligned_vbm + gap_padding) < E_aligned < (aligned_cbm - gap_padding):
                        in_gap.append(InGapState(k+1, b+1, "nospin", E_aligned, occ))

        results.append(DetectionResult(charge, aligned_vbm, aligned_cbm, in_gap))
        states_by_charge[charge] = [
            {
                "kpoint": s.kpoint,
                "band": s.band,
                "spin": s.spin_channel,
                "energy": s.energy,
                "occupation": s.occupation,
            }
            for s in in_gap
        ]

    lines: List[str] = []
    lines.append("In-gap Kohn–Sham state detection\n")
    lines.append(f"Bulk window: VBM={vbm:.4f} eV, CBM={cbm:.4f} eV (padding ±{gap_padding:.3f} eV)")
    if any(alignment.values()):
        lines.append("Alignment ΔV per charge (eV): " + ", ".join(f"{q}:{alignment.get(q,0.0):+.3f}" for q in sorted(eigenval_paths)))
    if scissor > 0:
        lines.append(f"Scissor applied: +{scissor:.3f} eV to CBM")

    for r in results:
        if r.in_gap_states:
            lines.append(f"\nq={r.charge:+d}: FOUND {len(r.in_gap_states)} in-gap state(s)")
            preview = []
            for s in r.in_gap_states[:5]:
                preview.append(f"(k={s.kpoint}, b={s.band}, {s.spin_channel}, E={s.energy:.3f}, occ={s.occupation:.3f})")
            lines.append("  e.g., " + "; ".join(preview) + (" ..." if len(r.in_gap_states) > 5 else ""))
        else:
            lines.append(f"\nq={r.charge:+d}: none")

    text_summary = "\n".join(lines)

    report = {
        "states": states_by_charge,
        "results": [
            {
                "charge": r.charge,
                "aligned_vbm": r.aligned_vbm,
                "aligned_cbm": r.aligned_cbm,
                "in_gap_states": [
                    {
                        "kpoint": s.kpoint,
                        "band": s.band,
                        "spin": s.spin_channel,
                        "energy": s.energy,
                        "occupation": s.occupation,
                    } for s in r.in_gap_states
                ],
            } for r in results
        ],
        "text_summary": text_summary,
        "window": {"vbm": vbm, "cbm": cbm, "padding": gap_padding},
    }

    if output_json_path:
        outp = Path(output_json_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return report

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Detect in-gap Kohn–Sham states from VASP EIGENVAL files across charge states.")
    parser.add_argument("--bulk-vbm", type=float, required=True, help="Bulk VBM (eV) on absolute/aligned scale")
    parser.add_argument("--bulk-cbm", type=float, required=True, help="Bulk CBM (eV) on absolute/aligned scale")
    parser.add_argument("--scissor", type=float, default=0.0, help="Optional scissor (eV) added to CBM")
    parser.add_argument("--gap-padding", type=float, default=0.02, help="Padding (eV) to avoid edge-touching bands")
    parser.add_argument("--align", type=str, default="", help="JSON dict of per-charge ΔV alignment, e.g. '{\"0\": -0.12, \"1\": -0.10}'")
    parser.add_argument("--out", type=str, default="in_gap_report.json", help="Path to write JSON report (default: ./in_gap_report.json)")
    parser.add_argument("items", nargs="+", help="Pairs of 'charge:path_to_EIGENVAL', e.g. '0:./q0/EIGENVAL' '+1:./q+1/EIGENVAL'")

    args = parser.parse_args()

    eigenval_paths: Dict[int, str] = {}
    for item in args.items:
        if ":" not in item:
            parser.error(f"Bad item '{item}'. Expected 'charge:path'.")
        charge_str, path = item.split(":", 1)
        try:
            charge = int(charge_str)
        except Exception:
            parser.error(f"Charge must be integer: got '{charge_str}'")
        eigenval_paths[charge] = path

    alignment = None
    if args.align:
        try:
            raw = json.loads(args.align)
            alignment = {int(k): float(v) for k, v in raw.items()}
        except Exception as e:
            parser.error(f"Could not parse --align JSON: {e}")

    report = detect_in_gap_states(
        eigenval_paths=eigenval_paths,
        bulk_vbm=args.bulk_vbm,
        bulk_cbm=args.bulk_cbm,
        alignment=alignment,
        scissor=args.scissor,
        gap_padding=args.gap_padding,
        output_json_path=args.out,
    )

    print(report["text_summary"])
    print(f"\nWrote {args.out}")
