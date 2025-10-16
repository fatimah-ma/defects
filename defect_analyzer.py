"""
defect_analysis.py
------------------
Reusable helpers for analyzing VASP defect calculations (geom_opt & rattled)
with neighbor-based symmetry descriptors via pymatgen.

Key features


Requirements
- pandas
- pymatgen

Author: (you)
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from glob import glob
from dataclasses import dataclass, field
import pandas as pd
from pymatgen.core import Structure, Molecule, Site
from pymatgen.symmetry.analyzer import PointGroupAnalyzer
from pymatgen.io.vasp import Vasprun

import yaml

# ------------------------------
# Utility: neighbor counting
# ------------------------------

def neighbor_counter(neighbors: Iterable[Site]) -> Dict[str, int]:
    """Count neighbor species by *element symbol* (e.g., 'As', 'Te').
    Pass a custom function with the same signature to tweak behavior.
    """
    counts: Dict[str, int] = {}
    for s in neighbors:
        # s.specie may be Element or Specie; cast to symbol
        sym = getattr(s.specie, "symbol", str(s.specie))
        counts[sym] = counts.get(sym, 0) + 1
    return counts

def get_bond_lengths(neighbors: Iterable[Site], center: Site) -> List[float]:
    """Get bond lengths from center to each neighbor."""
    return [center.distance(n) for n in neighbors]

# ------------------------------
# Core analysis helpers
# ------------------------------

def analyze_defect_environment(
    structure: Structure,
    center_species: str,
    center_index: int = -1,
    center_site: Optional[Site] = None,
    cutoff: float = 3.1,
    pga_kwargs: Optional[dict] = None,
) -> Dict[str, Union[str, int, Dict[str, int]]]:
    """Compute neighbor descriptors around a selected center in a Structure.

    Parameters
    ----------
    structure : Structure
        Pymatgen Structure to analyze.
    center_species : str
        Element symbol for constructing the temporary Site center 
    center_index : int, default -1
        Which site in the structure to use as the center position (default: last).
        Ignored if center_site is provided.
    center_site : Optional[Site]
        If provided, use this Site as the center (overrides index/species).
    cutoff : float, default 3.1
        Neighbor cutoff radius (angstrom).
    pga_kwargs : Optional[dict]
        Extra kwargs to pass to PointGroupAnalyzer.

    Returns
    -------
    dict with keys: 'point_group', 'num_neighbors', 'neighbors_elements', 'bond_lengths'
    """
    if center_site is None:
        coords = structure[center_index].coords
        center_site = Site(center_species or structure[center_index].specie, coords)

    neighbors = structure.get_neighbors(center_site, cutoff)
    molecule = Molecule.from_sites(neighbors)
    pga = PointGroupAnalyzer(molecule, **(pga_kwargs or {}))
    elem_count = neighbor_counter(neighbors)
    bond_lengths = get_bond_lengths(neighbors, center_site)

    return {
        "point_group": pga.sch_symbol,
        "num_neighbors": len(neighbors),
        "neighbors_elements": elem_count,
        "bond_lengths": bond_lengths,
    }

def parse_vasprun(vasprun_path: str) -> Optional[Tuple[float, Structure]]:
    """Parse a vasprun.xml and return (final_energy, final_structure) if converged.
    Returns None if missing, not parseable, or not converged.
    """
    if not os.path.exists(vasprun_path):
        return None
    try:
        vr = Vasprun(vasprun_path, parse_dos=False, parse_eigen=False)
    except Exception as e:
        print(f"Error parsing {vasprun_path}: {e}")
        return None
    if not vr.converged:
        print(f"Calculation not converged in {os.path.dirname(vasprun_path)}")
        return None
    return vr.final_energy, vr.final_structure

def analyze_defect_run(
    dir_path: str,
    center_species: str,
    center_index: int = -1,
    cutoff: float = 3.1,
    pga_kwargs: Optional[dict] = None,
) -> Optional[Dict[str, Union[str, int, Dict[str, int], float]]]:
    """Analyze a calculation directory containing a vasprun.xml.

    Returns
    -------
    dict with 'point_group', 'num_neighbors', 'neighbors_elements', 'bond_lengths', 'energy'
    or None if missing/unconverged.
    """
    vasprun_path = os.path.join(dir_path, "vasprun.xml")
    parsed = parse_vasprun(vasprun_path)
    if parsed is None:
        return None
    energy, final_structure = parsed
    desc = analyze_defect_environment(
        final_structure,
        center_species=center_species,
        center_index=center_index,
        cutoff=cutoff,
        pga_kwargs=pga_kwargs,
    )
    desc["energy"] = energy
    return desc


# =============================================================================
# Comparison
# =============================================================================

def _neighbors_equal(a: Optional[Dict[str, int]], b: Optional[Dict[str, int]]) -> bool:
    if a is None or b is None:
        return a == b
    return dict(a) == dict(b)


def compare_defect_structures(
    a: Optional[Dict[str, Any]],
    b: Optional[Dict[str, Any]],
    energy_atol: float = 1e-5,
    keys: Sequence[str] = ("point_group", "num_neighbors", "neighbors_elements"),
) -> Tuple[bool, Tuple[str, ...]]:
    diffs: List[str] = []

    def get(d: Optional[dict], k: str):
        return None if d is None else d.get(k, None)

    for key in keys:
        va = get(a, key)
        vb = get(b, key)
        if key == "neighbors_elements":
            same = _neighbors_equal(va, vb)
        else:
            same = (va == vb)
        if not same:
            diffs.append(key)
    return (len(diffs) == 0, tuple(diffs))


# =============================================================================
# SNB-distortions analyzer
# =============================================================================



def parse_snb_yaml(yaml_path: str) -> Dict[str, float]:
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f) or {}
    distortions = data.get("distortions", {}) or {}
    out: Dict[str, float] = {}
    for k, v in distortions.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    for k in ("Unperturbed", "Rattled"):
        if k in data:
            try:
                out[k] = float(data[k])
            except (TypeError, ValueError):
                pass
    return out


def pick_best_snb_candidate(charge_dir: str) -> Optional[Dict[str, Any]]:
    yaml_files = sorted(glob(os.path.join(charge_dir, "*.yaml")))
    if not yaml_files:
        return None
    yaml_path = yaml_files[0]
    candidates = parse_snb_yaml(yaml_path)
    if not candidates:
        return None
    label, energy = min(candidates.items(), key=lambda kv: kv[1])

    if label == "Unperturbed":
        best_dirname = "Unperturbed"
    elif label == "Rattled":
        best_dirname = "Rattled"
    else:
        try:
            frac = float(label)
            best_dirname = f"Bond_Distortion_{frac*100.0:.1f}%"
        except Exception:
            best_dirname = label

    full_dir = os.path.join(charge_dir, best_dirname)
    return {
        "label": best_dirname,
        "directory": full_dir
    }
