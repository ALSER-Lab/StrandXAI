"""Independent structural evidence: rifampicin contact residues in Mtb RpoB.

This axis is deliberately chosen because it shares **no observations** with the
CRyPTIC phenotype data or the WHO catalogue. It comes from X-ray
crystallography of the M. tuberculosis RNA polymerase initiation complex bound
to rifampicin (PDB 5UHB, Lin et al., Mol Cell 2017). A residue is "in contact"
if any of its heavy atoms lies within a cutoff of any rifampicin heavy atom.

It is evidence about where the drug physically binds, NOT evidence that a
mutation at that residue causes resistance, and not a resistance label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

LIGAND_COMP_ID = "RFP"  # rifampicin
DEFAULT_CUTOFFS = (4.0, 4.5, 5.0)


@dataclass(frozen=True)
class Atom:
    chain: str
    comp_id: str
    seq_id: int
    atom_id: str
    element: str
    x: float
    y: float
    z: float


def parse_atom_site(cif_path) -> list[Atom]:
    """Minimal mmCIF _atom_site loop parser (no external dependency)."""
    atoms: list[Atom] = []
    cols: list[str] = []
    in_loop = False
    in_atoms = False
    with open(cif_path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("loop_"):
                in_loop, in_atoms, cols = True, False, []
                continue
            if in_loop and s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1].split()[0])
                in_atoms = True
                continue
            if in_atoms and (not s or s.startswith("#") or s.startswith("_") or s.startswith("loop_")):
                in_loop = in_atoms = False
                cols = []
                if s.startswith("loop_"):
                    in_loop = True
                continue
            if not in_atoms:
                continue
            parts = s.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            if rec.get("group_PDB") not in ("ATOM", "HETATM"):
                continue
            if rec.get("type_symbol") == "H":
                continue
            try:
                seq = int(rec.get("auth_seq_id", rec.get("label_seq_id", "0")))
            except ValueError:
                continue
            try:
                atoms.append(
                    Atom(
                        chain=rec.get("auth_asym_id", rec.get("label_asym_id", "?")),
                        comp_id=rec.get("auth_comp_id", rec.get("label_comp_id", "?")),
                        seq_id=seq,
                        atom_id=rec.get("auth_atom_id", rec.get("label_atom_id", "?")),
                        element=rec.get("type_symbol", "?"),
                        x=float(rec["Cartn_x"]), y=float(rec["Cartn_y"]), z=float(rec["Cartn_z"]),
                    )
                )
            except (KeyError, ValueError):
                continue
    return atoms


def contact_residues(atoms: list[Atom], cutoff: float) -> dict[str, list[int]]:
    """Residues with a heavy atom within `cutoff` angstrom of rifampicin."""
    lig = [a for a in atoms if a.comp_id == LIGAND_COMP_ID]
    if not lig:
        raise ValueError(f"ligand {LIGAND_COMP_ID} not present in structure")
    prot = [a for a in atoms if a.comp_id != LIGAND_COMP_ID and len(a.comp_id) == 3]
    c2 = cutoff * cutoff
    hits: dict[str, set[int]] = {}
    for a in prot:
        for b in lig:
            dx, dy, dz = a.x - b.x, a.y - b.y, a.z - b.z
            if dx * dx + dy * dy + dz * dz <= c2:
                hits.setdefault(a.chain, set()).add(a.seq_id)
                break
    return {c: sorted(v) for c, v in sorted(hits.items())}


def ligand_count(atoms: list[Atom]) -> int:
    return len({(a.chain, a.seq_id) for a in atoms if a.comp_id == LIGAND_COMP_ID})


def min_distance(atoms: list[Atom], chain: str, seq_id: int) -> float:
    lig = [a for a in atoms if a.comp_id == LIGAND_COMP_ID]
    res = [a for a in atoms if a.chain == chain and a.seq_id == seq_id and a.comp_id != LIGAND_COMP_ID]
    best = math.inf
    for a in res:
        for b in lig:
            d = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
            best = min(best, d)
    return best
