"""Prespecified genomic regions, fixed before any representation was built.

rpoB coordinates are taken from the RefSeq H37Rv annotation (GCF_000195955.2)
and are validated at run time against the reference sequence itself: the span
must be a whole number of codons, start on a valid start codon, end on a stop
codon, contain no internal stop, and place aspartate at codon 435, histidine
at 445 and serine at 450 -- the three codons the WHO catalogue names most
often for rifampicin. That check ties the coordinates, the reference and the
catalogue's codon numbering together, so a silent off-by-one cannot survive.

The control region is chosen by a deterministic, phenotype-blind rule:
forward-strand CDS, length within +/-20% of rpoB, absent from the WHO v2
catalogue for **every** drug, not PE/PPE, a valid ORF -- then the candidate
whose GC content is closest to rpoB's. That rule selects dnaE1; narG is kept
as a declared secondary control so the result does not rest on one region.
"""

from __future__ import annotations

from dataclasses import dataclass

REFERENCE_ACCESSION = "NC_000962.3"
REFERENCE_LENGTH = 4411532
ANNOTATION = "RefSeq GCF_000195955.2_ASM19595v2"


@dataclass(frozen=True)
class Region:
    name: str
    locus_tag: str
    start: int   # 1-based inclusive
    end: int     # 1-based inclusive
    strand: str
    role: str

    @property
    def length(self) -> int:
        return self.end - self.start + 1


RPOB = Region("rpoB", "Rv0667", 759807, 763325, "+", "target")
CONTROL_PRIMARY = Region("dnaE1", "Rv1547", 1747694, 1751248, "+", "control")
CONTROL_SECONDARY = Region("narG", "Rv1161", 1287328, 1291026, "+", "control")
REGIONS = (RPOB, CONTROL_PRIMARY, CONTROL_SECONDARY)

#: Rifampicin resistance-determining region, Mtb codon numbering.
RRDR_CODONS = (426, 452)
#: Codons whose identity the coordinate check pins down.
SENTINEL_CODONS = {435: "D", 445: "H", 450: "S"}

START_CODONS = ("ATG", "GTG", "TTG")
STOP_CODONS = ("TAA", "TAG", "TGA")

_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {
    a + b + c: _AAS[i]
    for i, (a, b, c) in enumerate((a, b, c) for a in _BASES for b in _BASES for c in _BASES)
}


def translate(seq: str) -> str:
    return "".join(CODON_TABLE.get(seq[i:i + 3], "X") for i in range(0, len(seq) - 2, 3))


def codon_to_genome(region: Region, codon: int) -> tuple[int, int, int]:
    """1-based genomic positions of a codon's three bases (forward strand)."""
    if region.strand != "+":
        raise NotImplementedError("only forward-strand regions are prespecified here")
    first = region.start + (codon - 1) * 3
    return first, first + 1, first + 2


def validate_rpob(reference: str) -> dict:
    """Check the rpoB coordinates against the reference. Raises on mismatch."""
    if len(reference) != REFERENCE_LENGTH:
        raise ValueError(f"reference length {len(reference)} != {REFERENCE_LENGTH}")
    sub = reference[RPOB.start - 1:RPOB.end].upper()
    problems = []
    if len(sub) % 3:
        problems.append("span is not a whole number of codons")
    if sub[:3] not in START_CODONS:
        problems.append(f"first codon {sub[:3]} is not a start codon")
    if sub[-3:] not in STOP_CODONS:
        problems.append(f"last codon {sub[-3:]} is not a stop codon")
    prot = translate(sub)
    if prot[:-1].count("*"):
        problems.append("internal stop codon present")
    for codon, aa in SENTINEL_CODONS.items():
        got = prot[codon - 1]
        if got != aa:
            problems.append(f"codon {codon} is {got}, expected {aa}")
    if problems:
        raise ValueError("rpoB coordinate validation failed: " + "; ".join(problems))
    return {
        "region": RPOB.name,
        "locus_tag": RPOB.locus_tag,
        "span": f"{REFERENCE_ACCESSION}:{RPOB.start}-{RPOB.end}",
        "strand": RPOB.strand,
        "length_bp": len(sub),
        "codons": len(prot),
        "start_codon": sub[:3],
        "stop_codon": sub[-3:],
        "internal_stops": prot[:-1].count("*"),
        "sentinel_codons": {str(k): prot[k - 1] for k in SENTINEL_CODONS},
        "rrdr_codons": list(RRDR_CODONS),
        "annotation_source": ANNOTATION,
    }
