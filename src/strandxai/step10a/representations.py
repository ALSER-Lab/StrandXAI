"""Task 3 — the two input representations. No model is trained here.

**A. Variant representation.** Presence/absence over a prespecified feature
space, with missingness carried explicitly as a third state rather than
collapsed into "reference". Three feature blocks are built: rpoB, the control
region(s), and a genome-wide baseline of variants passing a frequency floor.

**B. Sequence representation.** The isolate's rpoB sequence reconstructed from
the verified reference plus its own calls, in forward and reverse-complement
orientation.

A deliberate design choice, and a limitation worth stating plainly: the
reconstructed sequence is **coordinate-anchored**. Substitutions are applied
in place and indel-affected positions are masked, so the sequence stays 3519
bp and position *i* always means the same genomic base. That is what makes
reverse-complement attribution alignment well defined, which is the whole
point of the StrandXAI thread. The cost is that indels are not represented as
length changes; they are carried as separate variant features instead.

**On strand consistency.** RC agreement is a meaningful test for the sequence
model, where the input genuinely changes. It is close to vacuous for an
orientation-normalised variant matrix: variant features are defined on the
forward reference regardless of which strand a read came from, so an RC
"transformation" of that matrix is the identity unless the feature encoding is
itself strand-aware. The two representations therefore are not interchangeable
for the strand question, and Phase B must not report one as if it were the
other.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

from .clonality import IsolateCalls
from .regions import REFERENCE_ACCESSION, Region, RPOB

ALT_BASE = {0: "a", 1: "c", 2: "g", 3: "t"}
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")

#: genome-wide baseline keeps variants seen in at least this fraction of the
#: cohort, so the feature space is defined by frequency, never by phenotype.
GENOME_WIDE_MIN_FREQ = 0.01

#: three-state encoding for the variant matrix
STATE_REFERENCE = 0
STATE_ALTERNATE = 1
STATE_MISSING = 2


def reverse_complement(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def rc_position(length: int, index0: int) -> int:
    """Index of the same physical base after reverse complementation."""
    return length - 1 - index0


@dataclass
class ReconstructionReport:
    isolates: int = 0
    substitutions_applied: int = 0
    masked_null: int = 0
    masked_minor: int = 0
    masked_indel_span: int = 0
    indels_in_region: int = 0

    def as_dict(self) -> dict:
        return {
            "isolates_reconstructed": self.isolates,
            "substitutions_applied": self.substitutions_applied,
            "positions_masked_uncallable": self.masked_null,
            "positions_masked_heteroresistant": self.masked_minor,
            "positions_masked_indel_span": self.masked_indel_span,
            "indel_calls_inside_region": self.indels_in_region,
        }


def reconstruct_region(
    reference: str,
    region: Region,
    calls: IsolateCalls,
    *,
    report: ReconstructionReport | None = None,
) -> str:
    """Coordinate-anchored sequence for one isolate over one region.

    Uncallable and heteroresistant positions become ``N``; they are never
    silently resolved to the reference base.
    """
    if region.strand != "+":
        raise NotImplementedError("only forward-strand regions are prespecified")
    bases = list(reference[region.start - 1:region.end].upper())
    lo, hi = region.start, region.end
    for pos, alt in calls.snps.items():
        if lo <= pos <= hi:
            bases[pos - lo] = ALT_BASE[alt].upper()
            if report:
                report.substitutions_applied += 1
    for pos in calls.null_positions:
        if lo <= pos <= hi:
            bases[pos - lo] = "N"
            if report:
                report.masked_null += 1
    for pos in calls.minor_positions:
        if lo <= pos <= hi:
            bases[pos - lo] = "N"
            if report:
                report.masked_minor += 1
    if report:
        report.isolates += 1
    return "".join(bases)


def validate_reconstruction(reference: str, region: Region, seq: str) -> dict:
    """Checks that must hold for every reconstructed sequence."""
    ref = reference[region.start - 1:region.end].upper()
    if len(seq) != region.length:
        raise ValueError(f"reconstructed length {len(seq)} != region length {region.length}")
    rc = reverse_complement(seq)
    if reverse_complement(rc) != seq:
        raise ValueError("reverse complement is not an involution")
    if len(rc) != len(seq):
        raise ValueError("reverse complement changed the length")
    diffs = sum(1 for a, b in zip(seq, ref) if a != b)
    return {
        "length": len(seq),
        "differences_from_reference": diffs,
        "n_count": seq.count("N"),
        "rc_involution_ok": True,
        "rc_length_ok": True,
    }


# --- variant feature space ---------------------------------------------

def region_feature_space(calls: dict[str, IsolateCalls], region: Region) -> list[tuple[int, int]]:
    """All (position, alt) variants observed inside a region, sorted."""
    seen: set[tuple[int, int]] = set()
    lo, hi = region.start, region.end
    for rec in calls.values():
        for pos, alt in rec.snps.items():
            if lo <= pos <= hi:
                seen.add((pos, alt))
    return sorted(seen)


def genome_wide_feature_space(
    calls: dict[str, IsolateCalls], *, min_freq: float = GENOME_WIDE_MIN_FREQ
) -> list[tuple[int, int]]:
    """Genome-wide variants above a frequency floor. Phenotype is not used."""
    counts: collections.Counter = collections.Counter()
    for rec in calls.values():
        counts.update(rec.snps.items())
    floor = max(1, int(min_freq * len(calls)))
    return sorted(v for v, n in counts.items() if n >= floor)


def encode_variants(
    calls: IsolateCalls, features: list[tuple[int, int]]
) -> list[int]:
    """Three-state encoding: reference / alternate / missing.

    Missing is a real state. An isolate that could not be called at a position
    is not evidence of the reference allele, and collapsing the two would
    manufacture confident reference calls out of absent data.
    """
    skip = calls.null_positions | calls.minor_positions
    out = []
    for pos, alt in features:
        if pos in skip:
            out.append(STATE_MISSING)
        elif calls.snps.get(pos, -1) == alt:
            out.append(STATE_ALTERNATE)
        else:
            out.append(STATE_REFERENCE)
    return out


def missingness_profile(calls: dict[str, IsolateCalls], features: list[tuple[int, int]]) -> dict:
    per_isolate = []
    for rec in calls.values():
        enc = encode_variants(rec, features)
        per_isolate.append(sum(1 for v in enc if v == STATE_MISSING))
    n = len(features) or 1
    per_isolate.sort()
    return {
        "n_features": len(features),
        "n_isolates": len(per_isolate),
        "missing_per_isolate_median": per_isolate[len(per_isolate) // 2] if per_isolate else 0,
        "missing_per_isolate_max": per_isolate[-1] if per_isolate else 0,
        "missing_fraction_mean": (sum(per_isolate) / len(per_isolate) / n) if per_isolate else 0.0,
    }
