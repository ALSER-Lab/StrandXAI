"""Task 4 — frozen reference annotation and the explanation-evaluation frame.

The WHO 2nd edition is frozen as the versioned reference annotation because
the 3rd edition's graded mutation list (Web Annex B) was not retrievable at
Step 9A. Freezing means: a named catalogue version, pinned in every output.

It is a **reference annotation, not independent validation**. Step 9A
established that CRyPTIC observations are inside the WHO evidence base, so
agreement between a CRyPTIC-trained model's explanations and WHO grades is
partly self-agreement. Nothing in this module may be described as independent
validation on CRyPTIC.

Three annotation axes are kept separate rather than merged into one score:

1. ``who``       - WHO v2 statistical association grade (circular w.r.t. CRyPTIC)
2. ``card``      - CARD curated variant model (independent document, overlap
                   with the WHO literature unknown and unquantified)
3. ``structure`` - rifampicin contact residues measured by X-ray
                   crystallography (PDB 5UHB). Independent of every TB cohort,
                   but it reports drug proximity, NOT resistance.

The structural axis deliberately does not cover the two most common
resistance codons: S450 lies 7.5 A from the drug and H445 11.7 A. Treating
structural contact as a resistance ground truth would therefore mark the
single most important explanation a model could give as an error. That is the
concrete reason the four categories below must not be collapsed.
"""

from __future__ import annotations

import collections
import csv
import re
from dataclasses import dataclass

from .regions import RPOB, Region, codon_to_genome

CATALOGUE_NAME = "WHO-UCN-GTB-PCI-2023.5"
CATALOGUE_VERSION = "2.0"
CATALOGUE_EDITION = "WHO Catalogue of mutations in MTBC, 2nd edition (2023-11-14)"
CATALOGUE_SOURCE = "tbdb WHO v2 export"
CATALOGUE_SUPERSEDED_BY = (
    "WHO 3rd edition (2026-10-30). Its Graded Mutation List (Web Annex B, "
    "DOI 10.2471/B09960) returned HTTP 404 at Step 9A, so it cannot be used "
    "for specific mutation grades."
)

GRADED_ASSOCIATED = "GRADED_ASSOCIATED"
GRADED_NOT_ASSOCIATED = "GRADED_NOT_ASSOCIATED"
NOT_EVALUABLE = "NOT_EVALUABLE"

#: WHO v2 confidence strings, mapped to the three reportable buckets.
_WHO_BUCKET = {
    "Assoc w R": GRADED_ASSOCIATED,
    "Assoc w R - Interim": GRADED_ASSOCIATED,
    "Not assoc w R": GRADED_NOT_ASSOCIATED,
    "Not assoc w R - Interim": GRADED_NOT_ASSOCIATED,
    "Uncertain significance": NOT_EVALUABLE,
    "": NOT_EVALUABLE,
}

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
    "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
    "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
    "Tyr": "Y", "Val": "V", "Ter": "*",
}

_P_RE = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\?|fs|=)")
_C_SUB_RE = re.compile(r"^c\.(-?\d+)([acgtACGT])>([acgtACGT])$")


@dataclass(frozen=True)
class CatalogueEntry:
    gene: str
    mutation: str
    drug: str
    confidence: str
    bucket: str
    codon: int | None
    genome_positions: tuple[int, ...]


def who_bucket(confidence: str) -> str:
    return _WHO_BUCKET.get((confidence or "").strip(), NOT_EVALUABLE)


def hgvs_to_genome(mutation: str, region: Region = RPOB) -> tuple[int | None, tuple[int, ...]]:
    """Map an HGVS entry on a forward-strand CDS to genomic coordinates.

    Protein changes map to the three bases of the codon; coding nucleotide
    changes map to one base; upstream (negative) positions map relative to the
    start codon. Anything else returns no coordinates rather than a guess.
    """
    if region.strand != "+":
        raise NotImplementedError("only forward-strand regions are prespecified")
    m = _P_RE.match(mutation)
    if m:
        codon = int(m.group(2))
        return codon, codon_to_genome(region, codon)
    m = _C_SUB_RE.match(mutation)
    if m:
        c = int(m.group(1))
        if c > 0:
            pos = region.start + c - 1
            return (c + 2) // 3, (pos,)
        # HGVS upstream numbering has no zero: c.-1 is the base before the A of
        # the start codon.
        return None, (region.start + c,)
    return None, ()


def load_catalogue(path, *, gene: str = "rpoB", drug: str = "rifampicin") -> list[CatalogueEntry]:
    out: list[CatalogueEntry] = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["Gene"] != gene or r["drug"] != drug:
                continue
            conf = (r.get("confidence") or "").strip()
            codon, pos = hgvs_to_genome(r["Mutation"])
            out.append(CatalogueEntry(
                gene=r["Gene"], mutation=r["Mutation"], drug=r["drug"],
                confidence=conf, bucket=who_bucket(conf), codon=codon,
                genome_positions=pos,
            ))
    return out


def catalogue_summary(entries: list[CatalogueEntry]) -> dict:
    buckets = collections.Counter(e.bucket for e in entries)
    conf = collections.Counter(e.confidence or "(blank)" for e in entries)
    mapped = sum(1 for e in entries if e.genome_positions)
    codons = sorted({e.codon for e in entries if e.codon})
    assoc_codons = sorted({e.codon for e in entries
                           if e.codon and e.bucket == GRADED_ASSOCIATED})
    return {
        "catalogue_name": CATALOGUE_NAME,
        "catalogue_version": CATALOGUE_VERSION,
        "catalogue_edition": CATALOGUE_EDITION,
        "source": CATALOGUE_SOURCE,
        "superseded_by": CATALOGUE_SUPERSEDED_BY,
        "independent_validation_on_cryptic": False,
        "entries": len(entries),
        "by_bucket": dict(buckets),
        "by_confidence": dict(conf),
        "entries_mapped_to_genome": mapped,
        "entries_unmapped": len(entries) - mapped,
        "distinct_codons": len(codons),
        "codons_with_an_associated_grade": assoc_codons,
    }


def card_codons(card_json_path, model_id: str = "1237") -> tuple[set[str], set[int]]:
    """CARD rpoB variant-model SNPs, as labels and as codon numbers."""
    import json
    d = json.load(open(card_json_path))
    snps = d[model_id]["model_param"]["snp"]["param_value"]
    labels = set(snps.values())
    codons = {int(re.search(r"(\d+)", s).group(1)) for s in labels if re.search(r"\d+", s)}
    return labels, codons


# --- model-independent candidate set ------------------------------------

def candidate_variant_set(observed: list[tuple[int, int]], regions: tuple[Region, ...]) -> dict:
    """Partition observed variants into prespecified evaluation regions.

    The candidate set is fixed by genomic region and by the release's own
    quality rule, both decided before any model exists. It does not depend on
    what a model attends to, so the denominator of an explanation-error rate
    cannot move with the model.
    """
    out: dict[str, list[tuple[int, int]]] = {r.name: [] for r in regions}
    out["other"] = []
    for pos, alt in observed:
        placed = False
        for r in regions:
            if r.start <= pos <= r.end:
                out[r.name].append((pos, alt))
                placed = True
                break
        if not placed:
            out["other"].append((pos, alt))
    return out


#: The four questions that must be reported separately. Collapsing them is the
#: failure mode Step 9A warned about.
EVALUATION_CATEGORIES = {
    "1_association": {
        "question": "Is this mutation statistically associated with resistance?",
        "evidence": "WHO v2 grade (and CARD as a second curated opinion)",
        "independent_of_cryptic": False,
        "measurable_now": True,
        "readout": "GRADED_ASSOCIATED / GRADED_NOT_ASSOCIATED / NOT_EVALUABLE, "
                   "with the NOT_EVALUABLE count always reported as its own denominator",
    },
    "2_model_reliance": {
        "question": "Does the model actually use this mutation?",
        "evidence": "attribution magnitude plus occlusion/counterfactual response, "
                    "measured on the model itself",
        "independent_of_cryptic": True,
        "measurable_now": True,
        "readout": "per-variant attribution and the prediction change when the variant "
                   "is reverted to the reference allele; this is a property of the model, "
                   "not of biology, and must never be reported as evidence of causality",
    },
    "3_causality": {
        "question": "Does this mutation cause resistance?",
        "evidence": "allelic exchange or equivalent functional experiments",
        "independent_of_cryptic": True,
        "measurable_now": False,
        "readout": "NOT MEASURABLE in this project. No retrievable per-variant functional "
                   "dataset was identified. The structural axis (PDB 5UHB) measures drug "
                   "proximity, which is necessary context but is not causality: S450 and "
                   "H445, the two commonest resistance codons, are 7.5 A and 11.7 A from "
                   "the drug and are not contacts.",
    },
    "4_explanation_reliability": {
        "question": "Is the explanation internally consistent and stable?",
        "evidence": "reverse-complement agreement, operator variability, repeat stability",
        "independent_of_cryptic": True,
        "measurable_now": True,
        "readout": "the StrandXAI measures from Steps 3-8, computed on the sequence model; "
                   "near-vacuous on an orientation-normalised variant matrix",
    },
}
