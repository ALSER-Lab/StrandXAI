"""Step 8 — final scientific validation: falsification tests and audits."""

from strandxai.step08.leakage import audit_split_leakage, map_reads, regroup_by_locus
from strandxai.step08.validation import (
    matched_subsamples,
    strand_pipeline_falsification,
    stratified_rc_report,
)

__all__ = ["audit_split_leakage", "map_reads", "matched_subsamples", "regroup_by_locus",
           "strand_pipeline_falsification", "stratified_rc_report"]
