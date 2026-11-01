"""Real sequencing-read datasets and QC for StrandXAI (Step 7)."""

from strandxai.real_reads.datasets import build_controlled_dataset, build_species_dataset
from strandxai.real_reads.fastq import Read, iter_fastq, quality_statistics

__all__ = ["Read", "build_controlled_dataset", "build_species_dataset",
           "iter_fastq", "quality_statistics"]
