"""Step 6A-FixedEpoch: B vs C under an identical, fixed training budget.

Separate from ``strandxai.step06a`` so that Step 6A's code, outputs and
behaviour are untouched. Importing ``strandxai.nn`` first applies the ROCm BLAS
workaround before torch is used.
"""

import strandxai.nn  # noqa: F401  (ROCm hipBLASLt workaround, must precede torch use)
