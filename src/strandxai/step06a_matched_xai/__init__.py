"""Step 6A Matched XAI: localization on the fixed-epoch B/C checkpoints.

Importing ``strandxai.nn`` first applies the ROCm BLAS workaround before torch
is used on the GPU.
"""

import strandxai.nn  # noqa: F401
