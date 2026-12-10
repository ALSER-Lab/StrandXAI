#!/usr/bin/env python3
"""A strand-symmetric-by-design model on the Step 6A V2-B task.

"Conjoined" model (Zhou et al. 2021): the same B/C CNN backbone, but the network's output is
    f(x) = (g(x) + g(rc(x))) / 2
during training AND evaluation, so it is reverse-complement invariant by construction.
Same backbone and parameter count as B_undilated / C_dilated, so the only change is the design.

Applied in-process by replacing the 6A model builder, so src/ is unchanged. Outputs go to
$WORK/strandxai/outputs/step_06a_conjoined/<arch> (not the plain 6A dirs).

Usage (from the repo root, PYTHONPATH=src:review/2026-12_localization_and_strand_fixes/scripts, WORK set):
  rcdesign.py run  <step06a cli args...>          # train/attribute with the conjoined model
  rcdesign.py exec <script.py> <script args...>   # run a scoring script with the patch loaded
"""
import os, runpy, sys
from pathlib import Path

import torch
import strandxai.nn.dilated as dil
import strandxai.step06a.pipeline as pipe


class ConjoinedDilatedDNACNN(dil.DilatedDNACNN):
    """RC-invariant wrapper. One-hot is (N, 4, L) in ACGT order, so rc(x) = flip channels and positions."""

    def forward(self, x):
        # One pass over a stacked batch, so every layer runs once (Captum DeepLIFT requires it).
        # Order [h1, rc h1, h2, rc h2]: when DeepLIFT feeds [inputs; references], the first half of every
        # layer's batch is still the inputs and the second half their references, paired index by index.
        n = x.shape[0]
        if n % 2 == 0:
            h1, h2 = x[: n // 2], x[n // 2:]
            o = super().forward(torch.cat([h1, h1.flip([1, 2]), h2, h2.flip([1, 2])]))
            o1, o1r, o2, o2r = o.chunk(4)
            return 0.5 * torch.cat([o1 + o1r, o2 + o2r])
        o = super().forward(torch.cat([x, x.flip([1, 2])]))
        a, b = o.chunk(2)
        return 0.5 * (a + b)


def build_conjoined(config=None):
    return ConjoinedDilatedDNACNN(config)


dil.build_dilated_model = build_conjoined          # used lazily by xai.models.load_model
pipe.build_dilated_model = build_conjoined         # bound at import time in the 6A pipeline
_root = Path(os.environ["WORK"]) / "strandxai" / "outputs" / "step_06a_conjoined"
pipe.work_dir_for = lambda arch: _root / arch

if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "run":
        from strandxai.step06a.cli import main
        sys.argv = ["strandxai.step06a.cli", "run", *rest]
        sys.exit(main())
    elif mode == "exec":
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")
    else:
        sys.exit(__doc__)
