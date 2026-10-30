"""Step 6A: resolving the receptive-field confound left open by Step 5."""

from strandxai.step06a.counterfactuals import CONDITIONS, build_counterfactuals
from strandxai.step06a.pipeline import ARCHITECTURES, run_architecture

__all__ = ["ARCHITECTURES", "CONDITIONS", "build_counterfactuals", "run_architecture"]
