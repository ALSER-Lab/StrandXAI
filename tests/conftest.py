"""Shared fixtures.

The full benchmark is generated once per test session: it takes a couple of
seconds, and every structural test should see the same data the CLI writes.
"""

import json
from pathlib import Path

import pytest

from strandxai.data.synthetic import SyntheticConfig, generate_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config() -> SyntheticConfig:
    payload = json.loads((REPO_ROOT / "configs" / "synthetic_v1.json").read_text())
    return SyntheticConfig.from_dict(payload)


@pytest.fixture(scope="session")
def dataset(config):
    records, metadata = generate_dataset(config)
    return records, metadata


@pytest.fixture(scope="session")
def records(dataset):
    return dataset[0]


@pytest.fixture(scope="session")
def small_config() -> SyntheticConfig:
    """A fast config for tests that regenerate data repeatedly."""
    return SyntheticConfig(lengths=(60,), n_per_length=40, seed=7)
