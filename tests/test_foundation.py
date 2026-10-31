"""Foundation-model integration: tokenization, editing, and resolution honesty.

The riskiest assumptions in Step 6B are about *units*. A 6-mer tokenizer and a
base-resolution CNN do not measure the same thing, and a stale tokenization
after a one-base edit would be silently wrong. These tests pin both.

Tests needing the checkpoint skip when it is not cached, so the suite still
runs on a machine without the model.
"""

from __future__ import annotations

import numpy as np
import pytest

from strandxai.foundation.tokenization import (
    TokenMap,
    build_token_map,
    project_tokens_to_nucleotides,
    token_resolution_ceiling,
)


class _FakeKmerTokenizer:
    """Non-overlapping 6-mers with single-base remainder, like NT v2."""

    all_special_tokens = ["<cls>"]

    def __call__(self, sequence, add_special_tokens=True):
        tokens = []
        i = 0
        while i + 6 <= len(sequence):
            tokens.append(sequence[i : i + 6])
            i += 6
        tokens.extend(sequence[i:])
        if add_special_tokens:
            tokens = ["<cls>"] + tokens
        return {"input_ids": tokens}

    def convert_ids_to_tokens(self, ids):
        return list(ids)


@pytest.fixture
def tokenizer():
    return _FakeKmerTokenizer()


def test_token_map_covers_every_nucleotide_exactly_once(tokenizer):
    sequence = "ACGT" * 40  # 160 nt: 26 six-mers + 4 singles
    token_map = build_token_map(tokenizer, sequence)
    covered = sorted(
        position
        for span in token_map.spans if span is not None
        for position in range(span[0], span[1])
    )
    assert covered == list(range(len(sequence)))


def test_special_tokens_carry_no_genomic_span(tokenizer):
    token_map = build_token_map(tokenizer, "ACGTAC")
    assert token_map.spans[0] is None, "<cls> must not own nucleotides"
    assert token_map.tokens[0] == "<cls>"


def test_token_lookup_round_trips(tokenizer):
    sequence = "ACGTTGCA" + "AT" * 10
    token_map = build_token_map(tokenizer, sequence)
    for position in range(len(sequence)):
        index = token_map.token_for_position(position)
        start, end = token_map.spans[index]
        assert start <= position < end


def test_tokens_for_span_covers_a_motif(tokenizer):
    """An 8 bp motif never fits one 6-mer — it always touches two or three."""
    sequence = "A" * 60
    token_map = build_token_map(tokenizer, sequence)
    for start in range(0, 40):
        touched = token_map.tokens_for_span(start, start + 8)
        assert len(touched) in (2, 3), (start, touched)


def test_projection_preserves_total_attribution(tokenizer):
    sequence = "ACGTAC" * 5
    token_map = build_token_map(tokenizer, sequence)
    attribution = np.arange(len(token_map.spans), dtype=float)
    projected = project_tokens_to_nucleotides(attribution, token_map)
    genomic_total = sum(
        v for v, s in zip(attribution, token_map.spans) if s is not None
    )
    assert projected.sum() == pytest.approx(genomic_total)


def test_projection_spreads_a_token_uniformly(tokenizer):
    token_map = build_token_map(tokenizer, "ACGTAC")
    attribution = np.array([0.0, 6.0])  # <cls>, one 6-mer
    projected = project_tokens_to_nucleotides(attribution, token_map)
    assert np.allclose(projected, 1.0), "6 units over 6 bases"


def test_projection_rejects_a_length_mismatch(tokenizer):
    token_map = build_token_map(tokenizer, "ACGTAC")
    with pytest.raises(ValueError, match="tokens"):
        project_tokens_to_nucleotides(np.zeros(99), token_map)


def test_token_map_rejects_a_tokenizer_that_drops_sequence(tokenizer):
    class Lossy(_FakeKmerTokenizer):
        def __call__(self, sequence, add_special_tokens=True):
            return {"input_ids": ["<cls>", sequence[:6]]}

    with pytest.raises(ValueError, match="cover"):
        build_token_map(Lossy(), "ACGTACGT")


def test_resolution_ceiling_is_below_one_and_quantified(tokenizer):
    """The headline methodological number: token attribution cannot reach 1.0."""
    sequence = "A" * 150
    token_map = build_token_map(tokenizer, sequence)
    mask = np.zeros(150, dtype=np.int8)
    mask[20:28] = 1   # motif A
    mask[40:48] = 1   # motif B
    ceiling = token_resolution_ceiling(token_map, mask, k=16)
    assert 0.0 < ceiling < 1.0
    # Hand-computed for this layout: the densest evidence token is fully
    # covered (6/6), the next two contribute 4/6 each, so the best 16
    # nucleotides contain 14 evidence positions.
    assert ceiling == pytest.approx(14 / 16)


def test_resolution_ceiling_is_a_real_upper_bound(tokenizer):
    """No token-level attribution may exceed it.

    An earlier version ordered evidence tokens positionally rather than by
    density and could be beaten by real attributions, which makes it not a
    bound at all. This checks the property directly against many random
    token-level maps.
    """
    from strandxai.xai.localization import precision_at_k

    rng = np.random.default_rng(0)
    sequence = "A" * 150
    token_map = build_token_map(tokenizer, sequence)
    mask = np.zeros(150, dtype=np.int8)
    mask[20:28] = 1
    mask[40:48] = 1
    ceiling = token_resolution_ceiling(token_map, mask, k=16)
    for _ in range(200):
        token_values = rng.normal(size=len(token_map.spans))
        projected = project_tokens_to_nucleotides(token_values, token_map)
        assert precision_at_k(np.abs(projected), mask, 16) <= ceiling + 1e-9


def test_resolution_ceiling_is_undefined_without_evidence(tokenizer):
    token_map = build_token_map(tokenizer, "A" * 60)
    assert np.isnan(token_resolution_ceiling(token_map, np.zeros(60, dtype=np.int8), k=16))


# --------------------------------------------------- real model (optional)

def _model_cached() -> bool:
    import os
    from pathlib import Path

    home = os.environ.get("HF_HOME")
    if not home:
        return False
    return any(
        Path(home).glob(
            "hub/models--InstaDeepAI--nucleotide-transformer-v2-50m-multi-species/snapshots/*/model.safetensors"
        )
    )


real_model = pytest.mark.skipif(
    not _model_cached(), reason="Nucleotide Transformer weights not cached"
)


@real_model
def test_real_tokenizer_is_a_six_mer_splitter():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        revision="81b29e5786726d891dbf929404ef20adca5b36f1", trust_remote_code=True)
    token_map = build_token_map(tok, "ACGTAC" * 25)
    widths = {end - start for span in token_map.spans if span is not None
              for start, end in [span]}
    assert widths == {6}


@real_model
def test_a_one_base_edit_changes_the_tokenization():
    """Why every perturbation must retokenize rather than reuse a cached map."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        revision="81b29e5786726d891dbf929404ef20adca5b36f1", trust_remote_code=True)
    original = "ACGTTG" + "AAAAAA" * 4
    edited = "ACGTTC" + "AAAAAA" * 4  # one base changed
    assert tok(original)["input_ids"] != tok(edited)["input_ids"]


@real_model
def test_one_hot_round_trip_preserves_the_sequence():
    from strandxai.foundation.model import decode_one_hot
    from strandxai.nn.dataset import encode_one_hot

    sequences = ["ACGTTGCA" + "AT" * 20, "TGACCATG" + "GC" * 20]
    recovered = decode_one_hot(encode_one_hot(sequences, len(sequences[0])).numpy())
    assert recovered == sequences


@real_model
def test_all_zero_column_decodes_to_n_not_a_base():
    """A zero one-hot column is not a nucleotide and must not look like 'A'."""
    from strandxai.foundation.model import decode_one_hot

    zeros = np.zeros((1, 4, 12), dtype=np.float32)
    assert set(decode_one_hot(zeros)[0]) == {"N"}
