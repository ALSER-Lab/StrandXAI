"""Three model families for Step 10B.

1. **Transparent rules.** Two of them, deliberately. A catalogue-free rule
   (any SNV inside the RRDR) and a WHO-catalogue rule. The catalogue rule is
   the clinically standard predictor and belongs in the comparison, but it
   carries a circularity caveat: WHO grades were derived in part from CRyPTIC
   observations (Step 9A), so scoring it on CRyPTIC phenotypes is not a fully
   independent test. The RRDR rule has no such dependency and is the honest
   floor.

2. **Variant models.** L2 logistic regression and histogram gradient boosting
   over orientation-normalised variant features.

3. **Sequence CNN** over the reconstructed rpoB sequence, trained with and
   without reverse-complement augmentation.

A note that governs how results may be read: the variant representation is
orientation-normalised, so reverse-complement consistency is near-vacuous for
families 1 and 2 and is only a meaningful test for family 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..step10a import evidence as ev
from ..step10a import regions as rg

# --- family 1: transparent rules ---------------------------------------

def rrdr_positions() -> set[int]:
    lo = rg.codon_to_genome(rg.RPOB, rg.RRDR_CODONS[0])[0]
    hi = rg.codon_to_genome(rg.RPOB, rg.RRDR_CODONS[1])[2]
    return set(range(lo, hi + 1))


def who_resistance_positions(catalogue_path) -> set[int]:
    """Genomic positions of rpoB entries graded 'associated with resistance'."""
    out: set[int] = set()
    for e in ev.load_catalogue(catalogue_path):
        if e.bucket == ev.GRADED_ASSOCIATED:
            out.update(e.genome_positions)
    return out


def rule_predict(variant_rows, vocab_positions: np.ndarray,
                 target_positions: set[int]) -> np.ndarray:
    """Predict resistant iff the isolate carries a variant at a target position."""
    target = np.zeros(int(vocab_positions.max()) + 2 if len(vocab_positions) else 1,
                      dtype=bool)
    flags = np.array([p in target_positions for p in vocab_positions], dtype=bool)
    out = np.zeros(len(variant_rows), dtype=np.int8)
    for i, row in enumerate(variant_rows):
        if row.size and flags[row].any():
            out[i] = 1
    return out


# --- family 2: variant models ------------------------------------------

@dataclass
class FeatureSpec:
    """Which feature blocks a variant model uses. Selection is fold-local."""
    use_rpob: bool = True
    use_rpob_indels: bool = True
    use_control: bool = False
    use_genome_wide: bool = False
    genome_wide_min_freq: float = 0.01
    include_missingness: bool = True
    name: str = "rpoB"


@dataclass
class FittedFeatures:
    columns: np.ndarray          # indices into the global SNV vocabulary
    indel_columns: np.ndarray    # indices into the indel vocabulary
    n_missing_block: int = 0
    spec: FeatureSpec = field(default_factory=FeatureSpec)

    @property
    def width(self) -> int:
        return len(self.columns) + len(self.indel_columns) + self.n_missing_block


def fit_features(spec: FeatureSpec, train_idx: np.ndarray, variant_rows,
                 indel_rows, vocab_positions: np.ndarray,
                 region_masks: dict[str, np.ndarray]) -> FittedFeatures:
    """Choose the feature columns using the TRAINING fold only.

    Nothing outside ``train_idx`` is read. A frequency threshold fitted across
    the whole cohort would let held-out genomes decide which features exist,
    which is leakage even though no label is touched.
    """
    n_train = len(train_idx)
    keep = np.zeros(len(vocab_positions), dtype=bool)
    if spec.use_rpob:
        keep |= region_masks["rpoB"]
    if spec.use_control:
        keep |= region_masks["control"]
    if spec.use_genome_wide:
        counts = np.zeros(len(vocab_positions), dtype=np.int32)
        for i in train_idx:
            row = variant_rows[i]
            if row.size:
                counts[row] += 1
        floor = max(1, int(spec.genome_wide_min_freq * n_train))
        keep |= counts >= floor
    # a feature never seen in training carries no information and is dropped
    seen = np.zeros(len(vocab_positions), dtype=bool)
    for i in train_idx:
        row = variant_rows[i]
        if row.size:
            seen[row] = True
    columns = np.nonzero(keep & seen)[0]

    indel_cols = np.array([], dtype=np.int64)
    if spec.use_rpob_indels:
        seen_i: set[int] = set()
        for i in train_idx:
            seen_i.update(indel_rows[i].tolist())
        indel_cols = np.array(sorted(seen_i), dtype=np.int64)

    n_missing = len(columns) if spec.include_missingness else 0
    return FittedFeatures(columns=columns, indel_columns=indel_cols,
                          n_missing_block=n_missing, spec=spec)


def design_matrix(ff: FittedFeatures, idx: np.ndarray, variant_rows, missing_rows,
                  indel_rows, vocab_positions: np.ndarray) -> np.ndarray:
    """Dense design matrix with an explicit missingness block.

    Missing is a third state, never folded into "reference": a position that
    could not be called is not evidence of the reference allele.
    """
    col_of = -np.ones(len(vocab_positions), dtype=np.int64)
    col_of[ff.columns] = np.arange(len(ff.columns))
    icol_of: dict[int, int] = {int(c): k for k, c in enumerate(ff.indel_columns)}

    # invert position -> selected columns once, so the missingness block costs
    # O(positions masked for this isolate) per row instead of a scan over every
    # selected feature
    cols_at_pos: dict[int, list[int]] = {}
    if ff.n_missing_block and len(ff.columns):
        for k, c in enumerate(ff.columns):
            cols_at_pos.setdefault(int(vocab_positions[c]), []).append(k)

    X = np.zeros((len(idx), ff.width), dtype=np.float32)
    off_indel = len(ff.columns)
    off_missing = off_indel + len(ff.indel_columns)
    for r, i in enumerate(idx):
        row = variant_rows[i]
        if row.size:
            c = col_of[row]
            c = c[c >= 0]
            if c.size:
                X[r, c] = 1.0
        if len(ff.indel_columns):
            for j in indel_rows[i].tolist():
                k = icol_of.get(int(j))
                if k is not None:
                    X[r, off_indel + k] = 1.0
        if cols_at_pos:
            for p_ in missing_rows[i].tolist():
                for k in cols_at_pos.get(int(p_), ()):
                    X[r, off_missing + k] = 1.0
    return X


# --- family 3: sequence CNN --------------------------------------------

#: reverse-complement permutation over the 5 channels A,C,G,T,N
RC_CHANNEL = [3, 2, 1, 0, 4]


def rc_sequence(seq: np.ndarray) -> np.ndarray:
    """Reverse complement of integer-coded sequences (N maps to N)."""
    lut = np.array(RC_CHANNEL, dtype=seq.dtype)
    return lut[seq[..., ::-1]]


@dataclass
class CNNConfig:
    channels: tuple[int, ...] = (32, 48, 64, 64)
    kernels: tuple[int, ...] = (11, 9, 7, 5)
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    pool: int = 4
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    batch_size: int = 256
    rc_augment: bool = False
    seed: int = 0

    def receptive_field(self) -> int:
        return 1 + sum((k - 1) * d for k, d in zip(self.kernels, self.dilations))


def _ensure_rocm_compat() -> None:
    """Route GEMMs off the broken hipBLASLt gfx90a kernels in pytorch/2.10.0.

    Both switches are required and neither suffices alone; see
    ``strandxai.nn.rocm_compat``. Convolutions are unaffected, which is why
    the failure only surfaces at the final Linear layer.
    """
    from ..nn import rocm_compat
    rocm_compat.apply_env_workaround()
    rocm_compat.configure_blas_backend()


def build_cnn(cfg: CNNConfig):
    _ensure_rocm_compat()
    import torch
    from torch import nn

    layers = []
    in_ch = 5
    for ch, k, d in zip(cfg.channels, cfg.kernels, cfg.dilations):
        layers += [
            nn.Conv1d(in_ch, ch, k, dilation=d, padding=(k - 1) * d // 2),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(cfg.pool),
        ]
        in_ch = ch
    model = nn.Sequential(
        *layers,
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(cfg.dropout),
        nn.Linear(in_ch, 1),
    )
    return model


def onehot(batch: np.ndarray):
    """(B, L) integer codes -> (B, 5, L) float tensor."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(batch)).long()
    oh = torch.nn.functional.one_hot(t, num_classes=5).permute(0, 2, 1).float()
    return oh


def train_cnn(cfg: CNNConfig, seq_train: np.ndarray, y_train: np.ndarray,
              seq_val: np.ndarray, y_val: np.ndarray, device: str = "cpu",
              log=None):
    """Train one CNN. Returns (model, validation probabilities, history).

    With ``rc_augment`` each training example is shown in a random orientation.
    The label is unchanged because rifampicin resistance is a property of the
    genome, not of the strand it is read from.
    """
    _ensure_rocm_compat()
    import torch
    from torch import nn

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_cnn(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    n = len(seq_train)
    rng = np.random.default_rng(cfg.seed)
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for s in range(0, n, cfg.batch_size):
            idx = order[s:s + cfg.batch_size]
            xb = seq_train[idx]
            if cfg.rc_augment:
                flip = rng.random(len(idx)) < 0.5
                if flip.any():
                    xb = xb.copy()
                    xb[flip] = rc_sequence(xb[flip])
            x = onehot(xb).to(device)
            yb = torch.from_numpy(y_train[idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x).squeeze(-1)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        history.append({"epoch": epoch, "train_loss": total / n})
        if log and epoch % 5 == 0:
            log(f"    epoch {epoch} loss {total/n:.4f}")
    probs = predict_cnn(model, seq_val, device=device, batch_size=cfg.batch_size)
    return model, probs, history



def predict_cnn(model, seq: np.ndarray, device: str = "cpu", batch_size: int = 256,
                reverse_complement: bool = False) -> np.ndarray:
    _ensure_rocm_compat()
    import torch
    model.eval()
    out = np.empty(len(seq), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(seq), batch_size):
            batch = seq[s:s + batch_size]
            if reverse_complement:
                batch = rc_sequence(batch)
            x = onehot(batch).to(device)
            logits = model(x).squeeze(-1)
            out[s:s + len(batch)] = torch.sigmoid(logits).cpu().numpy()
    return out
