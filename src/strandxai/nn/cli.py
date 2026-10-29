"""Step 2 entry point: ``python -m strandxai.nn.cli train``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from strandxai.nn.cnn import CNNConfig
from strandxai.nn.experiment import (
    MODEL_A,
    MODEL_B,
    REPO_ROOT,
    default_checkpoint_dir,
    run_experiment,
)
from strandxai.nn.report import write_all
from strandxai.nn.train import TrainConfig

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cnn_step02.json"


def cmd_train(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.config).read_text())
    cnn_config = CNNConfig.from_dict(payload.get("model", {}))
    train_config = TrainConfig.from_dict(payload.get("training", {}))

    lengths = tuple(args.lengths or payload.get("lengths", [150, 300]))
    seeds = tuple(args.seeds or payload.get("seeds", [0, 1, 2]))
    models = tuple(args.models or payload.get("models", [MODEL_A, MODEL_B]))
    if args.epochs is not None:
        train_config = TrainConfig.from_dict(
            {**train_config.to_dict(), "epochs": args.epochs}
        )

    print(f"[step02] lengths={list(lengths)} models={list(models)} seeds={list(seeds)}")
    print(f"[step02] model: {json.dumps(cnn_config.to_dict())}")
    print(f"[step02] training: {json.dumps(train_config.to_dict())}")

    checkpoint_dir = None
    if not args.no_checkpoints:
        checkpoint_dir = (
            Path(args.checkpoint_dir) if args.checkpoint_dir else default_checkpoint_dir()
        )

    experiment = run_experiment(
        lengths=lengths,
        models=models,
        seeds=seeds,
        cnn_config=cnn_config,
        train_config=train_config,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        device_name=args.device,
        checkpoint_dir=checkpoint_dir,
        verbose=not args.quiet,
    )

    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "results" / "step_02"
    written = write_all(experiment, out_dir)
    for name, path in written.items():
        print(f"[step02] wrote {name}: {path}")

    print("\n[step02] test-set summary (forward orientation, mean over seeds)")
    for key, cell in experiment["summary"].items():
        forward = cell["forward"]
        rc = cell["rc_consistency"]
        print(
            f"[step02] {key:>22}  acc {forward['accuracy']['mean']:.4f}"
            f"  macroF1 {forward['macro_f1']['mean']:.4f}"
            f"  AUC {forward['roc_auc']['mean']:.4f}"
            f"  RC-agree {rc['agreement_rate']['mean']:.4f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strandxai-nn", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train the Step 2 CNN baselines")
    train.add_argument("--config", default=str(DEFAULT_CONFIG))
    train.add_argument("--lengths", type=int, nargs="+", default=None)
    train.add_argument("--seeds", type=int, nargs="+", default=None)
    train.add_argument(
        "--models", nargs="+", default=None, choices=[MODEL_A, MODEL_B]
    )
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--device", default="auto", help="auto, cpu or cuda")
    train.add_argument("--data-dir", default=None)
    train.add_argument("--out-dir", default=None)
    train.add_argument("--checkpoint-dir", default=None)
    train.add_argument("--no-checkpoints", action="store_true")
    train.add_argument("--quiet", action="store_true")
    train.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
