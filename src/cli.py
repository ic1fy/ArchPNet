import argparse
from typing import Optional, Sequence

from .config import ExperimentConfig
from .experiment import ArchPNetExperiment


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_yaml(args.config)
    if args.device is not None:
        config.runtime.device = args.device
    if args.seed is not None:
        config.runtime.seed = args.seed
    if args.epochs is not None:
        config.runtime.epochs = args.epochs
    experiment = ArchPNetExperiment(config)
    experiment.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
