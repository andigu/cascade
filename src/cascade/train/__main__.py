"""Training entry point: `python -m cascade.train +recipe=NAME [key=value ...]`.

The config lives in `cascade/conf`. A run writes its Hydra config, logs, checkpoints and the
curriculum file to `output_dir`. With `ckpt_path=last` (the default), a run resumes from
`output_dir/checkpoints/last.ckpt` if that file exists.
"""

import hydra
from omegaconf import DictConfig

from cascade.train.run import train


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
