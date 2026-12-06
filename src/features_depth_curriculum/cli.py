import argparse

from features_depth_curriculum.config import load
from features_depth_curriculum.data.injection import injected_sources
from features_depth_curriculum.train.train import run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    cfg = load(a.config)
    if a.smoke:
        injected_sources(cfg, smoke=True)  # smoke trains a trimmed copy, so check schedule capacity
        cfg = cfg.smoke()
    print(run(cfg, a.device, smoke=a.smoke))
