"""Thin Modal wrapper. All logic lives in train.run() and the data build modules."""

import sys
from pathlib import Path

import modal
import yaml

# In the container Modal mounts this file alone at /root/modal_app.py, so parents[2] does not exist there
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
sys.path.insert(0, str(ROOT / "src"))  # lets `modal run <path>` import the package without install

from features_depth_curriculum import DATA_ROOT
from features_depth_curriculum.config import GPUS, Config, load

image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync(str(ROOT), extra_options="--no-install-project")  # same uv.lock as the box
    .env({"PYTHONPATH": "/repo/src"})
    # Same layout as the repo, so REPO_ROOT is /repo and finds the registry and tokenizer
    .add_local_file(ROOT / "sources.yaml", "/repo/sources.yaml")
    .add_local_file(ROOT / "tokenizer.json", "/repo/tokenizer.json")
    .add_local_dir(ROOT / "src", "/repo/src", ignore=["**/__pycache__"])
    .add_local_dir(
        ROOT / "experiments", "/repo/experiments"
    )  # studies read their scenario's config
)
app = modal.App("features-depth-curriculum", image=image)
# Credentials live in Modal-side secrets, never in GitHub. Create them once, in the dedicated
# Modal workspace: modal secret create wandb WANDB_API_KEY=<key>
# The s3 secret holds AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION (or
# AWS_ENDPOINT_URL for non-AWS endpoints) and S3_BUCKET: modal secret create s3 ...
secrets = [modal.Secret.from_name("wandb"), modal.Secret.from_name("s3")]
volume = modal.Volume.from_name("features-depth-curriculum")


# Real gpu/timeout are set per config via with_options.
@app.function(
    gpu=GPUS[0],
    timeout=300,
    max_containers=4,
    secrets=secrets,
    volumes={"/vol": volume},
    env={"FDC_DATA": "/vol"},
)
def train(cfg: dict, full_cfg: dict | None = None) -> dict:
    is_smoke = full_cfg is not None
    if full_cfg is not None:
        from features_depth_curriculum.data.injection import (
            excluded_chunks_by_source,
            injected_sources,
        )
        from features_depth_curriculum.data.mixture import load_tokens

        full_config = Config(**full_cfg)
        _, _, _, selected_ids = injected_sources(full_config)
        train_lengths = [
            len(source) for source in load_tokens(full_config.sources, "train", memory_map=True)
        ]
        excluded_chunks_by_source(
            selected_ids, full_config.sources, full_config.seq_len, train_lengths
        )
    from features_depth_curriculum.train.train import run

    return run(Config(**cfg), "cuda", memory_map=is_smoke)


# A study (studies/<name>.yml): rows go to the Volume under studies/.
@app.function(
    gpu=GPUS[0],
    timeout=3600,
    max_containers=4,
    secrets=secrets,
    volumes={"/vol": volume},
    env={"FDC_DATA": "/vol"},
)
def run_study(study: dict, smoke: bool) -> int:
    from features_depth_curriculum.study.interface import StudyConfig
    from features_depth_curriculum.study.run import run

    num_rows = len(run(StudyConfig.model_validate(study), "cuda", smoke))
    volume.commit()
    return num_rows


@app.function(
    gpu=GPUS[0],
    timeout=600,
    max_containers=1,
    secrets=secrets,
    volumes={"/vol": volume},
    env={"FDC_DATA": "/vol"},
)
def run_cross_eot_leakage(
    cfgs: list[dict], checkpoint: str, stories: int, wandb_run: str | None, smoke: bool
) -> list[tuple[str, str]]:
    from features_depth_curriculum.study.diagnostics import (
        cross_eot_leakage,
        format_cross_eot_report,
    )

    reports = []
    for cfg in cfgs:
        config = Config(**cfg)
        rows = cross_eot_leakage(
            config,
            "cuda",
            checkpoint=checkpoint,
            max_stories=stories,
            wandb_run=wandb_run,
            smoke=smoke,
        )
        reports.append((config.name, format_cross_eot_report(rows)))
    return reports


# CPU only: download, clean and tokenise every source straight onto the Volume.
# modal run --detach src/features_depth_curriculum/modal_app.py::build
@app.function(cpu=2, timeout=2 * 3600, volumes={"/vol": volume}, env={"FDC_DATA": "/vol"})
def build_data():
    from features_depth_curriculum.data import data, tokens

    data.download_data_sources()
    data.build_data_sources()
    tokens.build_tokenized_data()
    volume.commit()
    print((DATA_ROOT / "bin" / "manifest.json").read_text())


# CPU only, read-only: the docs and token count of every built file, from the Volume's manifest.
@app.function(cpu=1, timeout=300, volumes={"/vol": volume}, env={"FDC_DATA": "/vol"})
def data_stats() -> str:
    import json

    manifest = json.loads((DATA_ROOT / "bin" / "manifest.json").read_text())
    return "\n".join(
        f"{name:40} docs {entry['docs']:>12,}  tokens {entry['tokens']:>15,}"
        for name, entry in manifest["files"].items()
    )


@app.local_entrypoint()
def stats():
    print(data_stats.remote())


@app.local_entrypoint()
def build():
    # spawn, not remote: the client (and the workflow runner) exits at once, --detach keeps the build going
    print("spawned", build_data.spawn().object_id)


def split_paths(paths: str) -> list[str]:
    """Split a comma-separated list of repo-relative paths from a job arg."""
    parsed = [path.strip() for path in paths.split(",") if path.strip()]
    if not parsed:
        raise ValueError("expected at least one path")
    return parsed


def check_unique_names(names: list[str]) -> None:
    """Reject duplicate run/study names before spawning so concurrent containers never collide."""
    seen: set[str] = set()
    duplicates = [name for name in names if name in seen or seen.add(name)]
    if duplicates:
        raise ValueError(f"duplicate names in batch: {duplicates}")


@app.local_entrypoint()
def main(config: str, smoke: bool = False):
    configs = [load(path) for path in split_paths(config)]
    check_unique_names([item.name for item in configs])
    if smoke:
        calls = [
            train.spawn(
                item.smoke(keep_gpu_features=True).model_copy(update={"gpu": GPUS[0]}).model_dump(),
                item.model_dump(),
            )
            for item in configs
        ]
        for item, result in zip(configs, modal.FunctionCall.gather(*calls), strict=True):
            print(item.name, result)
        return
    group_sizes: dict[tuple[str, int], int] = {}
    for item in configs:
        key = (item.gpu, item.timeout_s)
        group_sizes[key] = group_sizes.get(key, 0) + 1
    by_options = {
        key: train.with_options(
            gpu=key[0],
            timeout=key[1],
            max_containers=min(
                max(
                    max(
                        item.max_containers for item in configs if (item.gpu, item.timeout_s) == key
                    ),
                    size,
                ),
                4,
            ),
        )
        for key, size in group_sizes.items()
    }
    for item in configs:
        fn = by_options[(item.gpu, item.timeout_s)]
        # spawn, not remote: with `modal run --detach` the call keeps running after we exit
        print("spawned", item.name, fn.spawn(item.model_dump()).object_id)


@app.local_entrypoint()
def study(study: str, smoke: bool = False):
    # The raw YAML, not a StudyConfig: the container builds the components from their names
    specs = [yaml.safe_load(Path(path).read_text(encoding="utf-8")) for path in split_paths(study)]
    for spec in specs:
        if not isinstance(spec, dict) or "name" not in spec:
            raise ValueError(f"study spec must be a mapping with 'name'; got {spec!r}")
    check_unique_names([spec["name"] for spec in specs])
    if smoke:
        smoke_study = run_study.with_options(timeout=300)
        calls = [smoke_study.spawn(spec, True) for spec in specs]
        for spec, result in zip(specs, modal.FunctionCall.gather(*calls), strict=True):
            print(spec["name"], result)
        return
    # spawn, not remote: with `modal run --detach` the call keeps running after we exit
    for spec in specs:
        print("spawned", spec["name"], run_study.spawn(spec, False).object_id)


@app.local_entrypoint()
def cross_eot(
    config: str,
    checkpoint: str = "last",
    stories: int = 100,
    run: str = "diagnostics",
    smoke: bool = False,
):
    configs = [load(path) for path in split_paths(config)]
    check_unique_names([item.name for item in configs])
    for item in configs:
        if not item.injections:
            raise ValueError(f"config {item.name!r} has no injections to diagnose")
    run_configs = [
        item.smoke().model_copy(update={"injections": item.injections}) if smoke else item
        for item in configs
    ]
    reports = run_cross_eot_leakage.remote(
        [item.model_dump() for item in run_configs],
        checkpoint,
        stories,
        run or None,
        smoke,
    )
    for name, report in reports:
        print(f"=== {name} ===")
        print(report)
