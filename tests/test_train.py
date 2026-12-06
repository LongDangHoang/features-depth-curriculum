import lightning as L
import torch

from features_depth_curriculum.config import Config
from features_depth_curriculum.model.module import (
    BatchedMuon,
    LanguageModel,
    MuonWithAdamW,
    build_optimizer,
)


def tiny_config() -> Config:
    return Config(
        name="tiny",
        sources=["s"],
        depth=2,
        width=32,
        heads=2,
        seq_len=16,
        vocab_size=64,
        batch_size=4,
        token_budget=64 * 40,
        warmup_tokens=64,
        decay_tokens=640,
        eval_interval_tokens=64,
        speedrun=True,
    )


def test_muon_gets_block_matrices_and_adamw_the_rest():
    module = LanguageModel(tiny_config())
    optimizer = build_optimizer(module.model, module.config)
    assert isinstance(optimizer, MuonWithAdamW)
    muon, adamw = optimizer.optimizers
    muon_params = [p for group in muon.param_groups for p in group["params"]]
    adamw_params = [p for group in adamw.param_groups for p in group["params"]]
    assert {id(p) for p in muon_params} | {id(p) for p in adamw_params} == {
        id(p) for p in module.model.parameters()
    }
    assert not {id(p) for p in muon_params} & {id(p) for p in adamw_params}
    assert len(muon_params) == 4 * module.config.depth  # qkv, proj, up, down per block


def test_speedrun_loss_goes_down_and_checkpoint_restores_both_optimizers():
    L.seed_everything(0)
    config = tiny_config()
    module = LanguageModel(config)
    tokens = torch.randint(0, config.vocab_size, (config.batch_size, config.seq_len + 1))
    batch = {"tokens": tokens[:, :-1], "targets": tokens[:, 1:]}  # one fixed batch to overfit
    loader = torch.utils.data.DataLoader([batch] * config.steps, batch_size=None)  # pyright: ignore[reportArgumentType]
    trainer = L.Trainer(
        accelerator="cpu", max_steps=config.steps, gradient_clip_val=1.0, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
    )  # fmt: skip
    loss_before = module.per_sequence_loss(batch["tokens"], batch["targets"]).mean().item()
    trainer.fit(module, loader)
    loss_after = module.per_sequence_loss(batch["tokens"], batch["targets"]).mean().item()
    assert loss_after < loss_before - 0.5

    optimizer = build_optimizer(module.model, config)
    assert isinstance(optimizer, MuonWithAdamW)
    optimizer.load_state_dict(trainer.optimizers[0].state_dict())
    assert optimizer.optimizers[0].state  # Muon momentum came back
    for group in optimizer.param_groups:  # as the lr scheduler does after a resume
        group["lr"] = 0.123
    inner_groups = [group for inner in optimizer.optimizers for group in inner.param_groups]
    assert all(group["lr"] == 0.123 for group in inner_groups)


def test_batched_muon_matches_torch_muon():
    torch.manual_seed(0)
    shapes = [(8, 16), (8, 16), (16, 8), (16, 8), (12, 12)]  # wide, tall and square
    initial = [torch.randn(shape) for shape in shapes]
    reference_params = [torch.nn.Parameter(matrix.clone()) for matrix in initial]
    batched_params = [torch.nn.Parameter(matrix.clone()) for matrix in initial]
    reference = torch.optim.Muon(
        reference_params, lr=0.02, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"
    )
    batched = BatchedMuon(batched_params, lr=0.02, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    for _ in range(3):
        for reference_param, batched_param in zip(reference_params, batched_params, strict=True):
            reference_param.grad = torch.randn_like(reference_param)
            batched_param.grad = reference_param.grad.clone()
        reference.step()
        batched.step()
    for reference_param, batched_param in zip(reference_params, batched_params, strict=True):
        torch.testing.assert_close(batched_param, reference_param)  # bit-exact on CPU


def test_intermediate_weights_only_checkpoints_use_clean_step_filenames(tmp_path, monkeypatch):
    from lightning.pytorch.callbacks import ModelCheckpoint

    from features_depth_curriculum import config as config_mod
    from features_depth_curriculum.model.model import load_model

    monkeypatch.setattr(config_mod, "DATA_ROOT", tmp_path)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    config = tiny_config().model_copy(
        update={
            "token_budget": 64 * 4,
            "decay_tokens": 64,
            "checkpoint_every_fraction": 0.5,
        }
    )
    ckpt_dir = tmp_path / "checkpoints" / config.name
    module = LanguageModel(config)
    tokens = torch.randint(0, config.vocab_size, (config.batch_size, config.seq_len + 1))
    batch = {"tokens": tokens[:, :-1], "targets": tokens[:, 1:]}
    loader = torch.utils.data.DataLoader([batch] * config.steps, batch_size=None)  # pyright: ignore[reportArgumentType]
    weights_interval = max(1, round(config.steps * (config.checkpoint_every_fraction or 0.5)))
    trainer = L.Trainer(
        accelerator="cpu",
        max_steps=config.steps,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            ModelCheckpoint(
                dirpath=ckpt_dir,
                every_n_train_steps=config.steps,
                save_top_k=0,
                save_last=True,
            ),
            ModelCheckpoint(
                dirpath=ckpt_dir,
                filename="step-{step:06d}",
                auto_insert_metric_name=False,
                every_n_train_steps=weights_interval,
                save_top_k=-1,
                save_weights_only=True,
            ),
        ],
    )
    trainer.fit(module, loader)
    ckpt_names = sorted(path.name for path in ckpt_dir.glob("*.ckpt"))
    assert "step-000002.ckpt" in ckpt_names
    assert "step-000004.ckpt" in ckpt_names
    assert "last.ckpt" in ckpt_names
    assert not any("step-step=" in name for name in ckpt_names)

    # Confirm load_model reloads weights-only checkpoints cleanly from disk
    reloaded = load_model(config, "step-000002", "cpu", smoke=False)
    assert reloaded.seq_len == config.seq_len
