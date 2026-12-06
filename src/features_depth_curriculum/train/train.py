import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Config
from features_depth_curriculum.data.mixture import MixtureData
from features_depth_curriculum.model.module import LanguageModel
from features_depth_curriculum.train import callbacks

PROMPTS = [
    "Once upon a time",
    "The little dog",
    "One day, a girl named",
    "She looked at the sky and",
]


def flops_per_token(config: Config, parameter_counts: dict[str, int]) -> int:
    """Training FLOPs per token: 6 per matmul parameter (non-embedding and head), plus attention."""
    head = config.width * config.vocab_size
    attention = 12 * config.depth * config.width * config.seq_len
    return 6 * (parameter_counts["non_embedding"] + head) + attention


def run(
    config: Config, device: str, *, smoke: bool = False, memory_map: bool = False
) -> dict[str, float]:
    """Train (or resume, if a checkpoint of this name exists); return the final val losses."""
    L.seed_everything(config.seed)
    torch.set_float32_matmul_precision("high")

    module = LanguageModel(config)
    parameter_counts = module.model.parameter_counts()
    print(f"parameters: {parameter_counts}")
    logger = WandbLogger(
        project="features-depth-curriculum",
        name=config.name,
        id=config.name,
        resume="allow",
        config=config.model_dump(),
    )
    logger.log_hyperparams(parameter_counts)

    datamodule = MixtureData(config, smoke=smoke, memory_map=memory_map)
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    # full checkpoints (for resuming only, save_top_k=0) block ~10 s each, so save every 25%; the
    # final step must be one of them, as ModelCheckpoint skips it at train end after earlier saves
    checkpoint_interval = max(1, config.steps // 4)
    assert config.steps % checkpoint_interval == 0, "the last step must get a checkpoint"
    train_callbacks: list[L.Callback] = [
        LearningRateMonitor(logging_interval="step"),
        callbacks.Throughput(
            flops_per_token(config, parameter_counts), callbacks.PEAK_BF16_FLOPS[config.gpu]
        ),
        callbacks.LossAndGradNorm(),
        callbacks.PlannedSchedule(config, datamodule, logger),
        callbacks.SourceValLoss(config.sources),
        callbacks.Samples(PROMPTS, tokenizer, config.sample_tokens, logger),
        ModelCheckpoint(
            dirpath=config.checkpoint_dir(),
            every_n_train_steps=checkpoint_interval,
            save_top_k=0,
            save_last=True,
        ),
    ]
    if config.checkpoint_every_fraction is not None:
        weights_interval = max(1, round(config.steps * config.checkpoint_every_fraction))
        train_callbacks.append(
            ModelCheckpoint(
                dirpath=config.checkpoint_dir(),
                filename="step-{step:06d}",
                auto_insert_metric_name=False,
                every_n_train_steps=weights_interval,
                save_top_k=-1,
                save_weights_only=True,
            )
        )
    trainer = L.Trainer(
        accelerator=device,
        devices=1,
        precision="bf16-mixed" if config.bf16 else "32-true",
        max_steps=config.steps,
        val_check_interval=config.eval_interval_steps,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        gradient_clip_val=config.grad_clip,
        log_every_n_steps=callbacks.LOG_EVERY_N_STEPS,
        logger=logger,
        callbacks=train_callbacks,
        enable_progress_bar=False,
    )
    trainer.fit(module, datamodule=datamodule, ckpt_path="last")
    return {
        key: float(value)
        for key, value in trainer.callback_metrics.items()
        if key.startswith("val/")
    }
