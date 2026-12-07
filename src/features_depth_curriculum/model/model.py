from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float, Int
from torch import nn

from features_depth_curriculum.config import Config


@dataclass
class LayerKVCache:
    """Pre-allocated key/value buffer for one attention layer during autoregressive decoding."""

    max_length: int
    length: int = 0
    key: Float[torch.Tensor, "batch heads max_length head_dim"] | None = None
    value: Float[torch.Tensor, "batch heads max_length head_dim"] | None = None

    def update(
        self,
        key: Float[torch.Tensor, "batch heads seq head_dim"],
        value: Float[torch.Tensor, "batch heads seq head_dim"],
    ) -> tuple[
        Float[torch.Tensor, "batch heads total head_dim"],
        Float[torch.Tensor, "batch heads total head_dim"],
    ]:
        seq = key.shape[2]
        if self.key is None or self.value is None:
            batch, heads, _, head_dim = key.shape
            shape = (batch, heads, self.max_length, head_dim)
            self.key = key.new_empty(shape)
            self.value = value.new_empty(shape)
        end = self.length + seq
        self.key[:, :, self.length : end] = key
        self.value[:, :, self.length : end] = value
        self.length = end
        return self.key[:, :, :end], self.value[:, :, :end]


class Rotary(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, seq_len: int):
        super().__init__()
        exponents = torch.arange(0, head_dim, 2).float() / head_dim  # (head_dim/2,)
        inverse_freq = 1.0 / 10000**exponents
        angles = torch.outer(torch.arange(seq_len).float(), inverse_freq)  # (seq, head_dim/2)
        angles = torch.cat([angles, angles], dim=-1)  # (seq, head_dim)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(
        self, x: Float[torch.Tensor, "batch heads seq head_dim"], offset: int = 0
    ) -> Float[torch.Tensor, "batch heads seq head_dim"]:
        """Rotate by position starting at `offset`."""
        length = x.shape[2]
        first, second = x.chunk(2, dim=-1)  # each (batch, heads, seq, head_dim/2)
        rotated_half = torch.cat([-second, first], dim=-1)  # (batch, heads, seq, head_dim)
        cos = self.cos[offset : offset + length]
        sin = self.sin[offset : offset + length]
        rotated = x * cos + rotated_half * sin
        return rotated.type_as(x)


class CausalSelfAttention(nn.Module):
    """Multi-head causal attention with RoPE; with config.speedrun, query and key are RMS-normalised
    per head first (QK-norm), which keeps attention logits bounded at higher learning rates."""

    def __init__(self, config: Config):
        super().__init__()
        self.heads = config.heads
        self.qk_norm = config.speedrun
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.proj = nn.Linear(config.width, config.width, bias=False)
        self.rotary = Rotary(config.width // config.heads, config.seq_len)

    def forward(
        self,
        x: Float[torch.Tensor, "batch seq width"],
        kv_cache: LayerKVCache | None = None,
    ) -> Float[torch.Tensor, "batch seq width"]:
        qkv = rearrange(
            self.qkv(x),
            "batch seq (three heads head_dim) -> three batch heads seq head_dim",
            three=3,
            heads=self.heads,
        )
        query, key, value = qkv  # each (batch, heads, seq, head_dim)
        if self.qk_norm:
            query, key = F.rms_norm(query, query.shape[-1:]), F.rms_norm(key, key.shape[-1:])
        offset = kv_cache.length if kv_cache is not None else 0
        query, key = self.rotary(query, offset), self.rotary(key, offset)
        if kv_cache is not None:
            assert offset == 0 or query.shape[2] == 1
            key, value = kv_cache.update(key, value)
        out = F.scaled_dot_product_attention(query, key, value, is_causal=offset == 0)
        return self.proj(rearrange(out, "batch heads seq head_dim -> batch seq (heads head_dim)"))


class MLP(nn.Module):
    """GELU MLP; ReLU squared with config.speedrun."""

    def __init__(self, config: Config):
        super().__init__()
        self.relu_squared = config.speedrun
        self.up = nn.Linear(config.width, 4 * config.width, bias=False)
        self.down = nn.Linear(4 * config.width, config.width, bias=False)

    def forward(
        self, x: Float[torch.Tensor, "batch seq width"]
    ) -> Float[torch.Tensor, "batch seq width"]:
        hidden = self.up(x)
        return self.down(F.relu(hidden).square() if self.relu_squared else F.gelu(hidden))


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = MLP(config)

    def forward(
        self,
        x: Float[torch.Tensor, "batch seq width"],
        kv_cache: LayerKVCache | None = None,
    ) -> Float[torch.Tensor, "batch seq width"]:
        x = x + self.attention(self.attention_norm(x), kv_cache=kv_cache)
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    """Pre-norm GPT. With config.speedrun, the output projections of every block start at zero, so
    each block starts as the identity and the residual stream is just the embedding at step 0."""

    def __init__(self, config: Config):
        super().__init__()
        self.seq_len = config.seq_len
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        blocks = [Block(config) for _ in range(config.depth)]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        if config.speedrun:
            for block in blocks:
                nn.init.zeros_(block.attention.proj.weight)
                nn.init.zeros_(block.mlp.down.weight)

    def forward(
        self,
        token_ids: Int[torch.Tensor, "batch seq"],
        kv_caches: list[LayerKVCache] | None = None,
    ) -> Float[torch.Tensor, "batch seq vocab"]:
        x = self.embedding(token_ids)
        if kv_caches is None:
            for block in self.blocks:
                x = block(x)
        else:
            for block, cache in zip(self.blocks, kv_caches, strict=True):
                x = block(x, kv_cache=cache)
        return self.head(self.norm(x))

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        embedding = self.embedding.weight.numel() + self.head.weight.numel()
        return {"embedding": embedding, "non_embedding": total - embedding}

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Int[torch.Tensor, "batch prompt"],
        new_tokens: int,
        generator: torch.Generator,
    ) -> Int[torch.Tensor, "batch total"]:
        """Sample new_tokens continuing each (batch, T) prompt, using a KV cache when the full
        sequence fits in `self.seq_len`."""
        total_length = prompt_ids.shape[1] + new_tokens
        use_cache = new_tokens > 0 and total_length <= self.seq_len
        caches = [LayerKVCache(total_length) for _ in self.blocks] if use_cache else None
        token_ids = next_input = prompt_ids
        for _ in range(new_tokens):
            model_input = next_input if use_cache else token_ids[:, -self.seq_len :]
            logits = self.forward(model_input, kv_caches=caches)[:, -1]
            probabilities = F.softmax(logits.float(), dim=-1)
            next_id = torch.multinomial(probabilities, 1, generator=generator)
            token_ids = torch.cat([token_ids, next_id], dim=1)  # (batch, seq + 1)
            next_input = next_id
        return token_ids


def load_model(config: Config, checkpoint: str, device: str, smoke: bool) -> GPT:
    """The trained GPT in fp32 eval mode (random init in smoke)."""
    import fsspec

    model = GPT(config)
    if not smoke:
        filesystem, path = fsspec.core.url_to_fs(f"{config.checkpoint_dir()}/{checkpoint}.ckpt")
        with filesystem.open(path, "rb") as file:
            state = torch.load(file, map_location=device, weights_only=False)["state_dict"]
        # LanguageModel keeps the GPT as self.model
        model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return model.to(device=device, dtype=torch.float32).eval()
