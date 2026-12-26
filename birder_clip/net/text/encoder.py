"""
Text transformer encoder, adapted from
https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/transformer.py
"""

# Reference license: MIT

import logging
from collections.abc import Callable
from functools import partial
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import Optional

import torch
import torch.nn.functional as F
from birder.layers import FFN
from birder.layers import LayerScale
from birder.layers import MultiHeadAttentionPool
from birder.layers import SwiGLU_FFN
from birder.layers.activations import get_activation_module
from birder.layers.rope import apply_interleaved_rotary_pos_embed
from birder.net.base import stochastic_depth_rates
from torch import nn
from torch.utils.checkpoint import checkpoint_sequential
from torchvision.ops import StochasticDepth

from birder_clip.model_registry import registry
from birder_clip.net.text.base import TextEncoderBaseNet
from birder_clip.net.text.base import adjust_position_embedding
from birder_clip.net.text.rope import RoPE1d
from birder_clip.tokenizers.base import TextMaskModeType
from birder_clip.tokenizers.base import text_valid_mask

logger = logging.getLogger(__name__)


def _global_pool(
    x: torch.Tensor,
    text: torch.Tensor,
    *,
    pool_type: Literal["first", "last", "eos", "avg"] = "eos",
    eos_token_id: Optional[int] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if pool_type == "first":
        return x[:, 0]
    if pool_type == "last":
        # Native "last" pools the final sequence slot, not the last non-pad token.
        return x[:, -1]
    if pool_type == "eos":
        idx = (text == eos_token_id).int().argmax(dim=-1)
        return x[torch.arange(x.size(0), device=x.device), idx]
    if pool_type == "avg":
        mask = valid_mask.unsqueeze(-1).to(dtype=x.dtype)  # type: ignore[union-attr]
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

    raise ValueError(f"Unknown pool_type '{pool_type}'")


def _combine_causal_attention_mask(attn_mask: torch.Tensor, query_len: int, key_len: int) -> torch.Tensor:
    causal_mask = torch.ones(query_len, key_len, dtype=torch.bool, device=attn_mask.device).tril()
    if attn_mask.dtype == torch.bool:
        return attn_mask & causal_mask

    causal_bias = torch.zeros(query_len, key_len, dtype=attn_mask.dtype, device=attn_mask.device)
    causal_bias.masked_fill_(~causal_mask, float("-inf"))
    return attn_mask + causal_bias


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        attn_drop: float,
        proj_drop: float,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        norm_layer_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"

        self.is_causal = False
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        if qk_norm is True:
            self.q_norm = norm_layer(self.head_dim, eps=norm_layer_eps)
            self.k_norm = norm_layer(self.head_dim, eps=norm_layer_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, rope: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, N, C = x.size()
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope is not None:
            # Only the leading text positions are rotated, appended special tokens are left unrotated
            n = rope.size(0)
            if n == N:
                q = apply_interleaved_rotary_pos_embed(q, rope).type_as(v)
                k = apply_interleaved_rotary_pos_embed(k, rope).type_as(v)
            else:
                q = torch.concat([apply_interleaved_rotary_pos_embed(q[:, :, :n, :], rope), q[:, :, n:, :]], dim=2)
                k = torch.concat([apply_interleaved_rotary_pos_embed(k[:, :, :n, :], rope), k[:, :, n:, :]], dim=2)
                q = q.type_as(v)
                k = k.type_as(v)

        is_causal = self.is_causal
        if is_causal is True and attn_mask is not None:
            attn_mask = _combine_causal_attention_mask(attn_mask, N, N)
            is_causal = False

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            is_causal=is_causal,
            scale=self.scale,
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class EncoderBlock(nn.Module):
    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        attention_dropout: float,
        drop_path: float,
        activation_layer: Callable[..., nn.Module],
        layer_scale_init_value: Optional[float] = None,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        norm_layer_eps: float = 1e-5,
        mlp_layer: Callable[..., nn.Module] = FFN,
        mlp_bias: bool = True,
        qkv_bias: bool = True,
        attn_proj_bias: bool = True,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()

        # Attention block
        self.norm1 = norm_layer(hidden_dim, eps=norm_layer_eps)
        self.attn = Attention(
            hidden_dim,
            num_heads=num_heads,
            attn_drop=attention_dropout,
            proj_drop=0.0,
            qkv_bias=qkv_bias,
            proj_bias=attn_proj_bias,
            qk_norm=qk_norm,
            norm_layer=norm_layer,
            norm_layer_eps=norm_layer_eps,
        )

        self.drop_path = StochasticDepth(drop_path, mode="row")
        if layer_scale_init_value is not None:
            self.layer_scale_1 = LayerScale(hidden_dim, layer_scale_init_value)
        else:
            self.layer_scale_1 = nn.Identity()

        # MLP block
        self.norm2 = norm_layer(hidden_dim, eps=norm_layer_eps)
        self.mlp = mlp_layer(hidden_dim, mlp_dim, act_layer=activation_layer, bias=mlp_bias, dropout=dropout)
        if layer_scale_init_value is not None:
            self.layer_scale_2 = LayerScale(hidden_dim, layer_scale_init_value)
        else:
            self.layer_scale_2 = nn.Identity()

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, rope: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.drop_path(self.layer_scale_1(self.attn(self.norm1(x), attn_mask=attn_mask, rope=rope)))
        x = x + self.drop_path(self.layer_scale_2(self.mlp(self.norm2(x))))

        return x

    def set_causal_attention(self, is_causal: bool = True) -> None:
        self.attn.is_causal = is_causal


class Encoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        attention_dropout: float,
        dpr: list[float],
        pre_norm: bool = False,
        qkv_bias: bool = True,
        attn_proj_bias: bool = True,
        qk_norm: bool = False,
        activation_layer: Callable[..., nn.Module] = nn.GELU,
        layer_scale_init_value: Optional[float] = None,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        norm_layer_eps: float = 1e-5,
        mlp_layer: Callable[..., nn.Module] = FFN,
        mlp_bias: bool = True,
    ) -> None:
        super().__init__()
        self.grad_checkpointing = False
        self.grad_checkpointing_segments: Optional[int] = None
        self.grad_checkpointing_preserve_rng_state = True
        self.grad_checkpointing_use_reentrant = False

        pre_layers = []
        if dropout > 0.0:
            pre_layers.append(nn.Dropout(dropout))
        if pre_norm is True:
            pre_layers.append(norm_layer(hidden_dim, eps=norm_layer_eps))

        self.pre_block = nn.Sequential(*pre_layers)
        self.block = nn.ModuleList(
            [
                EncoderBlock(
                    num_heads,
                    hidden_dim,
                    mlp_dim,
                    dropout,
                    attention_dropout,
                    dpr[i],
                    activation_layer=activation_layer,
                    layer_scale_init_value=layer_scale_init_value,
                    norm_layer=norm_layer,
                    norm_layer_eps=norm_layer_eps,
                    mlp_layer=mlp_layer,
                    mlp_bias=mlp_bias,
                    qkv_bias=qkv_bias,
                    attn_proj_bias=attn_proj_bias,
                    qk_norm=qk_norm,
                )
                for i in range(num_layers)
            ]
        )

    def set_grad_checkpointing(
        self,
        enable: bool = True,
        *,
        segments: Optional[int] = None,
        preserve_rng_state: bool = True,
        use_reentrant: bool = False,
    ) -> None:
        if enable is True:
            logger.debug(
                f"Enabling gradient checkpointing: segments={segments}, "
                f"preserve_rng_state={preserve_rng_state}, use_reentrant={use_reentrant}"
            )
        else:
            logger.debug("Disabling gradient checkpointing")

        self.grad_checkpointing = enable
        self.grad_checkpointing_segments = segments
        self.grad_checkpointing_preserve_rng_state = preserve_rng_state
        self.grad_checkpointing_use_reentrant = use_reentrant

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, rope: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.pre_block(x)
        if self.grad_checkpointing is True and torch.is_grad_enabled() is True and not torch.jit.is_scripting():
            if self.grad_checkpointing_segments is None:
                segments = len(self.block)
            else:
                segments = min(self.grad_checkpointing_segments, len(self.block))

            blocks = tuple(partial(block, attn_mask=attn_mask, rope=rope) for block in self.block)
            return checkpoint_sequential(
                blocks,
                segments,
                x,
                use_reentrant=self.grad_checkpointing_use_reentrant,
                preserve_rng_state=self.grad_checkpointing_preserve_rng_state,
            )

        for b in self.block:
            x = b(x, attn_mask=attn_mask, rope=rope)

        return x

    def set_causal_attention(self, is_causal: bool = True) -> None:
        for b in self.block:
            b.set_causal_attention(is_causal)


class TransformerEncoder(TextEncoderBaseNet):
    block_group_regex: ClassVar[str] = r"encoder\.block\.(\d+)"

    def __init__(self, *, config: Optional[dict[str, Any]] = None, context_length: Optional[int] = None) -> None:
        super().__init__(config=config, context_length=context_length)
        assert self.config is not None, "must set config"

        vocab_size: int = self.config.get("vocab_size", 49408)
        hidden_dim: int = self.config.get("hidden_dim", 512)
        num_heads: int = self.config.get("num_heads", 8)
        num_layers: int = self.config.get("num_layers", 12)
        mlp_dim: int = self.config.get("mlp_dim", hidden_dim * 4)
        output_dim: int = self.config.get("output_dim", 512)
        dropout: float = self.config.get("dropout", 0.0)
        attention_dropout: float = self.config.get("attention_dropout", 0.0)
        drop_path_rate: float = self.config.get("drop_path_rate", 0.0)
        causal_mask: bool = self.config.get("causal_mask", True)
        class_token: bool = self.config.get("class_token", False)
        abs_pos_embed: bool = self.config.get("abs_pos_embed", True)
        pos_embed_special_tokens: bool = self.config.get("pos_embed_special_tokens", True)  # Learned pos embed only
        rope: bool = self.config.get("rope", False)
        rope_temperature: float = self.config.get("rope_temperature", 10000.0)
        post_norm: bool = self.config.get("post_norm", True)
        norm_after_pool: bool = self.config.get("norm_after_pool", False)
        pool_type: Literal["first", "last", "eos", "avg", "ap"] = self.config.get("pool_type", "eos")
        proj_bias: bool = self.config.get("proj_bias", False)
        text_mask_mode: TextMaskModeType = self.config.get("text_mask_mode", "pad")
        pad_token_id: Optional[int] = self.config.get("pad_token_id", None)
        eos_token_id: Optional[int] = self.config.get("eos_token_id", 49407)
        norm_layer_type: str = self.config.get("norm_layer_type", "LayerNorm")
        norm_layer_eps: float = self.config.get("norm_layer_eps", 1e-5)
        mlp_layer_type: str = self.config.get("mlp_layer_type", "FFN")
        act_layer_type: Optional[str] = self.config.get("act_layer_type", None)  # Default according to mlp type
        qkv_bias: bool = self.config.get("qkv_bias", True)
        attn_proj_bias: bool = self.config.get("attn_proj_bias", True)
        mlp_bias: bool = self.config.get("mlp_bias", True)
        qk_norm: bool = self.config.get("qk_norm", False)
        pre_norm: bool = self.config.get("pre_norm", False)
        layer_scale_init_value: Optional[float] = self.config.get("layer_scale_init_value", None)
        attn_pool_num_heads: Optional[int] = self.config.get("attn_pool_num_heads", None)
        attn_pool_mlp_dim: Optional[int] = self.config.get("attn_pool_mlp_dim", mlp_dim)
        attn_pool_qkv_bias: bool = self.config.get("attn_pool_qkv_bias", True)
        attn_pool_qk_norm: bool = self.config.get("attn_pool_qk_norm", False)
        attn_pool_proj: bool = self.config.get("attn_pool_proj", True)
        attn_pool_norm_eps: float = self.config.get("attn_pool_norm_eps", 1e-5)
        attn_pool_act_layer_type: str = self.config.get("attn_pool_act_layer_type", "gelu")

        if pool_type not in ("first", "last", "eos", "avg", "ap"):
            raise ValueError(f"Unknown pool_type '{pool_type}'")
        if pool_type == "eos" and eos_token_id is None:
            raise ValueError("pool_type='eos' requires eos_token_id")
        if pool_type in ("avg", "ap") and pad_token_id is None:
            raise ValueError(f"pool_type='{pool_type}' requires pad_token_id")
        if class_token is True and pad_token_id is None:
            raise ValueError("class_token=True requires pad_token_id")
        if text_mask_mode not in ("pad", "eos"):
            raise ValueError(f"Unknown text_mask_mode '{text_mask_mode}'")
        if (
            text_mask_mode == "eos"
            and pad_token_id is not None
            and (eos_token_id is None or not 0 <= eos_token_id < vocab_size)
        ):
            raise ValueError(
                f"text_mask_mode='eos' requires eos_token_id in range of [0, {vocab_size}), got {eos_token_id}"
            )

        if norm_layer_type == "LayerNorm":
            norm_layer = nn.LayerNorm
        elif norm_layer_type == "RMSNorm":
            norm_layer = nn.RMSNorm
        else:
            raise ValueError(f"Unknown norm_layer_type '{norm_layer_type}'")

        if mlp_layer_type == "FFN":
            mlp_layer = FFN
            act_layer = nn.GELU
        elif mlp_layer_type == "SwiGLU_FFN":
            mlp_layer = SwiGLU_FFN
            act_layer = nn.SiLU
        else:
            raise ValueError(f"Unknown mlp_layer_type '{mlp_layer_type}'")

        if act_layer_type is not None:
            act_layer = get_activation_module(act_layer_type)

        torch._assert(hidden_dim % num_heads == 0, "Hidden dim indivisible by num heads!")

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.causal_mask = causal_mask
        self.pos_embed_special_tokens = pos_embed_special_tokens
        self.pool_type = pool_type
        self.text_mask_mode = text_mask_mode
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.num_special_tokens = 0
        if class_token is True:
            self.class_token = nn.Parameter(torch.empty(1, 1, hidden_dim))
            self.num_special_tokens += 1
        else:
            self.class_token = None

        if abs_pos_embed is True:
            seq_length = self.context_length
            if pos_embed_special_tokens is True:
                seq_length += self.num_special_tokens

            self.pos_embedding = nn.Parameter(torch.empty(1, seq_length, hidden_dim).normal_(std=0.01))
        else:
            self.pos_embedding = None

        # Appended special tokens are left unrotated
        if rope is False:
            self.rope = None
        else:
            self.rope = RoPE1d(hidden_dim // num_heads, temperature=rope_temperature, seq_len=self.context_length)

        dpr = stochastic_depth_rates(drop_path_rate, num_layers)
        self.encoder = Encoder(
            num_layers,
            num_heads,
            hidden_dim,
            mlp_dim,
            dropout,
            attention_dropout,
            dpr,
            pre_norm=pre_norm,
            qkv_bias=qkv_bias,
            attn_proj_bias=attn_proj_bias,
            qk_norm=qk_norm,
            activation_layer=act_layer,
            layer_scale_init_value=layer_scale_init_value,
            norm_layer=norm_layer,
            norm_layer_eps=norm_layer_eps,
            mlp_layer=mlp_layer,
            mlp_bias=mlp_bias,
        )
        if causal_mask is True:
            self.encoder.set_causal_attention()

        if post_norm is True and norm_after_pool is False:
            self.norm = norm_layer(hidden_dim, eps=norm_layer_eps)
        else:
            self.norm = nn.Identity()

        if post_norm is True and norm_after_pool is True:
            self.embedding_norm = norm_layer(hidden_dim, eps=norm_layer_eps)
        else:
            self.embedding_norm = nn.Identity()

        if pool_type != "ap":
            self.attn_pool = None
        else:
            if attn_pool_num_heads is None:
                attn_pool_num_heads = num_heads

            self.attn_pool = MultiHeadAttentionPool(
                hidden_dim,
                attn_pool_num_heads,
                attn_pool_mlp_dim,
                qkv_bias=attn_pool_qkv_bias,
                norm_eps=attn_pool_norm_eps,
                activation_layer=get_activation_module(attn_pool_act_layer_type),
                qk_norm=attn_pool_qk_norm,
                norm_layer=norm_layer if attn_pool_qk_norm else nn.LayerNorm,
                proj=attn_pool_proj,
            )

        self.text_projection = nn.Linear(hidden_dim, output_dim, bias=proj_bias)
        self.embedding_size = output_dim

        # Weight initialization
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        if self.pos_embedding is not None:
            nn.init.normal_(self.pos_embedding, std=0.01)
        if self.class_token is not None:
            nn.init.normal_(self.class_token, std=0.01)

        proj_std = (self.hidden_dim**-0.5) * ((2 * self.num_layers) ** -0.5)
        attn_std = self.hidden_dim**-0.5
        fc_std = (2 * self.hidden_dim) ** -0.5
        for block in self.encoder.block:
            nn.init.normal_(block.attn.qkv.weight, std=attn_std)
            nn.init.normal_(block.attn.proj.weight, std=proj_std)
            if isinstance(block.mlp, SwiGLU_FFN):
                nn.init.normal_(block.mlp.fc1_g.weight, std=fc_std)
                nn.init.normal_(block.mlp.fc1_x.weight, std=fc_std)
                nn.init.normal_(block.mlp.fc2.weight, std=proj_std)
            else:
                nn.init.normal_(block.mlp[0].weight, std=fc_std)
                nn.init.normal_(block.mlp[3].weight, std=proj_std)

        nn.init.normal_(self.text_projection.weight, std=self.hidden_dim**-0.5)
        if self.text_projection.bias is not None:
            nn.init.zeros_(self.text_projection.bias)

    def set_grad_checkpointing(
        self,
        enable: bool = True,
        *,
        segments: Optional[int] = None,
        preserve_rng_state: bool = True,
        use_reentrant: bool = False,
    ) -> None:
        self.encoder.set_grad_checkpointing(
            enable=enable,
            segments=segments,
            preserve_rng_state=preserve_rng_state,
            use_reentrant=use_reentrant,
        )

    def set_causal_attention(self, is_causal: bool = True) -> None:
        self.causal_mask = is_causal
        self.encoder.set_causal_attention(is_causal)

    def freeze_head(self) -> None:
        if self.attn_pool is not None:
            for param in self.attn_pool.parameters():
                param.requires_grad_(False)

        for param in self.embedding_norm.parameters():
            param.requires_grad_(False)

        for param in self.text_projection.parameters():
            param.requires_grad_(False)

        # The appended class token is visible to the other tokens unless attention is causal
        if self.class_token is not None and self.causal_mask is True:
            self.class_token.requires_grad_(False)

    def _text_valid_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        return text_valid_mask(
            token_ids, mode=self.text_mask_mode, pad_token_id=self.pad_token_id, eos_token_id=self.eos_token_id
        )

    def _pad_attention_mask(self, token_ids: torch.Tensor) -> Optional[torch.Tensor]:
        if self.pad_token_id is None or (self.causal_mask is True and self.class_token is None):
            return None

        mask = self._text_valid_mask(token_ids)
        if self.class_token is not None:
            class_token_mask = mask.new_ones(mask.size(0), 1)
            mask = torch.concat([mask, class_token_mask], dim=1)

        return mask[:, None, None, :]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        attn_mask = self._pad_attention_mask(x)
        x = self.token_embedding(x)
        if self.rope is not None:
            rope = self.rope.get_pos_embed(x.size(1))
        else:
            rope = None

        if self.pos_embedding is not None and self.pos_embed_special_tokens is False:
            x = x + self.pos_embedding[:, : x.size(1), :].to(dtype=x.dtype)

        if self.class_token is not None:
            x = torch.concat([x, self.class_token.expand(x.size(0), -1, -1)], dim=1)

        if self.pos_embedding is not None and self.pos_embed_special_tokens is True:
            x = x + self.pos_embedding[:, : x.size(1), :].to(dtype=x.dtype)

        x = self.encoder(x, attn_mask=attn_mask, rope=rope)
        x = self.norm(x)

        return x

    def forward_head(self, features: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        # Masked pooling is over the valid text positions only, the appended class token is excluded
        if self.pool_type == "ap":
            valid_mask = self._text_valid_mask(text)
            out = self.attn_pool(  # type: ignore[misc]
                self.tokens_from_features(features), attn_mask=valid_mask[:, None, None, :]
            )[:, 0]
        elif self.pool_type == "avg":
            valid_mask = self._text_valid_mask(text)
            out = _global_pool(self.tokens_from_features(features), text, pool_type="avg", valid_mask=valid_mask)
        else:
            out = _global_pool(features, text, pool_type=self.pool_type, eos_token_id=self.eos_token_id)

        out = self.embedding_norm(out)

        return self.text_projection(out)

    def tokens_from_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.class_token is not None:
            return features[:, :-1]

        return features

    def adjust_context_length(self, new_context_length: int) -> None:
        if new_context_length == self.context_length:
            return

        super().adjust_context_length(new_context_length)

        if self.pos_embedding is not None:
            with torch.no_grad():
                if self.pos_embed_special_tokens is True and self.num_special_tokens > 0:
                    special_pos_embedding = self.pos_embedding[:, -self.num_special_tokens :, :]
                    pos_embedding = adjust_position_embedding(
                        self.pos_embedding[:, : -self.num_special_tokens, :], new_context_length
                    )
                    pos_embedding = torch.concat([pos_embedding, special_pos_embedding], dim=1)
                else:
                    pos_embedding = adjust_position_embedding(self.pos_embedding, new_context_length)

            self.pos_embedding = nn.Parameter(pos_embedding, requires_grad=self.pos_embedding.requires_grad)

        if self.rope is not None:
            self.rope.set_seq_len(new_context_length)


registry.register_model_config("transformer_encoder", TransformerEncoder, config={})
registry.register_model_config(
    "transformer_encoder_small",
    TransformerEncoder,
    config={"hidden_dim": 384, "num_heads": 6, "output_dim": 384},
)
registry.register_model_config(
    "transformer_encoder_rope_ap_small",
    TransformerEncoder,
    config={
        "hidden_dim": 384,
        "num_heads": 6,
        "mlp_dim": 1024,
        "output_dim": 384,
        "causal_mask": False,
        "abs_pos_embed": False,
        "rope": True,
        "pool_type": "ap",
        "attn_pool_mlp_dim": None,
        "attn_pool_qkv_bias": False,
        "attn_pool_qk_norm": True,
        "attn_pool_proj": False,
        "text_mask_mode": "eos",
        "pad_token_id": 0,
        "norm_layer_type": "RMSNorm",
        "mlp_layer_type": "SwiGLU_FFN",
        "qkv_bias": False,
        "attn_proj_bias": False,
        "mlp_bias": False,
        "qk_norm": True,
    },
)
registry.register_model_config(
    "transformer_encoder_rope_ap_small_gpt2",
    TransformerEncoder,
    config={
        "vocab_size": 50260,
        "hidden_dim": 384,
        "num_heads": 6,
        "mlp_dim": 1024,
        "output_dim": 384,
        "causal_mask": False,
        "abs_pos_embed": False,
        "rope": True,
        "pool_type": "ap",
        "attn_pool_mlp_dim": None,
        "attn_pool_qkv_bias": False,
        "attn_pool_qk_norm": True,
        "attn_pool_proj": False,
        "pad_token_id": 50259,
        "eos_token_id": 50258,
        "norm_layer_type": "RMSNorm",
        "mlp_layer_type": "SwiGLU_FFN",
        "qkv_bias": False,
        "attn_proj_bias": False,
        "mlp_bias": False,
        "qk_norm": True,
    },
)
registry.register_model_config(
    "transformer_encoder_rope_ap",
    TransformerEncoder,
    config={
        "mlp_dim": 1408,
        "causal_mask": False,
        "abs_pos_embed": False,
        "rope": True,
        "pool_type": "ap",
        "attn_pool_mlp_dim": None,
        "attn_pool_qkv_bias": False,
        "attn_pool_qk_norm": True,
        "attn_pool_proj": False,
        "text_mask_mode": "eos",
        "pad_token_id": 0,
        "norm_layer_type": "RMSNorm",
        "mlp_layer_type": "SwiGLU_FFN",
        "qkv_bias": False,
        "attn_proj_bias": False,
        "mlp_bias": False,
        "qk_norm": True,
    },
)
registry.register_model_config(
    "transformer_encoder_rope_ap_gpt2",
    TransformerEncoder,
    config={
        "vocab_size": 50260,
        "mlp_dim": 1408,
        "causal_mask": False,
        "abs_pos_embed": False,
        "rope": True,
        "pool_type": "ap",
        "attn_pool_mlp_dim": None,
        "attn_pool_qkv_bias": False,
        "attn_pool_qk_norm": True,
        "attn_pool_proj": False,
        "pad_token_id": 50259,
        "eos_token_id": 50258,
        "norm_layer_type": "RMSNorm",
        "mlp_layer_type": "SwiGLU_FFN",
        "qkv_bias": False,
        "attn_proj_bias": False,
        "mlp_bias": False,
        "qk_norm": True,
    },
)
registry.register_model_config(
    "transformer_encoder_rope_ap_large",
    TransformerEncoder,
    config={
        "hidden_dim": 1024,
        "num_heads": 16,
        "mlp_dim": 2816,
        "output_dim": 1024,
        "causal_mask": False,
        "abs_pos_embed": False,
        "rope": True,
        "pool_type": "ap",
        "attn_pool_mlp_dim": None,
        "attn_pool_qkv_bias": False,
        "attn_pool_qk_norm": True,
        "attn_pool_proj": False,
        "text_mask_mode": "eos",
        "pad_token_id": 0,
        "norm_layer_type": "RMSNorm",
        "mlp_layer_type": "SwiGLU_FFN",
        "qkv_bias": False,
        "attn_proj_bias": False,
        "mlp_bias": False,
        "qk_norm": True,
    },
)
registry.register_model_config(
    "transformer_encoder_rope_ap_large_gpt2",
    TransformerEncoder,
    config={
        "vocab_size": 50260,
        "hidden_dim": 1024,
        "num_heads": 16,
        "mlp_dim": 2816,
        "output_dim": 1024,
        "causal_mask": False,
        "abs_pos_embed": False,
        "rope": True,
        "pool_type": "ap",
        "attn_pool_mlp_dim": None,
        "attn_pool_qkv_bias": False,
        "attn_pool_qk_norm": True,
        "attn_pool_proj": False,
        "pad_token_id": 50259,
        "eos_token_id": 50258,
        "norm_layer_type": "RMSNorm",
        "mlp_layer_type": "SwiGLU_FFN",
        "qkv_bias": False,
        "attn_proj_bias": False,
        "mlp_bias": False,
        "qk_norm": True,
    },
)
