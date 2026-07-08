"""Local OpenPI-compatible Pi05 flow policy components."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def posemb_sincos(position: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """Return sine/cosine timestep embeddings matching the Pi0/Pi05 convention."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")
    fraction = torch.linspace(0.0, 1.0, embedding_dim // 2, device=position.device, dtype=position.dtype)
    periods = 0.004 * (4.0 / 0.004) ** fraction
    sinusoid_input = position[:, None] * (2.0 * torch.pi / periods[None, :])
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1)


class Pi05PrefixEncoder(nn.Module):
    """Encode Pi05 prefix inputs: image tokens, prompt tokens, and discrete-state tokens."""

    def __init__(
        self,
        *,
        state_dim: int,
        camera_count: int,
        hidden_dim: int,
        max_token_len: int,
        vocab_size: int,
        restored_vocab_size: int = 512,
        fallback_bucket_count: int = 8192,
        freeze_prompt_embedding: bool = False,
        vision_encoder_backend: str = "local_siglip_like",
        language_encoder_backend: str = "local_gemma_like",
        restore_prefix_llm_parameters: bool = False,
        execute_prefix_llm_tokens: bool = False,
        execute_prefix_llm_context: bool = False,
    ) -> None:
        super().__init__()
        self.camera_count = camera_count
        self.max_token_len = max_token_len
        self.vision_encoder_backend = vision_encoder_backend
        self.language_encoder_backend = language_encoder_backend
        self.restore_prefix_llm_parameters = restore_prefix_llm_parameters
        self.execute_prefix_llm_tokens = execute_prefix_llm_tokens
        self.execute_prefix_llm_context = execute_prefix_llm_context
        self.last_image_token_grid = (0, 0)
        if vision_encoder_backend == "orbax_paligemma_vision_bridge":
            self.image_encoder = LocalPaliGemmaVisionBridgeImageEncoder(hidden_dim=hidden_dim)
            self.image_patch_stride = self.image_encoder.patch_stride
        else:
            self.image_encoder = LocalSigLIPLikeImageEncoder(hidden_dim=hidden_dim)
            self.image_patch_stride = self.image_encoder.patch_stride
        self.prompt_encoder = LocalGemmaLikePromptEncoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            restored_vocab_size=restored_vocab_size,
            fallback_bucket_count=fallback_bucket_count,
            freeze_embedding=freeze_prompt_embedding,
        )
        self.prefix_llm = (
            Kai0PrefixLanguageLLMParameterBank(hidden_dim=hidden_dim)
            if restore_prefix_llm_parameters
            else None
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.prefix_token_norm = nn.LayerNorm(hidden_dim)
        self.context_encoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU())

    def forward(
        self,
        state: torch.Tensor,
        images: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        state_token = self.state_encoder(state.reshape(state.shape[0], -1))[:, None, :]
        token_features = self.prompt_encoder(prompt_tokens)
        mask = prompt_mask.to(token_features.dtype)[..., None]
        prefix_tokens = [state_token, token_features]
        prefix_mask = [torch.ones((state.shape[0], 1, 1), device=state.device, dtype=token_features.dtype), mask]
        if self.camera_count:
            batch, cameras, steps, height, width, channels = images.shape
            image_batch = images.mean(dim=2).reshape(batch * cameras, height, width, channels).permute(0, 3, 1, 2)
            encoded = self.image_encoder(image_batch)
            _, encoded_dim, grid_h, grid_w = encoded.shape
            self.last_image_token_grid = (grid_h, grid_w)
            image_tokens = encoded.reshape(batch, cameras, encoded_dim, grid_h, grid_w).permute(0, 1, 3, 4, 2)
            image_tokens = image_tokens.reshape(batch, cameras * grid_h * grid_w, encoded_dim)
            prefix_tokens.append(image_tokens)
            prefix_mask.append(torch.ones((*image_tokens.shape[:2], 1), device=state.device, dtype=token_features.dtype))
        tokens = self.prefix_token_norm(torch.cat(prefix_tokens, dim=1))
        masks = torch.cat(prefix_mask, dim=1)
        if self.execute_prefix_llm_tokens and self.prefix_llm is not None:
            with torch.no_grad():
                tokens = self.prefix_llm(tokens)
                tokens = torch.nan_to_num(tokens, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        pooled = (tokens * masks).sum(dim=1) / masks.sum(dim=1).clamp_min(1.0)
        context = self.context_encoder(pooled)
        if self.execute_prefix_llm_tokens:
            context = torch.nan_to_num(context, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        if not self.execute_prefix_llm_tokens and self.execute_prefix_llm_context and self.prefix_llm is not None:
            context = self.prefix_llm(context[:, None, :])[:, 0, :]
        return context

    def image_token_grid(self, height: int, width: int) -> tuple[int, int]:
        stride = int(self.image_patch_stride)
        return height // stride, width // stride


class LocalSigLIPLikeImageEncoder(nn.Module):
    """Small image-token encoder with a SigLIP-compatible replacement boundary."""

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.patch_stride = 4
        self.patch_encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )

    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        return self.patch_encoder(image_batch)


class LocalPaliGemmaVisionBridgeImageEncoder(nn.Module):
    """Vision bridge whose patch embedding can load Kai0 PaliGemma img.embedding."""

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.patch_stride = 14
        self.patch_embedding = nn.Conv2d(3, 1152, kernel_size=14, stride=14)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 256, 1152))
        self.transformer = LocalPaliGemmaImageTransformer()
        self.prefix_projection = nn.Sequential(
            nn.LayerNorm(1152),
            nn.Linear(1152, hidden_dim),
            nn.SiLU(),
        )
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tokens = self.patch_embedding(image_batch)
            batch, channels, grid_h, grid_w = tokens.shape
            flat_tokens = tokens.permute(0, 2, 3, 1).reshape(batch, grid_h * grid_w, channels)
            if flat_tokens.shape[1] <= self.pos_embedding.shape[1]:
                flat_tokens = flat_tokens + self.pos_embedding[:, : flat_tokens.shape[1], :].to(
                    device=flat_tokens.device,
                    dtype=flat_tokens.dtype,
                )
            flat_tokens = self.transformer(flat_tokens)
            projected = self.prefix_projection(flat_tokens.reshape(batch * grid_h * grid_w, channels))
        return projected.reshape(batch, grid_h, grid_w, -1).permute(0, 3, 1, 2)


class LocalPaliGemmaImageTransformer(nn.Module):
    """Frozen PaliGemma image Transformer block bank matching Orbax parameter shapes."""

    def __init__(self, *, num_layers: int = 27, hidden_dim: int = 1152, mlp_dim: int = 4304, num_heads: int = 16, head_dim: int = 72) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.layernorm_0_bias = nn.Parameter(torch.zeros(num_layers, hidden_dim), requires_grad=False)
        self.layernorm_0_scale = nn.Parameter(torch.ones(num_layers, hidden_dim), requires_grad=False)
        self.layernorm_1_bias = nn.Parameter(torch.zeros(num_layers, hidden_dim), requires_grad=False)
        self.layernorm_1_scale = nn.Parameter(torch.ones(num_layers, hidden_dim), requires_grad=False)
        self.mlp_dense_0_bias = nn.Parameter(torch.zeros(num_layers, mlp_dim), requires_grad=False)
        self.mlp_dense_0_kernel = nn.Parameter(torch.empty(num_layers, hidden_dim, mlp_dim), requires_grad=False)
        self.mlp_dense_1_bias = nn.Parameter(torch.zeros(num_layers, hidden_dim), requires_grad=False)
        self.mlp_dense_1_kernel = nn.Parameter(torch.empty(num_layers, mlp_dim, hidden_dim), requires_grad=False)
        self.attn_key_bias = nn.Parameter(torch.zeros(num_layers, num_heads, head_dim), requires_grad=False)
        self.attn_key_kernel = nn.Parameter(torch.empty(num_layers, hidden_dim, num_heads, head_dim), requires_grad=False)
        self.attn_out_bias = nn.Parameter(torch.zeros(num_layers, hidden_dim), requires_grad=False)
        self.attn_out_kernel = nn.Parameter(torch.empty(num_layers, num_heads, head_dim, hidden_dim), requires_grad=False)
        self.attn_query_bias = nn.Parameter(torch.zeros(num_layers, num_heads, head_dim), requires_grad=False)
        self.attn_query_kernel = nn.Parameter(torch.empty(num_layers, hidden_dim, num_heads, head_dim), requires_grad=False)
        self.attn_value_bias = nn.Parameter(torch.zeros(num_layers, num_heads, head_dim), requires_grad=False)
        self.attn_value_kernel = nn.Parameter(torch.empty(num_layers, hidden_dim, num_heads, head_dim), requires_grad=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, parameter in self.named_parameters():
            if "kernel" in name:
                nn.init.normal_(parameter, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for layer_idx in range(self.num_layers):
            residual = tokens
            hidden = F.layer_norm(
                tokens,
                (self.hidden_dim,),
                weight=self.layernorm_0_scale[layer_idx],
                bias=self.layernorm_0_bias[layer_idx],
            )
            query = torch.einsum("btd,dhm->bthm", hidden, self.attn_query_kernel[layer_idx]) + self.attn_query_bias[layer_idx]
            key = torch.einsum("btd,dhm->bthm", hidden, self.attn_key_kernel[layer_idx]) + self.attn_key_bias[layer_idx]
            value = torch.einsum("btd,dhm->bthm", hidden, self.attn_value_kernel[layer_idx]) + self.attn_value_bias[layer_idx]
            attended = F.scaled_dot_product_attention(
                query.permute(0, 2, 1, 3),
                key.permute(0, 2, 1, 3),
                value.permute(0, 2, 1, 3),
            ).permute(0, 2, 1, 3)
            attn_out = torch.einsum("bthm,hmd->btd", attended, self.attn_out_kernel[layer_idx]) + self.attn_out_bias[layer_idx]
            tokens = residual + attn_out

            residual = tokens
            hidden = F.layer_norm(
                tokens,
                (self.hidden_dim,),
                weight=self.layernorm_1_scale[layer_idx],
                bias=self.layernorm_1_bias[layer_idx],
            )
            hidden = F.gelu(torch.einsum("btd,dm->btm", hidden, self.mlp_dense_0_kernel[layer_idx]) + self.mlp_dense_0_bias[layer_idx])
            hidden = torch.einsum("btm,md->btd", hidden, self.mlp_dense_1_kernel[layer_idx]) + self.mlp_dense_1_bias[layer_idx]
            tokens = residual + hidden
        return tokens


class LocalGemmaLikePromptEncoder(nn.Module):
    """Prompt encoder with a Gemma-sized token-id boundary and bounded trainable storage."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        restored_vocab_size: int = 512,
        fallback_bucket_count: int = 8192,
        freeze_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.restored_vocab_size = min(restored_vocab_size, vocab_size)
        self.fallback_bucket_count = fallback_bucket_count
        self.freeze_embedding = freeze_embedding
        embedding_dtype = torch.float16 if freeze_embedding else torch.float32
        self.token_embedding = nn.Embedding(
            self.restored_vocab_size,
            hidden_dim,
            padding_idx=0,
            dtype=embedding_dtype,
        )
        self.token_embedding.weight.requires_grad = not freeze_embedding
        self.fallback_embedding = nn.Embedding(fallback_bucket_count, hidden_dim, padding_idx=0)
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, prompt_tokens: torch.Tensor) -> torch.Tensor:
        token_ids = prompt_tokens.long().clamp(min=0, max=max(self.vocab_size - 1, 0))
        restored_ids = token_ids.clamp(max=self.restored_vocab_size - 1)
        restored_features = self.token_embedding(restored_ids)
        fallback_ids = ((token_ids - self.restored_vocab_size) % max(self.fallback_bucket_count - 1, 1)) + 1
        fallback_ids = torch.where(token_ids == 0, torch.zeros_like(fallback_ids), fallback_ids)
        fallback_features = self.fallback_embedding(fallback_ids.clamp(max=self.fallback_bucket_count - 1))
        restored_mask = (token_ids < self.restored_vocab_size)[..., None]
        return self.final_norm(torch.where(restored_mask, restored_features, fallback_features))


class Kai0PrefixLanguageLLMParameterBank(nn.Module):
    """Frozen parameter bank for Kai0/OpenPI prefix language LLM weights."""

    def __init__(
        self,
        *,
        layer_count: int = 18,
        hidden_dim: int = 2048,
        q_heads: int = 8,
        kv_heads: int = 1,
        head_dim: int = 256,
        mlp_dim: int = 16384,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.attn_out_kernel = nn.Parameter(
            torch.empty(layer_count, q_heads, head_dim, hidden_dim, dtype=dtype),
            requires_grad=False,
        )
        self.attn_kv_kernel = nn.Parameter(
            torch.empty(layer_count, 2, kv_heads, hidden_dim, head_dim, dtype=dtype),
            requires_grad=False,
        )
        self.attn_q_kernel = nn.Parameter(
            torch.empty(layer_count, q_heads, hidden_dim, head_dim, dtype=dtype),
            requires_grad=False,
        )
        self.mlp_gating_kernel = nn.Parameter(
            torch.empty(layer_count, 2, hidden_dim, mlp_dim, dtype=dtype),
            requires_grad=False,
        )
        self.mlp_linear_kernel = nn.Parameter(
            torch.empty(layer_count, mlp_dim, hidden_dim, dtype=dtype),
            requires_grad=False,
        )
        self.pre_attention_norm_scale = nn.Parameter(
            torch.ones(layer_count, hidden_dim, dtype=dtype),
            requires_grad=False,
        )
        self.pre_ffw_norm_scale = nn.Parameter(
            torch.ones(layer_count, hidden_dim, dtype=dtype),
            requires_grad=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, parameter in self.named_parameters():
            if "kernel" in name:
                nn.init.normal_(parameter, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        original_dtype = tokens.dtype
        hidden = tokens.float()
        for layer_idx in range(int(self.attn_q_kernel.shape[0])):
            residual = hidden
            normed = self._rms_norm(hidden) * (1.0 + self.pre_attention_norm_scale[layer_idx].float())
            query = torch.einsum("btd,hdk->bthk", normed, self.attn_q_kernel[layer_idx].float())
            key_value = torch.einsum("btd,ckdh->btckh", normed, self.attn_kv_kernel[layer_idx].float())
            key = key_value[:, :, 0, :, :]
            value = key_value[:, :, 1, :, :]
            if key.shape[2] == 1 and query.shape[2] != 1:
                key = key.expand(-1, -1, query.shape[2], -1)
                value = value.expand(-1, -1, query.shape[2], -1)
            attended = F.scaled_dot_product_attention(
                query.permute(0, 2, 1, 3),
                key.permute(0, 2, 1, 3),
                value.permute(0, 2, 1, 3),
            ).permute(0, 2, 1, 3)
            hidden = residual + torch.einsum("bthk,hkd->btd", attended, self.attn_out_kernel[layer_idx].float())
            hidden = torch.nan_to_num(hidden, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

            residual = hidden
            normed = self._rms_norm(hidden) * (1.0 + self.pre_ffw_norm_scale[layer_idx].float())
            gated = torch.einsum("btd,cdm->btcm", normed, self.mlp_gating_kernel[layer_idx].float())
            mlp_hidden = F.gelu(gated[:, :, 0, :]) * gated[:, :, 1, :]
            hidden = residual + torch.einsum("btm,md->btd", mlp_hidden, self.mlp_linear_kernel[layer_idx].float())
            hidden = torch.nan_to_num(hidden, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        return hidden.to(dtype=original_dtype)

    @staticmethod
    def _rms_norm(tokens: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return tokens * torch.rsqrt(tokens.pow(2).mean(dim=-1, keepdim=True) + eps)


class Pi05ActionExpert(nn.Module):
    """Encode noisy action suffix tokens with Kai0/OpenPI-style projection boundaries."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        action_dim: int,
        expert_hidden_dim: int = 1024,
        time_embedding_dim: int = 1024,
        restore_suffix_llm_parameters: bool = False,
        execute_suffix_llm_parameters: bool = False,
    ) -> None:
        super().__init__()
        self.expert_hidden_dim = expert_hidden_dim
        self.time_embedding_dim = time_embedding_dim
        self.restore_suffix_llm_parameters = restore_suffix_llm_parameters
        self.execute_suffix_llm_parameters = execute_suffix_llm_parameters
        self.action_in_proj = nn.Linear(action_dim, expert_hidden_dim)
        self.time_mlp_in = nn.Linear(time_embedding_dim, expert_hidden_dim)
        self.time_mlp_out = nn.Linear(expert_hidden_dim, expert_hidden_dim)
        self.prefix_context_proj = nn.Linear(hidden_dim, expert_hidden_dim)
        self.action_norm = nn.LayerNorm(expert_hidden_dim)
        self.action_activation = nn.SiLU()
        self.action_out_proj = nn.Linear(expert_hidden_dim, action_dim)
        self.suffix_llm = (
            Kai0SuffixActionExpertLLMParameterBank(hidden_dim=expert_hidden_dim)
            if restore_suffix_llm_parameters
            else None
        )

    def forward(self, prefix_context: torch.Tensor, noisy_actions: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        action_tokens = self.action_in_proj(noisy_actions)
        time_features = self.time_mlp_out(self.action_activation(self.time_mlp_in(posemb_sincos(timestep, self.time_embedding_dim))))
        context_tokens = self.prefix_context_proj(prefix_context)[:, None, :]
        conditioned_actions = self.action_norm(action_tokens + time_features[:, None, :] + context_tokens)
        if self.execute_suffix_llm_parameters and self.suffix_llm is not None:
            conditioned_actions = self.suffix_llm(conditioned_actions, prefix_context=self.prefix_context_proj(prefix_context))
        return self.action_out_proj(self.action_activation(conditioned_actions))


class Kai0SuffixActionExpertLLMParameterBank(nn.Module):
    """Frozen parameter bank for Kai0/OpenPI suffix action-expert LLM weights."""

    def __init__(
        self,
        *,
        layer_count: int = 18,
        hidden_dim: int = 1024,
        q_heads: int = 8,
        kv_heads: int = 1,
        head_dim: int = 256,
        mlp_dim: int = 4096,
        dense_dim: int = 3072,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.final_norm_dense_bias = nn.Parameter(torch.zeros(dense_dim, dtype=dtype), requires_grad=False)
        self.final_norm_dense_kernel = nn.Parameter(torch.empty(hidden_dim, dense_dim, dtype=dtype), requires_grad=False)
        self.attn_out_kernel = nn.Parameter(
            torch.empty(layer_count, q_heads, head_dim, hidden_dim, dtype=dtype),
            requires_grad=False,
        )
        self.attn_kv_kernel = nn.Parameter(
            torch.empty(layer_count, 2, kv_heads, hidden_dim, head_dim, dtype=dtype),
            requires_grad=False,
        )
        self.attn_q_kernel = nn.Parameter(
            torch.empty(layer_count, q_heads, hidden_dim, head_dim, dtype=dtype),
            requires_grad=False,
        )
        self.mlp_gating_kernel = nn.Parameter(
            torch.empty(layer_count, 2, hidden_dim, mlp_dim, dtype=dtype),
            requires_grad=False,
        )
        self.mlp_linear_kernel = nn.Parameter(
            torch.empty(layer_count, mlp_dim, hidden_dim, dtype=dtype),
            requires_grad=False,
        )
        self.pre_attention_norm_dense_bias = nn.Parameter(
            torch.zeros(layer_count, dense_dim, dtype=dtype),
            requires_grad=False,
        )
        self.pre_attention_norm_dense_kernel = nn.Parameter(
            torch.empty(layer_count, hidden_dim, dense_dim, dtype=dtype),
            requires_grad=False,
        )
        self.pre_ffw_norm_dense_bias = nn.Parameter(
            torch.zeros(layer_count, dense_dim, dtype=dtype),
            requires_grad=False,
        )
        self.pre_ffw_norm_dense_kernel = nn.Parameter(
            torch.empty(layer_count, hidden_dim, dense_dim, dtype=dtype),
            requires_grad=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, parameter in self.named_parameters():
            if "kernel" in name:
                nn.init.normal_(parameter, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, *, prefix_context: torch.Tensor) -> torch.Tensor:
        original_dtype = tokens.dtype
        hidden = tokens.float()
        conditioning = prefix_context.float()
        for layer_idx in range(int(self.attn_q_kernel.shape[0])):
            attn_scale, attn_shift, attn_gate = self._adaptive_norm_parts(
                conditioning,
                kernel=self.pre_attention_norm_dense_kernel[layer_idx].float(),
                bias=self.pre_attention_norm_dense_bias[layer_idx].float(),
            )
            normed = self._rms_norm(hidden)
            normed = normed * (1.0 + attn_scale[:, None, :]) + attn_shift[:, None, :]
            query = torch.einsum("btd,hdk->bthk", normed, self.attn_q_kernel[layer_idx].float())
            key_value = torch.einsum("btd,ckdh->btckh", normed, self.attn_kv_kernel[layer_idx].float())
            key = key_value[:, :, 0, :, :]
            value = key_value[:, :, 1, :, :]
            if key.shape[2] == 1 and query.shape[2] != 1:
                key = key.expand(-1, -1, query.shape[2], -1)
                value = value.expand(-1, -1, query.shape[2], -1)
            attended = F.scaled_dot_product_attention(
                query.permute(0, 2, 1, 3),
                key.permute(0, 2, 1, 3),
                value.permute(0, 2, 1, 3),
            ).permute(0, 2, 1, 3)
            attn_out = torch.einsum("bthk,hkd->btd", attended, self.attn_out_kernel[layer_idx].float())
            hidden = hidden + attn_gate[:, None, :] * attn_out
            hidden = torch.nan_to_num(hidden, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

            mlp_scale, mlp_shift, mlp_gate = self._adaptive_norm_parts(
                conditioning,
                kernel=self.pre_ffw_norm_dense_kernel[layer_idx].float(),
                bias=self.pre_ffw_norm_dense_bias[layer_idx].float(),
            )
            normed = self._rms_norm(hidden)
            normed = normed * (1.0 + mlp_scale[:, None, :]) + mlp_shift[:, None, :]
            gated = torch.einsum("btd,cdm->btcm", normed, self.mlp_gating_kernel[layer_idx].float())
            mlp_hidden = F.gelu(gated[:, :, 0, :]) * gated[:, :, 1, :]
            mlp_out = torch.einsum("btm,md->btd", mlp_hidden, self.mlp_linear_kernel[layer_idx].float())
            hidden = hidden + mlp_gate[:, None, :] * mlp_out
            hidden = torch.nan_to_num(hidden, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        final_scale, final_shift, _ = self._adaptive_norm_parts(
            conditioning,
            kernel=self.final_norm_dense_kernel.float(),
            bias=self.final_norm_dense_bias.float(),
        )
        hidden = self._rms_norm(hidden)
        hidden = hidden * (1.0 + final_scale[:, None, :]) + final_shift[:, None, :]
        return hidden.to(dtype=original_dtype)

    @staticmethod
    def _rms_norm(tokens: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return tokens * torch.rsqrt(tokens.pow(2).mean(dim=-1, keepdim=True) + eps)

    @staticmethod
    def _adaptive_norm_parts(
        conditioning: torch.Tensor,
        *,
        kernel: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = torch.matmul(conditioning, kernel) + bias
        shift, scale, gate = values.chunk(3, dim=-1)
        return scale, shift, torch.sigmoid(gate)


class Pi05FlowMatchingActionPolicy(nn.Module):
    """Compact Pi05-style flow policy with OpenPI-like prefix/action-expert boundaries."""

    def __init__(
        self,
        *,
        state_dim: int,
        camera_count: int,
        hidden_dim: int,
        action_horizon: int,
        action_dim: int,
        max_token_len: int,
        vocab_size: int = 512,
        restored_vocab_size: int = 512,
        fallback_bucket_count: int = 8192,
        freeze_prompt_embedding: bool = False,
        action_expert_hidden_dim: int = 1024,
        time_embedding_dim: int = 1024,
        vision_encoder_backend: str = "local_siglip_like",
        language_encoder_backend: str = "local_gemma_like",
        restore_prefix_llm_parameters: bool = False,
        restore_suffix_llm_parameters: bool = False,
        execute_prefix_llm_tokens: bool = False,
        execute_prefix_llm_context: bool = False,
        execute_suffix_llm_parameters: bool = False,
    ) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.camera_count = camera_count
        self.max_token_len = max_token_len
        self.hidden_dim = hidden_dim
        self.action_expert_hidden_dim = action_expert_hidden_dim
        self.time_embedding_dim = time_embedding_dim
        self.restore_prefix_llm_parameters = restore_prefix_llm_parameters
        self.restore_suffix_llm_parameters = restore_suffix_llm_parameters
        self.execute_prefix_llm_tokens = execute_prefix_llm_tokens
        self.execute_prefix_llm_context = execute_prefix_llm_context
        self.execute_suffix_llm_parameters = execute_suffix_llm_parameters
        self.prefix_encoder = Pi05PrefixEncoder(
            state_dim=state_dim,
            camera_count=camera_count,
            hidden_dim=hidden_dim,
            max_token_len=max_token_len,
            vocab_size=vocab_size,
            restored_vocab_size=restored_vocab_size,
            fallback_bucket_count=fallback_bucket_count,
            freeze_prompt_embedding=freeze_prompt_embedding,
            vision_encoder_backend=vision_encoder_backend,
            language_encoder_backend=language_encoder_backend,
            restore_prefix_llm_parameters=restore_prefix_llm_parameters,
            execute_prefix_llm_tokens=execute_prefix_llm_tokens,
            execute_prefix_llm_context=execute_prefix_llm_context,
        )
        self.action_expert = Pi05ActionExpert(
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            expert_hidden_dim=action_expert_hidden_dim,
            time_embedding_dim=time_embedding_dim,
            restore_suffix_llm_parameters=restore_suffix_llm_parameters,
            execute_suffix_llm_parameters=execute_suffix_llm_parameters,
        )

    def forward(
        self,
        state: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        noisy_actions: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        prefix_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noisy_actions is None or timestep is None:
            raise ValueError("noisy_actions and timestep are required")
        if prefix_context is None:
            if state is None or images is None or prompt_tokens is None or prompt_mask is None:
                raise ValueError("state, images, prompt_tokens, and prompt_mask are required without prefix_context")
            prefix_context = self.prefix_encoder(state, images, prompt_tokens, prompt_mask)
        return self.action_expert(prefix_context, noisy_actions, timestep)
