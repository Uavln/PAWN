# -*- coding: utf-8 -*-
"""
PAWN: Progress-Aware World Models for UAV Vision-and-Language Navigation.

Qwen2.5-VL backbone + WorldModel:
- backbone: Qwen2.5-VL, multimodal + language model.
- world_model: optional progress-aware world model head with two branches:
    * WM (world-model) loss: predict the latent of the next top-down view for
      each future action step (future-view latent supervision).
    * progress loss: predict task progress after a candidate action sequence.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
except ImportError:
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLForConditionalGeneration,
    )


@dataclass
class NavCausalLMOutputWithPast(CausalLMOutputWithPast):
    lm_loss: Optional[torch.FloatTensor] = None
    wm_loss: Optional[torch.FloatTensor] = None
    progress_loss: Optional[torch.FloatTensor] = None
    progress_pred: Optional[torch.FloatTensor] = None


class ModelConfig(Qwen2_5_VLConfig):
    """PAWN config: adds a switch to enable the world-model head."""
    model_type = "pawn"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class WorldModel(nn.Module):
    """Progress-aware world model: future-view latent prediction + progress head."""

    MAX_FUTURE_STEPS = 8

    def __init__(self, config: ModelConfig, hidden_size: int):
        super().__init__()
        self.config = config

        hidden_size = hidden_size
        self.image_ln_1 = nn.LayerNorm(hidden_size)
        self.image_ln_2 = nn.LayerNorm(hidden_size)
        self.cross_attention = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
        self.image_residual_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

        # Task progress prediction head.
        # All input tokens of a sample serve as the query and cross-attend to the
        # assistant-generated action tokens, yielding a representation of the
        # predicted state after executing that action sequence. This is pooled and
        # mapped to a scalar logit; after sigmoid it is the achievable task
        # progress in [0, 1]. At inference, different rollouts can be scored and the
        # one with the highest progress selected.
        self.progress_cross_attention = nn.MultiheadAttention(
            hidden_size, 8, batch_first=True
        )
        self.progress_ln = nn.LayerNorm(hidden_size)
        self.progress_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
        )

    def compute_progress_loss(
        self,
        hidden_states: torch.Tensor,
        token_positions: Dict[str, List[Optional[int]]],
        progress_targets: Optional[torch.Tensor],
        state_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Task progress regression loss (conditioned on the action sequence).

        - Each sample uses all input tokens as the query and cross-attends to the
          assistant action tokens (the label span) to obtain the state
          representation after executing that action sequence, then masked
          mean-pools over the query positions and applies an MLP to get the
          progress logit.
        - Progress is determined by the action tokens, so at inference different
          rollouts yield different progress values, allowing selection of the
          highest-progress sequence.
        - cross_attention / progress_head are each called exactly once per batch so
          that submodule call counts are identical across ranks under ZeRO-3;
          invalid samples are masked out of the loss via valid_mask.

        Args:
            hidden_states: [B, seq_len, H] last-layer hidden states of the backbone.
            token_positions: contains label_starts / label_nums (other fields ignored).
            progress_targets: [B] in [0, 1]; <0 means the sample has no label.
        Returns:
            (progress_loss or None, progress_pred[B] detached sigmoid).
        """
        batch_size = hidden_states.shape[0]
        label_starts = token_positions["label_starts"]
        label_nums = token_positions["label_nums"]
        device = hidden_states.device
        dtype = hidden_states.dtype
        hidden_dim = hidden_states.shape[-1]

        per_sample_state = []
        per_sample_action = []
        valid_mask = torch.zeros(batch_size, device=device, dtype=torch.float32)
        for i in range(batch_size):
            label_start = label_starts[i]
            label_num = label_nums[i]

            has_valid = label_start is not None and label_num is not None and label_num > 0
            state_features = hidden_states[i]
            if has_valid:
                action_features = hidden_states[i, label_start : label_start + label_num, :]
                has_valid = action_features.shape[0] > 0

            if not has_valid:
                action_features = hidden_states[i, :1, :]
            else:
                valid_mask[i] = 1.0

            per_sample_state.append(state_features)
            per_sample_action.append(action_features)

        max_state_len = max(1, max(x.shape[0] for x in per_sample_state))
        max_action_len = max(1, max(x.shape[0] for x in per_sample_action))

        state_batch = torch.zeros(batch_size, max_state_len, hidden_dim, device=device, dtype=dtype)
        action_batch = torch.zeros(batch_size, max_action_len, hidden_dim, device=device, dtype=dtype)
        state_valid = torch.zeros(batch_size, max_state_len, device=device, dtype=torch.bool)
        # True marks a padding position (ignored in cross-attention).
        action_padding = torch.ones(batch_size, max_action_len, device=device, dtype=torch.bool)
        for i in range(batch_size):
            sl = per_sample_state[i].shape[0]
            al = per_sample_action[i].shape[0]
            state_batch[i, :sl, :] = per_sample_state[i]
            action_batch[i, :al, :] = per_sample_action[i]
            state_valid[i, :sl] = True
            # Keep at least one non-padding key per row to avoid NaN from a fully masked row.
            action_padding[i, :al] = False

        # For batched scoring (right padding), padding query positions must be
        # excluded from pooling, otherwise the pooled mean is polluted by padding
        # hidden states and becomes inconsistent with single-sample results.
        if state_attention_mask is not None:
            am = state_attention_mask.to(device=device, dtype=torch.bool)
            if am.shape[1] >= max_state_len:
                state_valid = state_valid & am[:, :max_state_len]
            else:
                state_valid[:, : am.shape[1]] = state_valid[:, : am.shape[1]] & am

        attended, _ = self.progress_cross_attention(
            state_batch, action_batch, action_batch, key_padding_mask=action_padding
        )
        attended = self.progress_ln(attended + state_batch)

        mask = state_valid.unsqueeze(-1).to(attended.dtype)
        pooled = (attended * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.progress_head(pooled).squeeze(-1)
        progress_pred = torch.sigmoid(logits.detach().float())

        if progress_targets is None:
            return None, progress_pred

        target = progress_targets.to(device=device, dtype=torch.float32)
        valid_mask = valid_mask * (target >= 0).float()
        if valid_mask.sum() == 0:
            return None, progress_pred

        per_sample = F.binary_cross_entropy_with_logits(
            logits.float(), target.clamp(0.0, 1.0), reduction="none"
        )
        progress_loss = (per_sample * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
        return progress_loss, progress_pred

    def _predict_next_image(
        self,
        image_features: torch.Tensor,
        action_features: torch.Tensor,
        action_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Use cur_view tokens as query and cross-attend to action tokens to predict the next_view embedding."""
        attended, _ = self.cross_attention(
            image_features,
            action_features,
            action_features,
            key_padding_mask=action_key_padding_mask,
        )
        h = self.image_ln_1(attended + image_features)
        h = self.image_residual_mlp(h)
        return self.image_ln_2(h)

    def compute_wm_loss(
        self,
        next_image_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        token_positions: Dict[str, List[Optional[int]]],
        next_image_offsets: List[int],
        next_view_step_starts: Optional[List[List[int]]] = None,
        action_token_ends_per_sample: Optional[List[List[int]]] = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """
        Every-step fine-grained WM loss.
        - Each sample always runs MAX_FUTURE_STEPS predictions to keep the
          parameter all-gather order consistent across ranks under ZeRO-3.
        - For each k=1..K, cross-attend the tokens of the first k actions with the
          cur_view tokens; the predicted feature is compared against the visual
          embedding of the k-th next_view via a cosine distance loss.
        - Losses over the K steps within a sample are averaged, then averaged over
          the batch dimension.

        Args:
            next_image_embeds: [N_total_img_tokens, H] flattened embeddings from backbone.visual.
            hidden_states:     [B, seq_len, H] last-layer hidden states of the backbone.
            token_positions:   contains image_starts / image_ends / label_starts / label_nums.
            next_image_offsets: cumulative offsets of length (total next_view images in B + 1);
                               the j-th image occupies next_image_embeds[offsets[j]:offsets[j+1]].
            next_view_step_starts: per-sample (start_image_idx, end_image_idx_exclusive).
            action_token_ends_per_sample: per-sample cumulative token count of the first k actions (k=1..K).
        """
        batch_size = hidden_states.shape[0]
        image_starts = token_positions["image_starts"]
        image_ends = token_positions["image_ends"]
        label_starts = token_positions["label_starts"]
        label_nums = token_positions["label_nums"]

        per_sample_image_features = []
        per_sample_action_features = []
        per_sample_meta = []
        max_image_len = 1
        max_action_len = 1

        for i in range(batch_size):
            image_start = image_starts[i]
            image_end = image_ends[i]
            label_start = label_starts[i]
            label_num = label_nums[i]

            has_valid_tokens = (
                image_start is not None
                and image_end is not None
                and label_start is not None
                and label_num is not None
                and label_num > 0
                and image_end > image_start
            )
            if has_valid_tokens:
                image_features = hidden_states[i, image_start:image_end, :]
                action_features = hidden_states[
                    i, label_start : label_start + label_num, :
                ]
                has_valid_tokens = image_features.shape[0] > 0 and action_features.shape[0] > 0
            else:
                image_features = hidden_states[i, :1, :]
                action_features = hidden_states[i, :1, :]

            if not has_valid_tokens:
                image_features = hidden_states[i, :1, :]
                action_features = hidden_states[i, :1, :]
            image_len = image_features.shape[0]

            # Take the step range and action boundaries for this sample.
            if next_view_step_starts is None or action_token_ends_per_sample is None:
                # Legacy path: treat the whole action span as a single step.
                img_start_idx, img_end_idx = i, i + 1
                action_ends = [action_features.shape[0]]
            else:
                img_start_idx, img_end_idx = next_view_step_starts[i]
                action_ends = list(action_token_ends_per_sample[i])

            per_sample_image_features.append(image_features)
            per_sample_action_features.append(action_features)
            per_sample_meta.append(
                {
                    "has_valid_tokens": has_valid_tokens,
                    "image_len": image_len,
                    "action_len": action_features.shape[0],
                    "img_start_idx": img_start_idx,
                    "img_end_idx": img_end_idx,
                    "action_ends": action_ends,
                }
            )
            max_image_len = max(max_image_len, image_features.shape[0])
            max_action_len = max(max_action_len, action_features.shape[0])

        device = hidden_states.device
        dtype = hidden_states.dtype
        image_batch = torch.zeros(
            batch_size, max_image_len, hidden_states.shape[-1], device=device, dtype=dtype
        )
        image_valid_mask = torch.zeros(batch_size, max_image_len, device=device, dtype=torch.bool)
        for i, image_features in enumerate(per_sample_image_features):
            length = image_features.shape[0]
            image_batch[i, :length, :] = image_features
            image_valid_mask[i, :length] = True

        step_losses_per_sample = [[] for _ in range(batch_size)]
        for k_idx in range(self.MAX_FUTURE_STEPS):
            action_batch = torch.zeros(
                batch_size, max_action_len, hidden_states.shape[-1], device=device, dtype=dtype
            )
            action_padding_mask = torch.ones(
                batch_size, max_action_len, device=device, dtype=torch.bool
            )
            for i, action_features in enumerate(per_sample_action_features):
                meta = per_sample_meta[i]
                action_ends = meta["action_ends"]
                if k_idx < len(action_ends):
                    end_token = int(action_ends[k_idx])
                else:
                    end_token = meta["action_len"]
                end_token = max(1, min(end_token, meta["action_len"], max_action_len))
                action_batch[i, :end_token, :] = action_features[:end_token, :]
                action_padding_mask[i, :end_token] = False

            # Fixed eight batched module calls keep ZeRO-3 submodule traces aligned.
            predicted_batch = self._predict_next_image(
                image_batch,
                action_batch,
                action_key_padding_mask=action_padding_mask,
            )

            for i, meta in enumerate(per_sample_meta):
                num_imgs = meta["img_end_idx"] - meta["img_start_idx"]
                if (
                    not meta["has_valid_tokens"]
                    or k_idx >= num_imgs
                    or k_idx >= len(meta["action_ends"])
                ):
                    continue

                img_idx = meta["img_start_idx"] + k_idx
                if img_idx + 1 >= len(next_image_offsets):
                    continue
                t_start = int(next_image_offsets[img_idx])
                t_end = int(next_image_offsets[img_idx + 1])
                target_features = next_image_embeds[t_start:t_end, :]
                image_len = meta["image_len"]

                if target_features.shape[0] != image_len:
                    # Resolution / patch count differs from cur_view; skip this step.
                    continue

                predicted = predicted_batch[i, :image_len, :]
                p = F.normalize(predicted.float(), dim=-1)
                t = F.normalize(target_features.float(), dim=-1)
                step_losses_per_sample[i].append((1.0 - (p * t).sum(dim=-1)).mean())

        sample_losses = []
        for step_losses in step_losses_per_sample:
            if step_losses:
                sample_losses.append(sum(step_losses) / len(step_losses))

        if sample_losses:
            return sum(sample_losses) / len(sample_losses)
        return None



class ModelForConditionalGeneration(nn.Module):
    """
    Qwen2.5-VL backbone + progress-aware world model.

    - backbone: Qwen2.5-VL, handles visual encoding + LLM.
    - world_model: optional, future-view latent (WM) loss + task-progress head.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        pretrained_path = getattr(config, "_name_or_path", None) or getattr(
            config, "name_or_path", None
        )
        # Optional attention implementation (e.g. "flash_attention_2"). During
        # batched inference the vision tower with sdpa/eager builds a dense
        # attention mask and multi-image concatenation easily OOMs; flash uses
        # variable-length attention to avoid this.
        attn_impl = getattr(config, "attn_implementation", None) or getattr(
            config, "_attn_implementation", None
        )
        if isinstance(pretrained_path, str) and pretrained_path.strip():
            from_pretrained_kwargs = dict(
                torch_dtype="auto",
                trust_remote_code=True,
            )
            if attn_impl:
                from_pretrained_kwargs["attn_implementation"] = attn_impl
            self.backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                pretrained_path,
                **from_pretrained_kwargs,
            )
        else:
            print(f"Error: pretrained_path is not a string: {pretrained_path}")
            self.backbone = Qwen2_5_VLForConditionalGeneration(config)

        # World-model head (WM loss)
        self.hidden_size = self.config.hidden_size
        self.world_model = None
        if getattr(config, "world_model_enable", False):
            self.world_model = WorldModel(config, hidden_size=self.hidden_size)

    def can_generate(self) -> bool:
        # This class only subclasses nn.Module and has no HF GenerationMixin;
        # generation is actually provided by the backbone. verl's checkpoint
        # manager calls this to decide whether to save generation_config.
        backbone = getattr(self, "backbone", None)
        if backbone is not None and hasattr(backbone, "can_generate"):
            return backbone.can_generate()
        return False

    def _run_backbone(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        use_cache=None,
        output_hidden_states=True,
    ):
        """Run only the backbone and return logits and hidden_states."""
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        # Drop None values to avoid backbone errors.
        kwargs = {k: v for k, v in kwargs.items() if v is not None or k in ("input_ids", "inputs_embeds", "attention_mask")}
        if "pixel_values" in kwargs and kwargs["pixel_values"] is None:
            kwargs.pop("pixel_values", None)
            kwargs.pop("image_grid_thw", None)
        out = self.backbone(**kwargs)
        return out

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        target_images: Optional[torch.FloatTensor] = None,
        boi_ids: Optional[List[List[Optional[int]]]] = None,
        eoi_ids: Optional[List[List[Optional[int]]]] = None,
        return_dict: Optional[bool] = True,
        token_positions=None,
        next_pixel_values=None,
        next_image_grid_thw=None,
        next_view_step_starts: Optional[List[List[int]]] = None,
        action_token_ends_per_sample: Optional[List[List[int]]] = None,
        progress_targets: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, NavCausalLMOutputWithPast]:
        """
        Forward: backbone + optional WM loss. target_images / boi_ids / eoi_ids are used for the WM loss.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        need_hidden = self.world_model is not None

        # ---------- 1. Run backbone ----------
        backbone_out = self._run_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=use_cache,
            output_hidden_states=need_hidden,
        )

        hidden_states = backbone_out.hidden_states[-1] if backbone_out.hidden_states else None
        logits = backbone_out.logits

        # ---------- LM loss ----------
        loss = None
        lm_loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().view(-1, self.config.vocab_size)
            shift_labels = labels[..., 1:].contiguous().view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            lm_loss = nn.functional.cross_entropy(
                shift_logits, shift_labels, ignore_index=-100
            )
            loss = lm_loss

        # ---------- WM loss (future-view latent) ----------
        wm_loss = None
        if (
            self.world_model is not None
            and next_pixel_values is not None
            and next_image_grid_thw is not None
        ):
            next_pixel_values = next_pixel_values.type(self.backbone.visual.dtype)
            next_image_embeds = self.backbone.visual(
                next_pixel_values, grid_thw=next_image_grid_thw
            )
            spatial_merge_size = getattr(
                self.config.vision_config, "spatial_merge_size", 1
            )
            next_image_token_lens = (
                next_image_grid_thw[:, 0]
                * next_image_grid_thw[:, 1]
                * next_image_grid_thw[:, 2]
            ) // (spatial_merge_size ** 2)
            next_image_offsets = [0]
            for token_len in next_image_token_lens.tolist():
                next_image_offsets.append(next_image_offsets[-1] + int(token_len))

            wm_loss = self.world_model.compute_wm_loss(
                next_image_embeds,
                hidden_states,
                token_positions,
                next_image_offsets,
                next_view_step_starts=next_view_step_starts,
                action_token_ends_per_sample=action_token_ends_per_sample,
            )
            if wm_loss is not None:
                loss = wm_loss if loss is None else loss + wm_loss

        # ---------- Progress loss (task progress prediction) ----------
        progress_loss = None
        progress_pred = None
        if (
            self.world_model is not None
            and hidden_states is not None
            and progress_targets is not None
        ):
            progress_loss, progress_pred = self.world_model.compute_progress_loss(
                hidden_states,
                token_positions,
                progress_targets,
            )
            if progress_loss is not None:
                loss = progress_loss if loss is None else loss + progress_loss

        if not return_dict:
            out = (loss,) + (logits,) + backbone_out[1:]
            return out

        return NavCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=backbone_out.past_key_values,
            hidden_states=backbone_out.hidden_states,
            attentions=backbone_out.attentions,
            lm_loss=lm_loss,
            wm_loss=wm_loss,
            progress_loss=progress_loss,
            progress_pred=progress_pred,
        )
        
    # Delegate generate to the backbone so this can be used like an LLM.
    def generate(self, *args, **kwargs):
        return self.backbone.generate(*args, **kwargs)

    @torch.no_grad()
    def predict_progress(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_positions: Dict[str, List[Optional[int]]] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ) -> Optional[torch.Tensor]:
        """
        Inference: given a prompt + candidate action sequence, return the predicted
        task progress in [0, 1] ([B] tensor) after executing that action sequence
        for each sample. token_positions must contain image_starts/image_ends and
        label_starts/label_nums (the label span points to the candidate action tokens).

        If ``inputs_embeds`` is provided (with precomputed image embeddings already
        filled into the image token positions), the vision tower is skipped and only
        input_ids + image_grid_thw are used to compute the mrope positions, avoiding
        re-encoding the same images (reusing image embeddings across scoring).
        """
        if self.world_model is None:
            return None
        if inputs_embeds is not None:
            out = self.backbone(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                image_grid_thw=image_grid_thw,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        else:
            out = self._run_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                use_cache=False,
                output_hidden_states=True,
            )
        hidden_states = out.hidden_states[-1]
        _, progress_pred = self.world_model.compute_progress_loss(
            hidden_states, token_positions, None, state_attention_mask=attention_mask
        )
        return progress_pred

    # Let HF Trainer's --gradient_checkpointing apply to the backbone.
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            return self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
            )
        return None

    def gradient_checkpointing_disable(self):
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            return self.backbone.gradient_checkpointing_disable()
        return None

