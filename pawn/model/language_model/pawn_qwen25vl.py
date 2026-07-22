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
class PawnCausalLMOutputWithPast(CausalLMOutputWithPast):
    lm_loss: Optional[torch.FloatTensor] = None
    wm_loss: Optional[torch.FloatTensor] = None
    progress_loss: Optional[torch.FloatTensor] = None
    progress_pred: Optional[torch.FloatTensor] = None


class PawnConfig(Qwen2_5_VLConfig):
    """PAWN config: adds a switch to enable the world-model head."""
    model_type = "pawn"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class WorldModel(nn.Module):
    """Progress-aware world model: future-view latent prediction + progress head."""

    MAX_FUTURE_STEPS = 8

    def __init__(self, config: PawnConfig, hidden_size: int):
        super().__init__()
        self.config = config
        # self.pixel_decoder = FluxDecoder(config)
        # ## target当中的第二维维度, target 的形状 [B, x_channel, H/16, W/16] 来自mm_pixel_decoder
        # # self.config.mm_inv_hidden_size = getattr(
        # #     config, "mm_inv_hidden_size", self.pixel_decoder.latent_dim
        # # )
        # self.mm_inv_projector = build_inv_projector(config)
        # self.image_embed_len = getattr(config, "image_embed_len", 256)

        hidden_size = hidden_size
        self.image_ln_1 = nn.LayerNorm(hidden_size)
        self.image_ln_2 = nn.LayerNorm(hidden_size)
        self.cross_attention = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
        self.image_residual_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

        # 任务进度预测头。
        # 思路：用当前样本的全部输入 token 作 query，对 assistant 生成的 action token
        # 做 cross-attention，得到“执行完该动作序列后的预测状态”表征，再池化映射成
        # 一个标量 logit，sigmoid 后即该 step 执行完后能达到的任务进度 ∈ [0, 1]。
        # 这样推理时可对多个 rollout 的不同动作序列分别打分，选进度最高者。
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
        任务进度回归 loss（依赖动作序列）。

        - 每个样本以全部输入 token 作 query，对 assistant 的 action token
          （label 区间）做 cross-attention，得到执行完该动作序列后的状态表征，
          对 query 位置做掩码平均池化后过 MLP 得到进度 logit。
        - 进度由 action token 决定，因此推理时不同 rollout 的动作序列会得到不同进度，
          可用于挑选进度最高的序列。
        - cross_attention / progress_head 固定对整个 batch 各调用一次，ZeRO-3 下
          各 rank 子模块调用次数一致；无效样本经 valid_mask 屏蔽 loss。

        Args:
            hidden_states: [B, seq_len, H] backbone 最后一层 hidden。
            token_positions: 含 label_starts / label_nums（其余字段可忽略）。
            progress_targets: [B] 取值 ∈ [0, 1]；<0 表示该样本无标签。
        Returns:
            (progress_loss 或 None, progress_pred[B] detached sigmoid)。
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
        # True 表示该位置是 padding（cross-attention 中被忽略）。
        action_padding = torch.ones(batch_size, max_action_len, device=device, dtype=torch.bool)
        for i in range(batch_size):
            sl = per_sample_state[i].shape[0]
            al = per_sample_action[i].shape[0]
            state_batch[i, :sl, :] = per_sample_state[i]
            action_batch[i, :al, :] = per_sample_action[i]
            state_valid[i, :sl] = True
            # 每行至少保留 1 个非 padding 的 key，避免全掩码导致 NaN。
            action_padding[i, :al] = False

        # 批量打分(右 padding)时，需把 padding 的 query 位置从池化里剔除，
        # 否则池化均值会被 padding 的 hidden 污染，导致与单样本结果不一致。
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
        """以 cur_view tokens 作 query，对 action tokens 做 cross-attention，预测 next_view embedding。"""
        attended, _ = self.cross_attention(
            image_features,
            action_features,
            action_features,
            key_padding_mask=action_key_padding_mask,
        )
        h = self.image_ln_1(attended + image_features)
        h = self.image_residual_mlp(h)
        # h = self.image_residual_mlp(image_features)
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
        every-step 细粒度 VM loss：
        - 每个样本固定走 MAX_FUTURE_STEPS 次预测，避免 ZeRO-3 下不同 rank 的参数
          all-gather 顺序不一致。
        - 对每个 k=1..K，用前 k 个 action 对应的 token 与 cur_view tokens 做 cross-attention，
          预测的特征与第 k 张 next_view 的 visual embedding 做 cosine 距离损失。
        - 单个样本内 K 个 step 的 loss 求平均，再在 batch 维度上求平均。

        Args:
            next_image_embeds: [N_total_img_tokens, H] 来自 backbone.visual 的展平 embedding。
            hidden_states:     [B, seq_len, H] backbone 最后一层 hidden。
            token_positions:   含 image_starts / image_ends / label_starts / label_nums。
            next_image_offsets: 长度 = (B 内 next_view 总图片数 + 1) 的累计 offset，
                               第 j 张图占 next_image_embeds[offsets[j]:offsets[j+1]]。
            next_view_step_starts: 每个样本的 (start_image_idx, end_image_idx_exclusive)。
            action_token_ends_per_sample: 每个样本前 k 个 action 累计 token 数（k=1..K）。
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

            # 取该样本对应的 step 区间和动作边界
            if next_view_step_starts is None or action_token_ends_per_sample is None:
                # 兼容旧路径：把整段 action 当成单一 step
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
                    # 分辨率/patch 数与 cur_view 不一致，跳过该 step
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



class PawnForConditionalGeneration(nn.Module):
    """
    Qwen2.5-VL backbone + progress-aware world model.

    - backbone: Qwen2.5-VL, handles visual encoding + LLM.
    - world_model: optional, future-view latent (WM) loss + task-progress head.
    """

    def __init__(self, config: PawnConfig):
        super().__init__()
        self.config = config

        pretrained_path = getattr(config, "_name_or_path", None) or getattr(
            config, "name_or_path", None
        )
        # 可选指定 attention 实现（如 "flash_attention_2"）。批量推理时 vision tower
        # 若用 sdpa/eager 会构造稠密 attention mask，多图拼接易 OOM；flash 用变长注意力规避。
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

        # 图像重建模块（VM loss）
        self.hidden_size = self.config.hidden_size
        self.world_model = None
        if getattr(config, "world_model_enable", False):
            self.world_model = WorldModel(config, hidden_size=self.hidden_size)

    def can_generate(self) -> bool:
        # 本类只继承 nn.Module，没有 HF 的 GenerationMixin；生成能力实际由 backbone 提供。
        # verl 的 checkpoint manager 会调用该方法判断是否保存 generation_config。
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
        """只跑 backbone，拿到 logits 和 hidden_states。"""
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
        # 去掉 None，避免 backbone 报错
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
    ) -> Union[Tuple, PawnCausalLMOutputWithPast]:
        """
        前向：backbone + 可选 VM loss。target_images / boi_ids / eoi_ids 用于图像重建 loss。
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        need_hidden = self.world_model is not None

        # ---------- 1. 跑 backbone ----------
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

        # ---------- VM loss（图像重建）----------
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

        # ---------- Progress loss（任务进度预测）----------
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

        return PawnCausalLMOutputWithPast(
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
        
    # 方便外部当 “大模型” 用：把 generate 委托给 backbone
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
        推理用：给定 prompt + 候选动作序列，返回每个样本执行完该动作序列后的预测
        任务进度 ∈ [0, 1]（[B] 张量）。token_positions 需含 image_starts/image_ends
        与 label_starts/label_nums（label 区间指向候选动作 token）。

        若传入 ``inputs_embeds``（已把预先算好的图像 embedding 填入图像 token 位置），
        则跳过 vision tower，仅用 input_ids + image_grid_thw 计算 mrope 位置，
        避免对相同图片重复编码（打分复用图像 embedding）。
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

    # 让 HF Trainer 的 --gradient_checkpointing 能作用到 backbone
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

