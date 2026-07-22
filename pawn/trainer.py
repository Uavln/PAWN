import os
import shutil
from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Sampler
from transformers import Trainer
from transformers.trainer import (
    ALL_LAYERNORM_LAYERS,
    get_parameter_names,
    has_length,
    is_sagemaker_mp_enabled,
    logger,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR


def maybe_zero_3(param, ignore_status: bool = False, name: Optional[str] = None):
    """Gather deepspeed ZeRO-3 sharded params to CPU tensor for safe save."""
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE and not ignore_status:
            logger.warning("%s is NOT_AVAILABLE under ZeRO-3", name)
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {
        k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)
    }
    to_return = {
        k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()
    }
    return to_return


def get_peft_state_maybe_zero_3(named_params, bias: str = "none"):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias.items():
            if k in lora_bias_names:
                to_return[k] = t
    else:
        raise NotImplementedError(f"Unsupported lora_bias mode: {bias}")

    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_dist else 0
    final_dict = {}
    for k in sorted(to_return.keys()):
        gathered_tensor = maybe_zero_3(to_return[k], ignore_status=True, name=k)
        if rank == 0:
            final_dict[k] = gathered_tensor.detach().cpu()
    return final_dict


def split_to_even_chunks(indices, lengths, num_chunks):
    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks
    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]

    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [
        indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)
    ]
    megabatches = [sorted(mb, key=lambda i: lengths[i], reverse=True) for mb in megabatches]
    megabatches = [split_to_even_chunks(mb, lengths, world_size) for mb in megabatches]
    return [i for megabatch in megabatches for batch in megabatch for i in batch]


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    assert all(l != 0 for l in lengths), "Should not have zero length."
    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)

    mm_indices, mm_lengths = zip(*[(i, l) for i, l in enumerate(lengths) if l > 0])
    lang_indices, lang_lengths = zip(*[(i, -l) for i, l in enumerate(lengths) if l < 0])

    mm_shuffle = [
        mm_indices[i]
        for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator=None)
    ]
    lang_shuffle = [
        lang_indices[i]
        for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator=None)
    ]

    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [
        lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)
    ]

    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]


class LengthGroupedSampler(Sampler):
    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")
        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.generator = generator
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(
                self.lengths, self.batch_size, self.world_size, generator=self.generator
            )
        else:
            indices = get_length_grouped_indices(
                self.lengths, self.batch_size, self.world_size, generator=self.generator
            )
        return iter(indices)


class PawnTrainer(Trainer):
    """
    Trainer for PAWN training.
    - Optional modality-length grouped sampler.
    - Per-module LR groups (backbone / world_model).
    - LoRA adapter + world_model checkpoint export for inference.
    """

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        use_group = getattr(self.args, "group_by_modality_length", False)
        has_modality_lengths = hasattr(self.train_dataset, "modality_lengths")
        if use_group and has_modality_lengths:
            return LengthGroupedSampler(
                self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=self.train_dataset.modality_lengths,
                group_by_modality=True,
            )
        return super()._get_train_sampler()

    def create_optimizer(self):
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        if self.optimizer is not None:
            return self.optimizer

        opt_model = self.model
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [n for n in decay_parameters if "bias" not in n]

        lr_mapper = {}
        if getattr(self.args, "backbone_lr", None) is not None:
            lr_mapper["backbone"] = self.args.backbone_lr
        if getattr(self.args, "mm_inv_projector_lr", None) is not None:
            lr_mapper["mm_inv_projector"] = self.args.mm_inv_projector_lr
        if getattr(self.args, "world_model_lr", None) is not None:
            lr_mapper["world_model"] = self.args.world_model_lr

        named_params = list(opt_model.named_parameters())
        if lr_mapper:
            special_lr_parameters = [
                n for n, _ in named_params if any(key in n for key in lr_mapper.keys())
            ]
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in named_params
                        if (n in decay_parameters and n not in special_lr_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                    "lr": self.args.learning_rate,
                    "initial_lr": self.args.learning_rate,
                },
                {
                    "params": [
                        p
                        for n, p in named_params
                        if (n not in decay_parameters and n not in special_lr_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                    "lr": self.args.learning_rate,
                    "initial_lr": self.args.learning_rate,
                },
            ]
            for module_keyword, lr in lr_mapper.items():
                module_parameters = [n for n, _ in named_params if module_keyword in n]
                optimizer_grouped_parameters.extend(
                    [
                        {
                            "params": [
                                p
                                for n, p in named_params
                                if (n in decay_parameters and n in module_parameters and p.requires_grad)
                            ],
                            "weight_decay": self.args.weight_decay,
                            "lr": lr,
                            "initial_lr": lr,
                        },
                        {
                            "params": [
                                p
                                for n, p in named_params
                                if (n not in decay_parameters and n in module_parameters and p.requires_grad)
                            ],
                            "weight_decay": 0.0,
                            "lr": lr,
                            "initial_lr": lr,
                        },
                    ]
                )
        else:
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in named_params if (n in decay_parameters and p.requires_grad)],
                    "weight_decay": self.args.weight_decay,
                    "initial_lr": self.args.learning_rate,
                },
                {
                    "params": [p for n, p in named_params if (n not in decay_parameters and p.requires_grad)],
                    "weight_decay": 0.0,
                    "initial_lr": self.args.learning_rate,
                },
            ]

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        # for g in self.optimizer.param_groups:
        #     if "lr" in g:
        #         g["initial_lr"] = g["lr"]

        #测试参数是否命中
        # print("backbone_ids:", len(self._backbone_param_ids))
        # print("mm_inv_ids:", len(self._mm_inv_param_ids))

        # hit_backbone = 0
        # for n, p in named_params:
        #     if id(p) in self._backbone_param_ids:
        #         hit_backbone += 1

        # print("matched backbone params:", hit_backbone)


        if optimizer_cls.__name__ == "Adam8bit":
            import bitsandbytes

            manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
            skipped = 0
            for module in opt_model.modules():
                if isinstance(module, nn.Embedding):
                    skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                    logger.info("skipped %s: %sM params", module, skipped / 2**20)
                    manager.register_module_override(module, "weight", {"optim_bits": 32})
                    logger.debug("bitsandbytes: will optimize %s in fp32", module)
            logger.info("skipped: %sM params", skipped / 2**20)

        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        # Keep HF/DeepSpeed native checkpoint flow for resumable training
        # (optimizer/scheduler/rng states, etc.).
        try:
            super()._save_checkpoint(model, trial)
        except TypeError:
            super()._save_checkpoint(model, trial, metrics)

        if getattr(self.args, "lora_enable", False):
            # Extra lightweight LoRA export for merge/inference.
            self._save_lora_adapter_checkpoint(output_dir)
            return

        # Extra HF export after native checkpoint has finished.
        # self._save_hf_model_checkpoint(output_dir)

    def _save_lora_adapter_checkpoint(self, output_dir: str):
        try:
            hf_model_dir = os.path.join(output_dir, "hf_model")
            os.makedirs(hf_model_dir, exist_ok=True)
            model_obj = self.model.module if hasattr(self.model, "module") else self.model

            if not hasattr(model_obj, "backbone"):
                logger.warning("Model has no backbone, skip LoRA adapter export.")
                return

            # All ranks participate in ZeRO-3 gather; only writer rank dumps to disk.
            lora_state_dict = get_peft_state_maybe_zero_3(
                model_obj.backbone.named_parameters(),
                getattr(self.args, "lora_bias", "none"),
            )
            if self.args.should_save and hasattr(model_obj.backbone, "save_pretrained"):
                if not lora_state_dict:
                    logger.warning("No LoRA parameters found when saving adapter to %s", hf_model_dir)
                model_obj.backbone.save_pretrained(
                    hf_model_dir,
                    state_dict=lora_state_dict,
                    safe_serialization=True,
                )
                logger.info("Saved LoRA adapter to %s", hf_model_dir)
                self._populate_hf_aux_files(model_obj, hf_model_dir)

            # 额外导出 world_model（含 progress head/cross-attention）的可训练权重，
            # 供本地推理时加载（LoRA 导出只含 lora_* 参数，不含这些模块）。
            self._save_world_model_state(model_obj, hf_model_dir)
        except Exception as e:
            logger.warning("Failed to save LoRA adapter checkpoint at %s: %s", output_dir, e)

    def _save_world_model_state(self, model_obj, hf_model_dir: str):
        """Gather and dump world_model (LayerNorm/cross-attn/progress head) weights."""
        world_model = getattr(model_obj, "world_model", None)
        if world_model is None:
            return
        # All ranks participate in the ZeRO-3 gather; only the writer rank dumps.
        world_state = {
            k: maybe_zero_3(v, ignore_status=True, name=k).cpu()
            for k, v in world_model.named_parameters()
        }
        if self.args.should_save:
            save_path = os.path.join(hf_model_dir, "world_model.bin")
            torch.save(world_state, save_path)
            logger.info("Saved world_model weights to %s (%d tensors).", save_path, len(world_state))

    def _save_hf_model_checkpoint(self, output_dir: str):
        if getattr(self.args, "lora_enable", False):
            self._save_lora_adapter_checkpoint(output_dir)
            return
        try:
            hf_model_dir = os.path.join(output_dir, "hf_model")
            os.makedirs(hf_model_dir, exist_ok=True)
            model_obj = self.model.module if hasattr(self.model, "module") else self.model

            # In ZeRO-3/DDP, use distributed-safe export API.
            engine = None
            if getattr(self, "deepspeed", None) is not None and hasattr(
                self.deepspeed, "save_16bit_model"
            ):
                engine = self.deepspeed
            elif hasattr(self, "model_wrapped") and hasattr(
                self.model_wrapped, "save_16bit_model"
            ):
                engine = self.model_wrapped

            if engine is not None:
                saved = engine.save_16bit_model(hf_model_dir, "pytorch_model.bin")
                if self.args.local_rank in (0, -1):
                    if saved:
                        logger.info("Saved HF 16-bit model to %s", hf_model_dir)
                        self._rewrite_to_backbone_checkpoint(hf_model_dir)
                    else:
                        logger.warning(
                            "DeepSpeed did not save 16-bit model at %s. "
                            "Check stage3_gather_16bit_weights_on_model_save.",
                            hf_model_dir,
                        )
            else:
                # Non-DeepSpeed fallback: save backbone in HF format.
                if self.args.local_rank in (0, -1):
                    if hasattr(model_obj, "backbone"):
                        model_obj.backbone.save_pretrained(hf_model_dir)
                        logger.info("Saved backbone HF model to %s", hf_model_dir)

            # Populate HF aux files on rank0 to mimic base model directory.
            if self.args.local_rank in (0, -1):
                self._populate_hf_aux_files(model_obj, hf_model_dir)
        except Exception as e:
            logger.warning("Failed to export HF checkpoint at %s: %s", output_dir, e)

    def _rewrite_to_backbone_checkpoint(self, hf_model_dir: str):
        """
        Convert DeepSpeed-exported combined checkpoint keys (e.g. model.backbone.*)
        to plain Qwen backbone keys so Qwen2_5_VLForConditionalGeneration can load directly.
        """
        model_bin = os.path.join(hf_model_dir, "pytorch_model.bin")
        if not os.path.isfile(model_bin):
            return

        try:
            state_dict = torch.load(model_bin, map_location="cpu")
            if not isinstance(state_dict, dict):
                logger.warning("Unexpected checkpoint format at %s, skip rewrite.", model_bin)
                return

            prefixes = (
                "model.backbone.",
                "module.model.backbone.",
                "backbone.",
                "module.backbone.",
            )
            backbone_state = {}
            for k, v in state_dict.items():
                for prefix in prefixes:
                    if k.startswith(prefix):
                        backbone_state[k[len(prefix) :]] = v
                        break

            if not backbone_state:
                logger.warning(
                    "No backbone-prefixed keys found in %s, keep original checkpoint.",
                    model_bin,
                )
                return

            torch.save(backbone_state, model_bin)
            logger.info(
                "Rewrote %s to backbone-only checkpoint (%d params).",
                model_bin,
                len(backbone_state),
            )
        except Exception as e:
            logger.warning("Failed rewriting %s to backbone-only keys: %s", model_bin, e)

    def _populate_hf_aux_files(self, model_obj, hf_model_dir: str):
        """Save/copy tokenizer/processor/config companion files for HF-style layout."""
        try:
            if hasattr(model_obj, "backbone") and hasattr(model_obj.backbone, "config"):
                model_obj.backbone.config.save_pretrained(hf_model_dir)
            if hasattr(model_obj, "backbone") and hasattr(model_obj.backbone, "generation_config"):
                model_obj.backbone.generation_config.save_pretrained(hf_model_dir)
        except Exception as e:
            logger.warning("Failed to save config/generation_config to %s: %s", hf_model_dir, e)

        # Prefer processor/tokenizer objects attached to trainer.
        processing = getattr(self, "processing_class", None)
        tokenizer = getattr(self, "tokenizer", None)
        try:
            if processing is not None and hasattr(processing, "save_pretrained"):
                processing.save_pretrained(hf_model_dir)
            elif tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                tokenizer.save_pretrained(hf_model_dir)
        except Exception as e:
            logger.warning("Failed to save tokenizer/processor to %s: %s", hf_model_dir, e)

        # Best-effort copy of extra HF files from source model directory.
        source_dir = None
        if hasattr(model_obj, "backbone") and hasattr(model_obj.backbone, "config"):
            source_dir = getattr(model_obj.backbone.config, "_name_or_path", None) or getattr(
                model_obj.backbone.config, "name_or_path", None
            )
        if not (isinstance(source_dir, str) and os.path.isdir(source_dir)):
            return

        extra_files = [
            "chat_template.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "generation_config.json",
        ]
        for fn in extra_files:
            src = os.path.join(source_dir, fn)
            dst = os.path.join(hf_model_dir, fn)
            if os.path.isfile(src) and not os.path.exists(dst):
                try:
                    shutil.copy2(src, dst)
                except Exception as e:
                    logger.warning("Failed to copy %s -> %s: %s", src, dst, e)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if getattr(self.args, "tune_mm_mlp_adapter", False):
            return
        if getattr(self.args, "lora_enable", False):
            # _save may be called main-process only in some flows; avoid ZeRO-3 all-rank gather deadlock.
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                if self.args.should_save:
                    logger.info("Skip LoRA export in _save under distributed mode; use checkpoint/hf_model adapter.")
                return
            target_dir = output_dir or self.args.output_dir
            self._save_lora_adapter_checkpoint(target_dir)
            return
        super()._save(output_dir, state_dict)

    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)

        def _pick(name: str):
            if hasattr(outputs, "get"):
                val = outputs.get(name, None)
                if val is not None:
                    return val
            return getattr(outputs, name, None)

        wm_loss = _pick("wm_loss")
        lm_loss = _pick("lm_loss")
        progress_loss = _pick("progress_loss")

        # Apply loss weights in Trainer (not in model forward).
        lm_w = float(getattr(self.args, "lm_loss_weight", 1.0))
        wm_w = float(getattr(self.args, "wm_loss_weight", 1.0))
        progress_w = float(getattr(self.args, "progress_loss_weight", 1.0))
        weighted_loss = None
        if lm_loss is not None:
            weighted_loss = lm_w * lm_loss
        if wm_loss is not None:
            weighted_wm_loss = wm_w * wm_loss
            weighted_loss = weighted_wm_loss if weighted_loss is None else (weighted_loss + weighted_wm_loss)
        if progress_loss is not None:
            weighted_progress_loss = progress_w * progress_loss
            weighted_loss = (
                weighted_progress_loss
                if weighted_loss is None
                else (weighted_loss + weighted_progress_loss)
            )
        if weighted_loss is not None:
            loss = weighted_loss

        log_every = max(1, self.args.logging_steps)
        if self.state.global_step % log_every == 0:
            log_dict = {}
            if lm_loss is not None:
                log_dict["lm_loss"] = round(lm_loss.item(), 4)
                log_dict["lm_loss_weight"] = lm_w
            if wm_loss is not None:
                log_dict["wm_loss"] = round(wm_loss.item(), 4)
                log_dict["wm_loss_weight"] = wm_w
            if progress_loss is not None:
                log_dict["progress_loss"] = round(progress_loss.item(), 4)
                log_dict["progress_loss_weight"] = progress_w
            if log_dict:
                log_dict["weighted_loss"] = round(loss.item(), 4)
                self.log(log_dict)

        return (loss, outputs) if return_outputs else loss
