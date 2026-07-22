import os
import io
import json
import importlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from qwen_vl_utils import process_vision_info
import torch
import transformers
from PIL import Image
from torch.utils.data import Dataset
from transformers import TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from torchvision import transforms

from pawn.model.language_model.pawn_qwen25vl import (
    PawnConfig,
    PawnForConditionalGeneration,
)

# 兼容某些 accelerate/transformers 组合：
# Trainer 会调用 self.optimizer.train()，但 AdamW 没有 train 方法。
try:
    from accelerate.optimizer import AcceleratedOptimizer

    def _safe_opt_train(self):
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            return self.optimizer.train()
        return None

    AcceleratedOptimizer.train = _safe_opt_train
except Exception:
    pass


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        metadata={"help": "Base Qwen2.5-VL checkpoint path or hub id."},
    )
    world_model_enable: bool = field(
        default=True,
        metadata={"help": "Whether to enable world_model (WM loss branch)."},
    )
    progress_enable: bool = field(
        default=True,
        metadata={
            "help": "是否训练任务进度头。False 时：collator 不产出 progress_targets、"
            "模型跳过进度分支前向、进度头参数冻结不进优化器，最省资源。"
        },
    )
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "backbone attention 实现：flash_attention_2 / sdpa / eager。"},
    )


@dataclass
class DataArguments:
    train_data_path: str = field(
        default="",
        metadata={"help": "Path to your train data file (json/jsonl/parquet)."},
    )
    eval_data_path: str = field(
        default="",
        metadata={"help": "Path to your eval data file (optional)."},
    )
    max_length: int = field(
        default=4096,
        metadata={"help": "Max token length for text sequence."},
    )
    image_size: int = field(
        default=448,
        metadata={"help": "Image size expected by processor/model."},
    )


@dataclass
class TrainingArgumentsTest(TrainingArguments):
    # 若设置 backbone_lr，则 backbone 使用该值；否则使用 learning_rate。
    backbone_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Learning rate for backbone parameters."},
    )
    # mm_inv_projector 使用本字段（若为 None 则退回 learning_rate/backbone_lr）
    mm_inv_projector_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Learning rate for mm_inv_projector parameters."},
    )
    world_model_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Learning rate for world_model parameters."},
    )
    lm_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Coefficient for language modeling loss (applied in Trainer)."},
    )
    wm_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Coefficient for world-model (future-view latent) loss (applied in Trainer)."},
    )
    progress_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Coefficient for task progress prediction loss (applied in Trainer)."},
    )
    group_by_modality_length: bool = field(
        default=False,
        metadata={"help": "Use modality length grouped sampler if dataset provides modality_lengths."},
    )
    lora_enable: bool = field(
        default=False,
        metadata={"help": "Enable LoRA on backbone only."},
    )
    lora_r: int = field(
        default=16,
        metadata={"help": "LoRA rank."},
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoRA alpha."},
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout."},
    )
    lora_bias: str = field(
        default="none",
        metadata={"help": "LoRA bias mode: none/all/lora_only."},
    )
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        metadata={"help": "Comma separated target module names."},
    )
    lora_train_mm_inv_projector: bool = field(
        default=False,
        metadata={"help": "When LoRA is enabled, also train world_model.mm_inv_projector."},
    )
    auto_resume: bool = field(
        default=True,
        metadata={"help": "Auto-resume from latest checkpoint in output_dir when resume_from_checkpoint is not set."},
    )


class PawnNavDataset(Dataset):
    """
    训练数据骨架（请按你的真实数据替换）。
    每个样本应最终提供以下字段中的一部分/全部：
      - input_ids: LongTensor [seq]
      - attention_mask: LongTensor [seq]
      - labels: LongTensor [seq]
      - pixel_values: FloatTensor [num_patches, patch_dim] 或模型要求的图像张量
      - image_grid_thw: LongTensor [3]（Qwen2.5-VL 常用）
      - target_images: FloatTensor [3, H, W]（开启 world_model 时可选）
      - boi_ids / eoi_ids: 图像 token 起止位置（list/int）
    """

    # 每个样本最多收集多少未来步用于细粒度监督。
    MAX_FUTURE_STEPS = 8

    def __init__(self, data_path: str, tokenizer: transformers.PreTrainedTokenizer, max_length: int):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.processor = transformers.AutoProcessor.from_pretrained(
            tokenizer.name_or_path,
            trust_remote_code=True,
        )
        self.image_embed_len = 256
        self.image_token_id = self._get_image_token_id()
        self.target_transform = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        self.samples = self._load_samples(data_path)
        # train_next_view8.json 已经在每个 sample 内写好了 future_actions / next_view
        # 窗口，不再按 episode_id_case 跨样本重建或对齐场景。

    def _load_samples(self, data_path: str) -> List[Dict[str, Any]]:
        if not data_path:
            return []
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"train/eval data file not found: {data_path}")

        ext = os.path.splitext(data_path)[1].lower()
        if ext == ".json":
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"Expected top-level list in {data_path}, but got: {type(data)}")
            return data

        if ext == ".jsonl":
            out: List[Dict[str, Any]] = []
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    out.append(json.loads(line))
            return out

        raise ValueError(f"Unsupported data format: {ext}, only .json/.jsonl are supported.")

    def __len__(self) -> int:
        return len(self.samples)

    def _safe_open_rgb(self, image_path: str) -> Image.Image:
        with open(image_path, "rb") as f:
            return Image.open(io.BytesIO(f.read())).convert("RGB")

    def _get_image_token_id(self) -> int:
        # Qwen2.5-VL commonly uses 151655 as image token id.
        for tk in ("<|image_pad|>", "<image>", "<|vision_pad|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tk)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                return tid
        return 151655

    def _build_user_prompt(self, sample: Dict[str, Any]) -> str:
        cur_pose = str(sample.get("cur_position", []))
        instruction = sample.get("instruction", "")
        history_actions = sample.get("history_actions", [])
        return f"""
## Text Input
- **Navigation instruction**: {instruction}  
- **Current state of the UAV**: {cur_pose} (x, y, z in meters; heading in degrees)
- **Previously executed actions**: {history_actions if history_actions else "None"}  
  (A list of past actions the UAV has taken, in chronological order.)

## Image Input
**UAV (Unmanned Aerial Vehicle) Top-Down View Sequence**  
- Historical top-down views (from oldest to newest) show the UAV’s past observations. 
- The last image is the current top-down view of the UAV.  
- In all images, the **top of the image corresponds to the UAV’s forward direction** (its heading).

Based on the navigation instruction, the UAV’s current state, the previously executed actions (which can help infer the UAV’s current orientation and progress), and the provided images, predict how the UAV should move **step by step** to follow the instruction accurately.

## Prediction Rules
1. Predict no more than **8 future actions** for the UAV to execute.
2. If the target location is reachable in fewer than 8 actions, output less than 8 actions sequence and end with **"STOP"**. Otherwise, it clearly requires more than 8 actions to approach the target, output exactly 8 future actions.
3. You **must** output **"STOP"** if the UAV has already reached the described target.
4. Output a **JSON list** of actions, in the **exact order** they should be executed.
5. Do **not** include any explanations, reasoning, or additional text — only output the JSON list.

## Discrete Action Space
- `MOVE_FORWARD`: move straight 5 meters in the current heading
- `TURN_LEFT`: rotate left 30°
- `TURN_RIGHT`: rotate right 30°
- `STOP`: stop the flight

## Output Format Examples
["TURN_RIGHT", "TURN_RIGHT", "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD", "MOVE_FORWARD"]  
or  
["MOVE_FORWARD", "MOVE_FORWARD", "STOP"]  
or  
["STOP"]
"""

    def _compute_progress(
        self, sample: Dict[str, Any], future_actions_window: List[str]
    ) -> float:
        """
        任务进度标签 ∈ [0, 1]：执行完“本 step 预测的动作序列”后所能达到的进度。

        progress = min(1, (len(history) + len(future_window)) / len(total))。
        - future_window 以 STOP 结尾（即整段剩余计划）时 history+future==total → 1.0（到达）。
        - future_window 被截断到 8 步（未含 STOP）时 < 1.0。
        这与进度头“对生成的动作序列打分”的语义一致，便于推理时挑进度最高的 rollout。
        缺少 total_actions 时返回 -1（model 端忽略该样本）。
        """
        total = sample.get("total_actions") or []
        history = sample.get("history_actions") or []
        if len(total) <= 0:
            return -1.0
        reached = len(history) + len(future_actions_window)
        return min(1.0, float(reached) / float(len(total)))

    def _as_string_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [v for v in value if isinstance(v, str) and v]
        if isinstance(value, str) and value:
            return [value]
        return []

    def _collect_future_window(
        self, sample: Dict[str, Any]
    ) -> Tuple[List[str], List[str]]:
        """
        构造 (future_actions[≤8], next_view_paths[≤8]) 窗口。

        新数据 train_next_view8.json 的每个 step 已经自带未来动作和对应图片，
        因此这里只使用 sample 自身字段，不再按 episode_id_case 做跨样本对齐。
        """
        actions = self._as_string_list(sample.get("future_actions"))
        next_views = self._as_string_list(sample.get("next_view"))
        k = min(len(actions), len(next_views), self.MAX_FUTURE_STEPS)
        return actions[:k], next_views[:k]

    def _compute_action_token_ends(self, future_actions: List[str], full_token_len: int) -> List[int]:
        """
        计算 assistant_text 中前 k 个 action 对应的累计 token 数（k=1..N）。
        通过逐步 tokenize JSON 前缀近似得到边界，最后一个一定等于完整 token 长度。
        """
        ends: List[int] = []
        n = len(future_actions)
        if n == 0:
            return ends
        for k in range(1, n + 1):
            if k == n:
                ends.append(full_token_len)
            else:
                partial = json.dumps(future_actions[:k], ensure_ascii=False)
                # 去掉末尾 "]"，让边界落在第 k 个 action 的右引号之后
                if partial.endswith("]"):
                    partial = partial[:-1]
                pid = self.tokenizer(partial, add_special_tokens=False).input_ids
                ends.append(min(len(pid), full_token_len))
        # 强制单调不降
        for i in range(1, len(ends)):
            if ends[i] < ends[i - 1]:
                ends[i] = ends[i - 1]
        return ends

    def _build_messages(
        self,
        sample: Dict[str, Any],
        future_actions_window: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        history_views = sample.get("history_views", []) or []
        indices = [-7, -4, -2, -1]
        new_history_views = []
        for index in indices:
            if len(history_views) >= abs(index):  # 确保索引存在，防止越界
                new_history_views.append(history_views[index])
        history_views = new_history_views

        cur_view = sample.get("cur_view")
        #target_image = sample.get("target_image", cur_view)

        # Put target image first so boi/eoi can align with WM target image.
        image_contents: List[Dict[str, Any]] = []
        # if target_image:
        #     image_contents.append({"type": "image", "image": f"file://{os.path.abspath(target_image)}"})
        for i, p in enumerate(history_views, 1):
            image_contents.append({"type": "image", "image": f"file://{os.path.abspath(p)}"})
            image_contents.append({"type": "text", "text": f"(Above is historical view {i})"})
        if cur_view:
            image_contents.append({"type": "image", "image": f"file://{os.path.abspath(cur_view)}"})
            image_contents.append({"type": "text", "text": "(Above is the current view)"})

        image_contents.append({"type": "text", "text": self._build_user_prompt(sample)})

        future_actions = (
            future_actions_window
            if future_actions_window is not None
            else (sample.get("future_actions", []) or [])
        )
        target_text = json.dumps(future_actions, ensure_ascii=False)
        system_prompt = """
## Role
You are an expert navigation assistant for a UAV (Unmanned Aerial Vehicle) flight simulator.

## Task Objective
The UAV operates in a 3D urban environment with visible roads, buildings, and landmarks.
Your task is to predict the next sequence of UAV actions based on:
1. A given natural language navigation instruction,
2. The current state of the UAV, including its position and heading angle,
3. The current top-down UAV view image,
4. Up to four historical top-down view images from previous time steps (if available),
5. The previously executed UAV actions (if available).
"""
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": image_contents},
            {"role": "assistant", "content": target_text},
        ]

    def _build_target_image(self, sample: Dict[str, Any]) -> torch.Tensor:
        target_image_path = sample.get("target_image", sample.get("cur_view"))
        if not target_image_path:
            raise ValueError("sample missing both target_image and cur_view.")
        target_pil = self._safe_open_rgb(target_image_path)
        return self.target_transform(target_pil)

    def _infer_boi_eoi(self, input_ids: torch.Tensor) -> (Optional[int], Optional[int]):
        # input_ids: [seq]
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            return None, None
        boi = int(positions[-1].item())
        eoi = boi + self.image_embed_len - 1
        return boi, eoi

    def _format_for_image(self, image_path: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [{"type": "image", "image": os.path.abspath(image_path)}],
            }
        ]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        future_actions_window, next_view_paths = self._collect_future_window(sample)
        messages = self._build_messages(sample, future_actions_window=future_actions_window)
        user_messages = messages[:-1]
        assistant_text = messages[-1]["content"]

        text = self.processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )
        # Process all user-side images and text
        model_inputs = self.processor(
            text=[text],
            images=[
                self._safe_open_rgb(c["image"].replace("file://", ""))
                for c in user_messages[1]["content"]
                if isinstance(c, dict) and c.get("type") == "image"
            ],
            padding=True,
            return_tensors="pt",
        )

        prompt_input_ids = model_inputs["input_ids"][0]
        prompt_attn_mask = model_inputs["attention_mask"][0]

        reply_ids = self.tokenizer(
            assistant_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids[0]

        # Build LM labels: prompt masked as -100, assistant part supervised.
        # [: self.max_length] 是一个截断操作，将input_ids的长度截断到self.max_length
        input_ids = torch.cat([prompt_input_ids, reply_ids], dim=0)[: self.max_length]
        attention_mask = torch.ones_like(input_ids, dtype=prompt_attn_mask.dtype)
        labels = torch.full_like(input_ids, -100)
        prompt_len = min(prompt_input_ids.numel(), input_ids.numel())
        labels[prompt_len:] = input_ids[prompt_len:].clone()

        boi, eoi = self._infer_boi_eoi(input_ids)

        # 计算 assistant 部分中 “前 k 个 action 累计 token 数”，用于细粒度 cross-attention。
        # 注意要按截断后实际进入 labels 的 reply token 数来限制。
        actual_reply_len = max(0, input_ids.numel() - prompt_len)
        action_token_ends = self._compute_action_token_ends(
            future_actions_window, actual_reply_len
        )
        # 截断/丢弃越界的 step（同时保留对应的 next_view）
        valid_steps = 0
        for end in action_token_ends:
            if end <= 0 or end > actual_reply_len:
                break
            valid_steps += 1
        action_token_ends = action_token_ends[:valid_steps]
        next_view_paths = next_view_paths[:valid_steps] if next_view_paths else []
        if not next_view_paths:
            # 兜底：至少保留 cur_view 当作监督，避免 batch 中出现完全空的样本。
            fallback = sample.get("cur_view")
            next_view_paths = [fallback] if fallback else []
            action_token_ends = (
                [actual_reply_len] if (actual_reply_len > 0 and next_view_paths) else []
            )

        next_views = [self._format_for_image(p) for p in next_view_paths]
        data_dict: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            # "target_image": self._build_target_image(sample),
            "boi_id": boi,
            "eoi_id": eoi,
            # 多张 next_view（每个未来动作执行后的视角图像）
            "next_views": next_views,
            # 与 next_views 对齐：长度为 K 的累计 action token 数
            "action_token_ends": action_token_ends,
            # 任务进度标签（0~1）：执行完本 step 动作窗口后可达到的进度；缺 total 时 -1。
            "progress": self._compute_progress(sample, future_actions_window),
        }

        if "pixel_values" in model_inputs:
            # Keep per-sample tensor; collator will cat along batch dim.
            data_dict["pixel_values"] = model_inputs["pixel_values"]
        if "image_grid_thw" in model_inputs:
            data_dict["image_grid_thw"] = model_inputs["image_grid_thw"]

        return data_dict


class PawnDataCollator:
    """
    简化版 collator 骨架：
    - 负责 padding 文本；
    - 组装多模态字段（pixel_values/image_grid_thw/target_images/boi_ids/eoi_ids）。
    """

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, use_progress: bool = True):
        self.tokenizer = tokenizer
        self.use_progress = use_progress
        self.processor = transformers.AutoProcessor.from_pretrained(
            tokenizer.name_or_path,
            trust_remote_code=True,
        )

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("tokenizer.pad_token_id and tokenizer.eos_token_id are both None.")

        input_ids = torch.nn.utils.rnn.pad_sequence(
            [f["input_ids"] for f in features],
            batch_first=True,
            padding_value=pad_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [f["labels"] for f in features],
            batch_first=True,
            padding_value=-100,
        )
        attention_mask = input_ids.ne(pad_id).long()

        batch: Dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "boi_ids": [f.get("boi_id") for f in features],
            "eoi_ids": [f.get("eoi_id") for f in features],
        }

        # progress_enable=False 时不产出 progress_targets，模型侧会自动跳过进度分支前向。
        if self.use_progress and all("progress" in f for f in features):
            batch["progress_targets"] = torch.tensor(
                [float(f.get("progress", -1.0)) for f in features],
                dtype=torch.float32,
            )

        if all("target_image" in f for f in features):
            target_list = [f["target_image"] for f in features]
            if all(t.shape == target_list[0].shape for t in target_list):
                batch["target_images"] = torch.stack(target_list)
            else:
                batch["target_images"] = target_list

        if all("pixel_values" in f for f in features):
            batch["pixel_values"] = torch.cat([f["pixel_values"] for f in features], dim=0)
        if all("image_grid_thw" in f for f in features):
            batch["image_grid_thw"] = torch.cat([f["image_grid_thw"] for f in features], dim=0)

        if "next_views" in features[0]:
            # 把每个样本的 N 张 next_view 拍平成一个全局 image 列表，
            # 同时记录每个样本在该列表中的起始位置和步数，model 端按 (sample, step) 切片。
            flat_msgs: List[List[Dict[str, Any]]] = []
            next_view_step_starts: List[List[int]] = []
            for f in features:
                start = len(flat_msgs)
                for nv_msg in f["next_views"]:
                    flat_msgs.append(nv_msg)
                # [start, end_exclusive]
                next_view_step_starts.append([start, len(flat_msgs)])

            if flat_msgs:
                flat_texts = [
                    self.processor.apply_chat_template(
                        m, tokenize=False, add_generation_prompt=True
                    )
                    for m in flat_msgs
                ]
                next_image_inputs, _ = process_vision_info(flat_msgs)
                next_inputs = self.processor(
                    text=flat_texts,
                    images=next_image_inputs,
                    return_tensors="pt",
                )
                batch["next_pixel_values"] = next_inputs["pixel_values"]
                batch["next_image_grid_thw"] = next_inputs["image_grid_thw"]

            batch["next_view_step_starts"] = next_view_step_starts
            batch["action_token_ends_per_sample"] = [
                list(f.get("action_token_ends", [])) for f in features
            ]

        token_positions = {
            "image_starts": [b for b in batch["boi_ids"]],
            "image_ends": [
                (e + 1) if e is not None else None for e in batch["eoi_ids"]
            ],
            "label_starts": [],
            "label_nums": [],
        }
        for label_row in labels:
            label_positions = torch.where(label_row != -100)[0]
            if label_positions.numel() == 0:
                token_positions["label_starts"].append(None)
                token_positions["label_nums"].append(0)
            else:
                token_positions["label_starts"].append(label_positions[0].item())
                token_positions["label_nums"].append(label_positions.numel())
        batch["token_positions"] = token_positions
        return batch


def _parse_lora_targets(targets: str) -> List[str]:
    return [t.strip() for t in targets.split(",") if t.strip()]


def build_model(
    model_args: ModelArguments, training_args: TrainingArgumentsTest
) -> PawnForConditionalGeneration:
    # 从基础 Qwen2.5-VL config 派生 PAWN config
    base_config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    cfg_dict = base_config.to_dict()
    cfg_dict["world_model_enable"] = model_args.world_model_enable
    # 让 backbone 走 flash-attention-2（默认 sdpa 更慢、且 vision tower 多图会建稠密 mask）。
    cfg_dict["attn_implementation"] = model_args.attn_implementation
    cfg_dict["_attn_implementation"] = model_args.attn_implementation
    combined_config = PawnConfig(**cfg_dict)

    model = PawnForConditionalGeneration(
        config=combined_config
    )
    # if model.world_model is not None:
    #     # ZeRO-3 leaf avoids tracing dynamic internals of the world-model branch across ranks.
    #     model.world_model._z3_leaf = True

    print("[Init] backbone is initialized inside PawnForConditionalGeneration.")

    # 默认冻结全模型，后续按策略解冻/注入 LoRA。
    for p in model.parameters():
        p.requires_grad = False
    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            target_modules=_parse_lora_targets(training_args.lora_target_modules),
            task_type="CAUSAL_LM",
        )
        model.backbone = get_peft_model(model.backbone, lora_config)
        # LoRA + gradient checkpointing commonly requires input embeddings to require grad.


        if training_args.gradient_checkpointing:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
                print("[Fix] Enabled input require_grads on the outer PAWN model.")
            
            # 2. 如果外层不支持，则强制在内层 backbone (PEFT层) 开启
            elif hasattr(model.backbone, "enable_input_require_grads"):
                model.backbone.enable_input_require_grads()
                print("[Fix] Enabled input require_grads on the backbone (PEFT).")

            # if hasattr(model.backbone, "enable_input_require_grads"):
            #     model.backbone.enable_input_require_grads()
            # elif hasattr(model.backbone, "get_input_embeddings"):
            #     def _make_inputs_require_grad(module, inputs, output):
            #         output.requires_grad_(True)
            #     model.backbone.get_input_embeddings().register_forward_hook(
            #         _make_inputs_require_grad
            #     )
        if hasattr(model.backbone, "print_trainable_parameters"):
            model.backbone.print_trainable_parameters()
        else:
            print("model.backbone does not have print_trainable_parameters method.")

        # Mixed training: LoRA on backbone + full-param mm_inv_projector.
        if model.world_model is not None:
            if hasattr(model.world_model, "image_ln_1") and model.world_model.image_ln_1 is not None:
                for p in model.world_model.image_ln_1.parameters():
                    p.requires_grad = True
            if hasattr(model.world_model, "image_ln_2") and model.world_model.image_ln_2 is not None:
                for p in model.world_model.image_ln_2.parameters():
                    p.requires_grad = True
            if hasattr(model.world_model, "cross_attention") and model.world_model.cross_attention is not None:
                for p in model.world_model.cross_attention.parameters():
                    p.requires_grad = True
            if hasattr(model.world_model, "image_residual_mlp") and model.world_model.image_residual_mlp is not None:
                for p in model.world_model.image_residual_mlp.parameters():
                    p.requires_grad = True
            # 进度头相关模块（progress_cross_attention / progress_ln / progress_head）
            # progress_enable=False 时保持冻结，不进优化器，省显存/优化器状态。
            for n, p in model.world_model.named_parameters():
                if "progress" in n:
                    p.requires_grad = bool(model_args.progress_enable)
            # if hasattr(model.world_model, "pixel_decoder") and model.world_model.pixel_decoder is not None:
            #     for p in model.world_model.pixel_decoder.parameters():
            #         p.requires_grad = False
            #     model.world_model.pixel_decoder.eval()
            # if (
            #     training_args.lora_train_mm_inv_projector
            #     and hasattr(model.world_model, "mm_inv_projector")
            #     and model.world_model.mm_inv_projector is not None
            # ):
            #     for p in model.world_model.mm_inv_projector.parameters():
            #         p.requires_grad = True
    else:
        for p in model.backbone.parameters():
            p.requires_grad = True

        if model.world_model is not None:
            if hasattr(model.world_model, "mm_inv_projector") and model.world_model.mm_inv_projector is not None:
                for p in model.world_model.mm_inv_projector.parameters():
                    p.requires_grad = True
            if hasattr(model.world_model, "pixel_decoder") and model.world_model.pixel_decoder is not None:
                for p in model.world_model.pixel_decoder.parameters():
                    p.requires_grad = False
                model.world_model.pixel_decoder.eval()

    return model


def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArgumentsTest))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    # print("model_args:", model_args)
    # print("data_args:", data_args)
    # print("training_args:", training_args)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        use_fast=False,
    )
    # print("tokenizer:", tokenizer)
    model = build_model(model_args, training_args)
    # print("model:", model)
    train_dataset = PawnNavDataset(
        data_path=data_args.train_data_path,
        tokenizer=tokenizer,
        max_length=data_args.max_length,
    )
    eval_dataset = None
    if data_args.eval_data_path:
        eval_dataset = PawnNavDataset(
            data_path=data_args.eval_data_path,
            tokenizer=tokenizer,
            max_length=data_args.max_length,
        )
    # print("train_dataset:", len(train_dataset))
    # print("sample:", train_dataset[0])
    data_collator = PawnDataCollator(tokenizer=tokenizer, use_progress=model_args.progress_enable)

    # 框架层面使用 HF Trainer
    trainer_cls = importlib.import_module("pawn.trainer").PawnTrainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    if training_args.do_train:
        resume_checkpoint = training_args.resume_from_checkpoint
        if resume_checkpoint:
            print(f"[resume] Use user provided checkpoint: {resume_checkpoint}")
        elif training_args.auto_resume and os.path.isdir(training_args.output_dir):
            auto_checkpoint = get_last_checkpoint(training_args.output_dir)
            if auto_checkpoint is not None:
                resume_checkpoint = auto_checkpoint
                print(f"[resume] Auto resume from latest checkpoint: {resume_checkpoint}")
            else:
                print("[resume] No checkpoint found, start training from scratch.")
        elif not training_args.auto_resume:
            print("[resume] Auto resume disabled, start training from scratch.")
        else:
            print("[resume] Output dir does not exist yet, start training from scratch.")

        train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
        trainer.save_model(training_args.output_dir)
        # if training_args.lora_enable and hasattr(model.backbone, "save_pretrained"):
        #     model.backbone.save_pretrained(training_args.output_dir)
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    if training_args.do_eval and eval_dataset is not None:
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
