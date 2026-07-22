# -*- coding: utf-8 -*-
"""
Standalone inference for the PAWN policy (future-view latent
supervision + task-progress head).

For every sample the policy:
  1. samples ``--num_rollouts`` candidate action sequences with the LM head, then
  2. scores each candidate with the progress head (predicted task progress after
     executing that sequence) and keeps the highest-scoring one.

The script is decoupled from any closed-loop simulator: it consumes a JSON list
of samples (same schema as the training data) and writes the predicted action
sequence + progress score for each sample. This makes single-step inference
reproducible from a handful of sample images, without any private benchmark
environment or model weights.

Weight loading (both optional; without them the progress head is randomly
initialized and results are meaningless):
  - SFT / LoRA: ``--adapter_dir`` pointing to a ``hf_model`` directory that
    contains the LoRA adapter and ``world_model.bin``.
  - Full backbone: ``--backbone_dir`` (a full HF Qwen2.5-VL directory) plus an
    optional ``--world_model_path``.

The base model (tokenizer / processor / vision tower) is always read from
``--base_model_path``.
"""

import os
import sys
import json
import re
import argparse

import torch
from PIL import Image

# Make the ``pawn`` package importable when running from the repo root.
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from peft import PeftModel

from pawn.model.language_model.model_qwen25vl import (
    ModelConfig,
    ModelForConditionalGeneration,
)


# ===================== defaults =====================
DEFAULT_BASE_MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct"
ATTN_IMPLEMENTATION = "sdpa"  # "flash_attention_2" is faster but needs the flash-attn package
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

NUM_ROLLOUTS = 4          # number of candidate action sequences per step
TEMPERATURE = 1.0
TOP_P = 0.9
MAX_NEW_TOKENS = 64
IMAGE_EMBED_LEN = 256     # must match training _infer_boi_eoi
IMAGE_TOKEN_ID = 151655   # Qwen2.5-VL <|image_pad|>

# Score reuse: the vision tower encodes the prompt images only once and reuses
# the embeddings across all candidates (numerically identical, avoids re-running
# the ViT per candidate).
SCORE_REUSE_IMAGE_EMBEDS = True


action_dict = {
    "MOVE_FORWARD": 1,
    "TURN_LEFT": 3,
    "TURN_RIGHT": 2,
    "STOP": 0,
}
ALLOWED_ACTIONS = ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP"]


# ===================== prompt (identical to train.py) =====================
SYSTEM_PROMPT = """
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


def build_user_prompt(sample):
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
- Historical top-down views (from oldest to newest) show the UAV's past observations. 
- The last image is the current top-down view of the UAV.  
- In all images, the **top of the image corresponds to the UAV's forward direction** (its heading).

Based on the navigation instruction, the UAV's current state, the previously executed actions (which can help infer the UAV's current orientation and progress), and the provided images, predict how the UAV should move **step by step** to follow the instruction accurately.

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


def parse_response(response):
    response = response.replace("'", '"')
    match = re.search(r"\[(.*?)\]", response, flags=re.S)
    if match:
        response = match.group(0)
    try:
        actions = json.loads(response)
        if (
            isinstance(actions, list)
            and actions
            and all(isinstance(a, str) and a in ALLOWED_ACTIONS for a in actions)
        ):
            return actions, True
        return ["STOP"], False
    except json.JSONDecodeError:
        return ["STOP"], False


def safe_open_rgb(path):
    with open(path, "rb") as f:
        return Image.open(f).convert("RGB")


def resolve_path(path, data_root):
    """Resolve possibly-relative image paths against the sample file directory."""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(data_root, path)


class ProgressPolicy:
    """Local policy: sample candidate action sequences, pick the one with the
    highest predicted progress from the progress head."""

    def __init__(
        self,
        base_model_path,
        adapter_dir=None,
        device=DEVICE,
        dtype=DTYPE,
        backbone_dir=None,
        world_model_path=None,
        attn_implementation=ATTN_IMPLEMENTATION,
        num_rollouts=NUM_ROLLOUTS,
        data_root=".",
    ):
        self.device = device
        self.dtype = dtype
        self.num_rollouts = num_rollouts
        self.data_root = data_root
        self.reuse_score_image_embeds = SCORE_REUSE_IMAGE_EMBEDS
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_path, trust_remote_code=True, use_fast=False
        )
        self.processor = AutoProcessor.from_pretrained(
            base_model_path, trust_remote_code=True
        )

        base_config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
        cfg_dict = base_config.to_dict()
        cfg_dict["world_model_enable"] = True
        cfg_dict["_name_or_path"] = backbone_dir if backbone_dir else base_model_path
        if attn_implementation:
            cfg_dict["attn_implementation"] = attn_implementation
            cfg_dict["_attn_implementation"] = attn_implementation
        model_config = ModelConfig(**cfg_dict)

        model = ModelForConditionalGeneration(config=model_config)

        if backbone_dir:
            print(f"[Load] full backbone from {backbone_dir}")
            world_bin = world_model_path or os.path.join(backbone_dir, "world_model.bin")
            self._load_world_model(model, world_bin)
        elif adapter_dir and os.path.isdir(adapter_dir):
            model.backbone = PeftModel.from_pretrained(model.backbone, adapter_dir)
            model.backbone = model.backbone.merge_and_unload()
            print(f"[Load] merged LoRA adapter from {adapter_dir}")
            world_bin = world_model_path or os.path.join(adapter_dir, "world_model.bin")
            self._load_world_model(model, world_bin)
        else:
            print(
                "[Warn] No backbone_dir/adapter_dir given: using base weights, "
                "progress head is randomly initialized (results are not meaningful)."
            )

        self.model = model.to(device=device, dtype=dtype).eval()
        self.image_token_id = self._resolve_image_token_id()

    @staticmethod
    def _load_world_model(model, world_bin):
        if os.path.isfile(world_bin) and model.world_model is not None:
            state = torch.load(world_bin, map_location="cpu")
            missing, unexpected = model.world_model.load_state_dict(state, strict=False)
            print(f"[Load] world_model.bin: missing={len(missing)} unexpected={len(unexpected)}")
        else:
            print(f"[Warn] world_model.bin not found at {world_bin}; progress head is random.")

    def _resolve_image_token_id(self):
        for tk in ("<|image_pad|>", "<image>", "<|vision_pad|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tk)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                return tid
        return IMAGE_TOKEN_ID

    def _build_image_contents(self, sample):
        history_views = sample.get("history_views", []) or []
        new_history_views = []
        for index in [-7, -4, -2, -1]:
            if len(history_views) >= abs(index):
                new_history_views.append(history_views[index])
        history_views = new_history_views
        cur_view = sample.get("cur_view")

        image_paths = []
        contents = []
        for i, p in enumerate(history_views, 1):
            rp = resolve_path(p, self.data_root)
            contents.append({"type": "image", "image": f"file://{os.path.abspath(rp)}"})
            contents.append({"type": "text", "text": f"(Above is historical view {i})"})
            image_paths.append(rp)
        if cur_view:
            rp = resolve_path(cur_view, self.data_root)
            contents.append({"type": "image", "image": f"file://{os.path.abspath(rp)}"})
            contents.append({"type": "text", "text": "(Above is the current view)"})
            image_paths.append(rp)
        contents.append({"type": "text", "text": build_user_prompt(sample)})
        return contents, image_paths

    def _build_prompt_inputs(self, sample):
        image_contents, image_paths = self._build_image_contents(sample)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": image_contents},
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images = [safe_open_rgb(p) for p in image_paths]
        model_inputs = self.processor(
            text=[text], images=images, padding=True, return_tensors="pt"
        )
        return model_inputs

    def _infer_boi_eoi(self, input_ids):
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            return None, None
        boi = int(positions[-1].item())
        eoi = boi + IMAGE_EMBED_LEN - 1
        return boi, eoi

    @property
    def _pad_id(self):
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        return pad

    @staticmethod
    def _repeat_inputs(model_inputs, n, device):
        out = {}
        input_ids = model_inputs["input_ids"].to(device)
        out["input_ids"] = input_ids.repeat(n, 1)
        attn = model_inputs.get("attention_mask")
        if attn is None:
            attn = torch.ones_like(input_ids)
        out["attention_mask"] = attn.to(device).repeat(n, 1)
        pv = model_inputs.get("pixel_values")
        if pv is not None:
            out["pixel_values"] = pv.to(device).repeat(n, 1)
        thw = model_inputs.get("image_grid_thw")
        if thw is not None:
            out["image_grid_thw"] = thw.to(device).repeat(n, 1)
        return out

    @torch.no_grad()
    def _generate_candidates(self, model_inputs):
        """One batched sampling call producing ``num_rollouts`` candidates."""
        prompt_len = model_inputs["input_ids"].shape[1]
        gen_inputs = self._repeat_inputs(model_inputs, self.num_rollouts, self.device)
        out = self.model.generate(
            **gen_inputs,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_new_tokens=MAX_NEW_TOKENS,
            num_return_sequences=1,
            pad_token_id=self._pad_id,
        )
        new_ids = out[:, prompt_len:]
        texts = self.tokenizer.batch_decode(new_ids, skip_special_tokens=True)

        candidates = []
        seen = set()
        for text in texts:
            actions, ok = parse_response(text)
            if not ok:
                continue
            key = tuple(actions)
            if key not in seen:
                seen.add(key)
                candidates.append(actions)
        return candidates

    @torch.no_grad()
    def _score_batch(self, model_inputs, candidates):
        """Predict progress in [0, 1] for a batch of candidate action sequences."""
        if not candidates:
            return []

        prompt_ids = model_inputs["input_ids"][0].to(self.device)
        prompt_len = int(prompt_ids.shape[0])

        reply_ids_list = []
        for actions in candidates:
            assistant_text = json.dumps(actions, ensure_ascii=False)
            rid = self.tokenizer(
                assistant_text, add_special_tokens=False, return_tensors="pt"
            ).input_ids[0].to(self.device)
            reply_ids_list.append(rid)

        m = len(candidates)
        reply_lens = [int(r.shape[0]) for r in reply_ids_list]
        max_len = prompt_len + max(reply_lens)

        input_ids = torch.full(
            (m, max_len), self._pad_id, dtype=prompt_ids.dtype, device=self.device
        )
        attention_mask = torch.zeros((m, max_len), dtype=torch.long, device=self.device)
        for i, rid in enumerate(reply_ids_list):
            full = torch.cat([prompt_ids, rid], dim=0)
            input_ids[i, : full.shape[0]] = full
            attention_mask[i, : full.shape[0]] = 1

        boi, eoi = self._infer_boi_eoi(input_ids[0])
        token_positions = {
            "image_starts": [boi] * m,
            "image_ends": [((eoi + 1) if eoi is not None else None)] * m,
            "label_starts": [prompt_len] * m,
            "label_nums": reply_lens,
        }

        pixel_values = model_inputs.get("pixel_values")
        image_grid_thw = model_inputs.get("image_grid_thw")

        if (
            self.reuse_score_image_embeds
            and pixel_values is not None
            and image_grid_thw is not None
        ):
            pixel_values = pixel_values.to(self.device)
            image_grid_thw = image_grid_thw.to(self.device)
            visual = self.model.backbone.visual
            img_embeds = visual(pixel_values.type(visual.dtype), grid_thw=image_grid_thw)
            embed_tokens = self.model.backbone.get_input_embeddings()
            inputs_embeds = embed_tokens(input_ids)
            image_mask = (input_ids == self.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            img_embeds_rep = img_embeds.repeat(m, 1).to(inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, img_embeds_rep)
            pred = self.model.predict_progress(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_positions=token_positions,
                image_grid_thw=image_grid_thw.repeat(m, 1),
                inputs_embeds=inputs_embeds,
            )
        else:
            if pixel_values is not None:
                pixel_values = pixel_values.to(self.device).repeat(m, 1)
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(self.device).repeat(m, 1)
            pred = self.model.predict_progress(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_positions=token_positions,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        if pred is None:
            return [0.0] * m
        return [float(x) for x in pred.tolist()]

    @torch.no_grad()
    def act(self, sample):
        """Return (best_actions, best_progress, all_scored_candidates)."""
        model_inputs = self._build_prompt_inputs(sample)
        candidates = self._generate_candidates(model_inputs)
        if not candidates:
            return ["STOP"], 0.0, []

        progresses = self._score_batch(model_inputs, candidates)
        scored = list(zip(candidates, progresses))
        scored.sort(key=lambda x: x[1], reverse=True)
        best_actions, best_progress = scored[0]
        return best_actions, best_progress, scored


def enable_fast_math():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    except Exception as e:
        print(f"[warn] enable_fast_math failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Single-step inference on a sample JSON.")
    parser.add_argument("--base_model_path", default=DEFAULT_BASE_MODEL_PATH,
                        help="Base Qwen2.5-VL checkpoint path or hub id.")
    parser.add_argument("--adapter_dir", default=None,
                        help="SFT/LoRA hf_model directory (LoRA adapter + world_model.bin).")
    parser.add_argument("--backbone_dir", default=None,
                        help="Full backbone HF directory (alternative to --adapter_dir).")
    parser.add_argument("--world_model_path", default=None,
                        help="Path to world_model.bin (progress head + cross-attention weights).")
    parser.add_argument("--input", default="data/sample_infer.json",
                        help="JSON list of samples to run inference on.")
    parser.add_argument("--output", default="predictions.json",
                        help="Where to write the predictions.")
    parser.add_argument("--num_rollouts", type=int, default=NUM_ROLLOUTS)
    parser.add_argument("--attn_implementation", default=ATTN_IMPLEMENTATION,
                        help="flash_attention_2 / sdpa / eager")
    args = parser.parse_args()

    enable_fast_math()

    with open(args.input, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if not isinstance(samples, list):
        raise ValueError(f"Expected a top-level JSON list in {args.input}")

    # Relative image paths inside the sample file are resolved against the repo
    # root (run this script from the repo root, matching the training setup).
    data_root = REPO_ROOT

    policy = ProgressPolicy(
        args.base_model_path,
        adapter_dir=args.adapter_dir,
        backbone_dir=args.backbone_dir,
        world_model_path=args.world_model_path,
        attn_implementation=args.attn_implementation,
        num_rollouts=args.num_rollouts,
        data_root=data_root,
    )

    results = []
    for i, sample in enumerate(samples):
        best_actions, best_progress, scored = policy.act(sample)
        print(
            f"[{i}] instruction={sample.get('instruction', '')[:60]!r} "
            f"-> {best_actions} (progress={best_progress:.3f})"
        )
        results.append({
            "key": sample.get("key", i),
            "instruction": sample.get("instruction", ""),
            "predicted_actions": best_actions,
            "predicted_progress": best_progress,
            "candidates": [
                {"actions": a, "progress": p} for a, p in scored
            ],
        })

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} predictions to {args.output}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
