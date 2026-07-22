# -*- coding: utf-8 -*-
"""
Closed-loop evaluation of the PAWN policy in the NavGym UAV simulator.

For every episode the policy is stepped through the environment:
  1. NavGym renders the current top-down drone view from the ortho map,
  2. PAWN samples candidate action sequences and picks the one with the highest
     predicted task progress (see ``infer.ProgressPolicy``),
  3. NavGym executes the chosen actions and updates the UAV pose,
  4. loop until STOP or a step budget, then compute planning metrics
     (NE / SR / OSR / SPL).

Data dependencies (the public CityNav benchmark — NOT bundled in this repo):
  --image_dir   ortho RGB-D maps, one ``<map_name>.tif`` + ``<map_name>.png`` per
                map (default ``data/rgbd-new``).
  --eval_data   instruction JSON: a dict keyed by sample id, each value having
                at least ``episode_id`` and ``instruction``.
  --citynav_data  CityNav mturk trajectory JSON (used to build episodes/targets).
  CityRefer objects under ``data/cityrefer/`` (see gsamllavanav/defaultpaths.py).

See README for the expected ``data/`` layout.
"""

import os
import sys
import json
import argparse
import multiprocessing as mp
from datetime import datetime

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from infer import ProgressPolicy, action_dict, enable_fast_math, DTYPE, ATTN_IMPLEMENTATION

from navgym.models.CityNavData import CityNavData
from navgym.models.NavGym import NavGym
from navgym.tools.EvalTools import eval_planning_metrics


MAX_TOTAL_STEPS = 160


def to_actions_list(actions):
    return [action_dict[a] for a in actions]


def write_json_file(file_path, data):
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def eval_one_episode(citynav_data, citynav_index, eval_data, key, policy, render_dir, worker_id=0):
    cur_episode_id = eval_data[key]["episode_id"]
    if cur_episode_id not in citynav_index:
        print(f"Warning: {cur_episode_id} not in citynav_data")
        return None, None, None, None

    navGym = NavGym(citynav_data[citynav_index[cur_episode_id]], data_dir=render_dir)
    history_views = []
    history_actions = []
    cur_pose = navGym.start_pose
    cur_trajectory = [cur_pose]
    total_steps = 0
    total_actions = []
    progress_records = []
    k = 0
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f") + f"_w{worker_id}"

    while True:
        data_dict = dict()
        data_dict["episode_id_case"] = navGym.episode_id + f"_case{k}"
        data_dict["instruction"] = eval_data[key]["instruction"]

        save_path = navGym.father_image_dir + f"/{stamp}_case_{k}"
        os.makedirs(save_path, exist_ok=True)

        data_dict["history_actions"] = history_actions.copy()
        data_dict["history_views"] = []
        for index in [-7, -4, -2, -1]:
            if len(history_views) >= abs(index):
                data_dict["history_views"].append(history_views[index])

        _, cur_view = navGym._get_cur_drone_view()
        plt.imsave(save_path + "/cur_view.jpg", cur_view)
        data_dict["cur_view"] = save_path + "/cur_view.jpg"
        history_views.append(save_path + "/cur_view.jpg")
        data_dict["cur_position"] = navGym.cur_position

        actions, progress, _ = policy.act(data_dict)
        progress_records.append(progress)

        history_actions.extend(actions)
        actions_list = to_actions_list(actions)
        for action in actions_list:
            if action == 0:
                break
            cur_trajectory.append(navGym.cur_pose)
            navGym.step(action, savefig=False, saveviewfig=False)

        total_steps += len(actions_list)
        total_actions.extend(actions)

        if actions[-1] == "STOP" or total_steps >= MAX_TOTAL_STEPS:
            break
        k += 1

    print(f"[{key}] actions={total_actions} progress={[round(p, 3) for p in progress_records]}")
    result_data = {
        "actions": total_actions,
        "end_position": navGym.cur_position,
        "end_position_px": navGym.cur_position_px,
        "total_steps": total_steps,
        "progress_seq": progress_records,
    }
    return (key, citynav_data[citynav_index[cur_episode_id]].episode, cur_trajectory, result_data)


def _resolve_device_list(num_gpus):
    if not torch.cuda.is_available():
        return ["cpu"]
    total = torch.cuda.device_count()
    if num_gpus <= 0 or num_gpus > total:
        num_gpus = total
    return [f"cuda:{i}" for i in range(num_gpus)]


def _mp_worker(worker_id, device, policy_kwargs, citynav_data_path, image_dir,
               render_dir, task_queue, result_queue):
    enable_fast_math()
    try:
        policy = ProgressPolicy(device=device, **policy_kwargs)
        print(f"[Worker {worker_id}] model loaded on {device}")
    except Exception as e:
        print(f"[Worker {worker_id}] failed to load model on {device}: {e}")
        return
    try:
        citynav_data = CityNavData(citynav_data_path, image_dir=image_dir)
        citynav_index = {item.episode.id[-1]: k for k, item in enumerate(citynav_data)}
    except Exception as e:
        print(f"[Worker {worker_id}] failed to load CityNavData: {e}")
        return

    while True:
        task = task_queue.get()
        if task is None:
            break
        key, eval_item = task
        try:
            result = eval_one_episode(
                citynav_data, citynav_index, {key: eval_item}, key,
                policy=policy, render_dir=render_dir, worker_id=worker_id,
            )
            result_queue.put(result)
        except Exception as e:
            print(f"[Worker {worker_id}] failed on {key}: {e}")
            result_queue.put((key, None, None, None))


def run_eval(eval_data, citynav_data_path, image_dir, render_dir, policy_kwargs,
             num_gpus=-1, workers_per_gpu=1):
    device_list = _resolve_device_list(num_gpus)
    total_workers = max(1, len(device_list) * workers_per_gpu)
    print(f"[Parallel] devices={device_list}, workers={total_workers}")

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    workers = []
    for idx in range(total_workers):
        device = device_list[idx % len(device_list)]
        p = ctx.Process(
            target=_mp_worker,
            args=(idx, device, policy_kwargs, citynav_data_path, image_dir,
                  render_dir, task_queue, result_queue),
        )
        p.daemon = True
        p.start()
        workers.append(p)

    keys = list(eval_data.keys())
    for key in keys:
        task_queue.put((key, eval_data[key]))
    for _ in workers:
        task_queue.put(None)

    episodes, trajectories, action_records = {}, {}, {}
    with tqdm(total=len(keys)) as pbar:
        for _ in range(len(keys)):
            key, eid, traj, actions = result_queue.get()
            if eid is not None:
                episodes[key] = eid
                trajectories[key] = traj
                action_records[key] = actions
            pbar.update(1)
    for p in workers:
        p.join()

    return episodes, trajectories, action_records


def main():
    parser = argparse.ArgumentParser(description="Closed-loop PAWN evaluation in NavGym.")
    # weights
    parser.add_argument("--base_model_path", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter_dir", default=None,
                        help="SFT/LoRA hf_model dir (LoRA adapter + world_model.bin).")
    parser.add_argument("--backbone_dir", default=None,
                        help="Full backbone HF dir (alternative to --adapter_dir).")
    parser.add_argument("--world_model_path", default=None,
                        help="Path to world_model.bin (progress head weights).")
    parser.add_argument("--attn_implementation", default=ATTN_IMPLEMENTATION)
    parser.add_argument("--num_rollouts", type=int, default=4)
    # data (public CityNav benchmark; not bundled)
    parser.add_argument("--eval_data", required=True,
                        help="Instruction JSON (dict keyed by id, with episode_id + instruction).")
    parser.add_argument("--citynav_data", required=True,
                        help="CityNav mturk trajectory JSON.")
    parser.add_argument("--image_dir", default="data/rgbd-new",
                        help="Ortho RGB-D maps dir (<map_name>.tif + <map_name>.png).")
    parser.add_argument("--render_dir", default="nav_render_output",
                        help="Where NavGym writes rendered views during eval.")
    # runtime
    parser.add_argument("--num_gpus", type=int, default=-1,
                        help="-1 = all visible GPUs.")
    parser.add_argument("--workers_per_gpu", type=int, default=1)
    parser.add_argument("--output", default="eval_results.json")
    parser.add_argument("--actions_output", default="eval_actions.json")
    args = parser.parse_args()

    policy_kwargs = dict(
        base_model_path=args.base_model_path,
        adapter_dir=args.adapter_dir,
        backbone_dir=args.backbone_dir,
        world_model_path=args.world_model_path,
        attn_implementation=args.attn_implementation,
        num_rollouts=args.num_rollouts,
        dtype=DTYPE,
        data_root=REPO_ROOT,
    )

    with open(args.eval_data, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    render_dir = os.path.abspath(args.render_dir)
    episodes, trajectories, action_records = run_eval(
        eval_data,
        citynav_data_path=args.citynav_data,
        image_dir=args.image_dir,
        render_dir=render_dir,
        policy_kwargs=policy_kwargs,
        num_gpus=args.num_gpus,
        workers_per_gpu=args.workers_per_gpu,
    )

    metrics = eval_planning_metrics(episodes, trajectories, use_teacher_dst=True)
    result = {
        "NE": metrics.mean_final_pos_to_goal_dist,
        "SR": metrics.success_rate_final_pos_to_goal,
        "OSR": metrics.success_rate_oracle_pos_to_goal,
        "SPL": metrics.success_rate_weighted_by_path_length,
        "num_episodes": len(episodes),
    }
    print(f"\n=== Metrics ===\n{json.dumps(result, indent=2)}")
    write_json_file(args.output, result)
    write_json_file(args.actions_output, action_records)
    print(f"Saved metrics -> {args.output}\nSaved actions -> {args.actions_output}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
