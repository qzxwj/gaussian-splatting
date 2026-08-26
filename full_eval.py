#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
from argparse import ArgumentParser
import time

mipnerf360_outdoor_scenes = ["bicycle", "flowers", "garden", "stump", "treehill"]
mipnerf360_indoor_scenes = ["room", "counter", "kitchen", "bonsai"]
tanks_and_temples_scenes = ["truck", "train"]
deep_blending_scenes = ["drjohnson", "playroom"]

parser = ArgumentParser(description="Full evaluation script parameters")
parser.add_argument("--skip_training", action="store_true")
parser.add_argument("--skip_rendering", action="store_true")
parser.add_argument("--skip_metrics", action="store_true")
parser.add_argument("--output_path", default="./eval")
parser.add_argument("--use_depth", action="store_true")
parser.add_argument("--use_expcomp", action="store_true")
parser.add_argument("--fast", action="store_true")
parser.add_argument("--aa", action="store_true")
parser.add_argument("--gpu", type=int, nargs="+", default=[0],
                    help="GPU index list, e.g. --gpu 0 4 7")

args, _ = parser.parse_known_args()

all_scenes = []
all_scenes.extend(mipnerf360_outdoor_scenes)
all_scenes.extend(mipnerf360_indoor_scenes)
all_scenes.extend(tanks_and_temples_scenes)
all_scenes.extend(deep_blending_scenes)

if not args.skip_training or not args.skip_rendering:
    parser.add_argument('--mipnerf360', "-m360", required=True, type=str)
    parser.add_argument("--tanksandtemples", "-tat", required=True, type=str)
    parser.add_argument("--deepblending", "-db", required=True, type=str)
    args = parser.parse_args()

gpu_list = args.gpu
cmd_list = []
cmd_idx = 0
m360_timing = tandt_timing = db_timing = 0.0


def next_gpu():
    global cmd_idx
    gpu = gpu_list[cmd_idx % len(gpu_list)]
    cmd_idx += 1
    return gpu


def add_cmd(cmd):
    gpu = next_gpu()
    full = f"CUDA_VISIBLE_DEVICES={gpu} {cmd}"
    cmd_list.append(full)
    return full


def run_cmds(cmds):
    for cmd in cmds:
        print(f">>> {cmd}")
        exit_code = os.system(cmd)
        if exit_code != 0:
            raise SystemExit(f"Command failed with exit code {exit_code}: {cmd}")


train_m360_cmds = []
train_tandt_cmds = []
train_db_cmds = []
render_cmds = []
metric_cmds = []

if not args.skip_training:
    common_args = " --disable_viewer --quiet --eval --test_iterations -1 "

    if args.aa:
        common_args += " --antialiasing "
    if args.use_depth:
        common_args += " -d depths2/ "

    if args.use_expcomp:
        common_args += " --exposure_lr_init 0.001 --exposure_lr_final 0.0001 --exposure_lr_delay_steps 5000 --exposure_lr_delay_mult 0.001 --train_test_exp "

    if args.fast:
        common_args += " --optimizer_type sparse_adam "

    for scene in mipnerf360_outdoor_scenes:
        source = args.mipnerf360 + "/" + scene
        train_m360_cmds.append(add_cmd("python train.py -s " + source + " -i images_4 -m " + args.output_path + "/" + scene + common_args))
    for scene in mipnerf360_indoor_scenes:
        source = args.mipnerf360 + "/" + scene
        train_m360_cmds.append(add_cmd("python train.py -s " + source + " -i images_2 -m " + args.output_path + "/" + scene + common_args))
    for scene in tanks_and_temples_scenes:
        source = args.tanksandtemples + "/" + scene
        train_tandt_cmds.append(add_cmd("python train.py -s " + source + " -m " + args.output_path + "/" + scene + common_args))
    for scene in deep_blending_scenes:
        source = args.deepblending + "/" + scene
        train_db_cmds.append(add_cmd("python train.py -s " + source + " -m " + args.output_path + "/" + scene + common_args))

if not args.skip_rendering:
    all_sources = []
    for scene in mipnerf360_outdoor_scenes:
        all_sources.append(args.mipnerf360 + "/" + scene)
    for scene in mipnerf360_indoor_scenes:
        all_sources.append(args.mipnerf360 + "/" + scene)
    for scene in tanks_and_temples_scenes:
        all_sources.append(args.tanksandtemples + "/" + scene)
    for scene in deep_blending_scenes:
        all_sources.append(args.deepblending + "/" + scene)

    common_args = " --quiet --eval --skip_train"

    if args.aa:
        common_args += " --antialiasing "
    if args.use_expcomp:
        common_args += " --train_test_exp "

    for scene, source in zip(all_scenes, all_sources):
        render_cmds.append(add_cmd("python render.py --iteration 7000 -s " + source + " -m " + args.output_path + "/" + scene + common_args))
        render_cmds.append(add_cmd("python render.py --iteration 30000 -s " + source + " -m " + args.output_path + "/" + scene + common_args))

if not args.skip_metrics:
    scenes_string = ""
    for scene in all_scenes:
        scenes_string += "\"" + args.output_path + "/" + scene + "\" "
    metric_cmds.append(add_cmd("python metrics.py -m " + scenes_string))

script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_full_eval.sh")
with open(script_path, "w") as f:
    f.write("#!/bin/bash\n")
    for cmd in cmd_list:
        f.write(cmd + "\n")
print(f"Wrote {len(cmd_list)} commands to {script_path} (gpus={gpu_list})")

os.makedirs(args.output_path, exist_ok=True)

if not args.skip_training:
    start_time = time.time()
    run_cmds(train_m360_cmds)
    m360_timing = (time.time() - start_time) / 60.0

    start_time = time.time()
    run_cmds(train_tandt_cmds)
    tandt_timing = (time.time() - start_time) / 60.0

    start_time = time.time()
    run_cmds(train_db_cmds)
    db_timing = (time.time() - start_time) / 60.0

    with open(os.path.join(args.output_path, "timing.txt"), 'w') as file:
        file.write(f"m360: {m360_timing} minutes \n tandt: {tandt_timing} minutes \n db: {db_timing} minutes\n")

if not args.skip_rendering:
    run_cmds(render_cmds)

if not args.skip_metrics:
    run_cmds(metric_cmds)
