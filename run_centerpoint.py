#!/usr/bin/env python3
"""
Run a pretrained CenterPoint model (MMDetection3D, trained on nuScenes) on the
preprocessed LiDAR frames and save the detected 3D boxes.

Input : the .bin files written by preprocess_centerpoint.py with --time-channel
        (float32, N x 5: x, y, z, intensity 0-255, time 0)
Output: results/<frame>.json   one file per frame with every detected object
        results/summary.csv    number of objects per class in every frame

The nuScenes model was trained on 10 LiDAR sweeps stacked together. Because this
sensor does not move, the previous frames can be stacked the same way
(--sweeps, --frame-dt), which gives the model the point density it expects.

Example:
    python run_centerpoint.py --points processed_centerpoint/points --out results
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

MODELS = {
    # name: (config file inside the mmdet3d package, pretrained weights)
    "pillar": (
        "centerpoint/centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py",
        "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
        "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus/"
        "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220811_031844-191a3822.pth",
    ),
    "voxel": (
        "centerpoint/centerpoint_voxel01_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py",
        "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
        "centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus/"
        "centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_030004-9061688e.pth",
    ),
}

NUSCENES_CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
                    "motorcycle", "bicycle", "pedestrian", "traffic_cone"]


def load_config(model_key, config_path):
    import mmdet3d
    from mmengine.config import Config

    if config_path is None:
        config_path = os.path.join(os.path.dirname(mmdet3d.__file__), ".mim", "configs",
                                   MODELS[model_key][0])
    if not os.path.isfile(config_path):
        raise SystemExit(f"config not found: {config_path}\n"
                         "Is mmdet3d 1.4.0 installed in this environment?")
    cfg = Config.fromfile(config_path)

    # The nuScenes pipeline would load sweeps from nuScenes info files. We stack
    # the sweeps ourselves (see stack_sweeps), so remove that step.
    pipeline = cfg.test_dataloader.dataset.pipeline
    cfg.test_dataloader.dataset.pipeline = [t for t in pipeline
                                            if t["type"] != "LoadPointsFromMultiSweeps"]
    return cfg, config_path


def read_points(path):
    pts = np.fromfile(path, dtype=np.float32)
    if pts.size % 5:
        raise SystemExit(f"{path} does not hold 5 values per point. Rerun "
                         "preprocess_centerpoint.py with --time-channel.")
    return pts.reshape(-1, 5)


def stack_sweeps(files, i, n_sweeps, frame_dt):
    """Frame i plus up to n_sweeps-1 earlier frames, with the time lag in column 4."""
    parts = []
    for k in range(n_sweeps):
        j = i - k
        if j < 0:
            break
        pts = read_points(files[j]).copy()
        pts[:, 4] = k * frame_dt
        parts.append(pts)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="processed_centerpoint/points",
                    help="folder with the preprocessed .bin files")
    ap.add_argument("--out", default="results", help="folder for the detections")
    ap.add_argument("--model", choices=sorted(MODELS), default="pillar",
                    help="pillar: CenterPoint-Pillar 0.2 m (lighter); voxel: CenterPoint-Voxel 0.1 m")
    ap.add_argument("--config", help="use your own config file instead of the built-in one")
    ap.add_argument("--weights", help="use your own checkpoint (.pth) instead of the pretrained one")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sweeps", type=int, default=10,
                    help="frames to stack per prediction (nuScenes models use 10; 1 = single frame)")
    ap.add_argument("--frame-dt", type=float, default=0.1,
                    help="seconds between two frames (0.1 for a 10 Hz sensor)")
    ap.add_argument("--score-thr", type=float, default=0.3, help="keep detections at or above this score")
    ap.add_argument("--first", type=int, default=0, help="index of the first frame to process")
    ap.add_argument("--limit", type=int, default=0, help="process only this many frames (0 = all)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.points, "*.bin")))
    if not files:
        raise SystemExit(f"no .bin files found in {args.points}")
    last = len(files) if args.limit <= 0 else min(len(files), args.first + args.limit)
    todo = range(args.first, last)

    from mmdet3d.apis import LidarDet3DInferencer

    cfg, config_path = load_config(args.model, args.config)
    weights = args.weights or MODELS[args.model][1]
    print(f"config : {config_path}")
    print(f"weights: {weights}")
    print(f"device : {args.device}")
    inferencer = LidarDet3DInferencer(model=cfg, weights=weights, device=args.device)
    classes = list(inferencer.model.dataset_meta.get("classes", NUSCENES_CLASSES))

    os.makedirs(args.out, exist_ok=True)
    rows, totals = [], {c: 0 for c in classes}
    t0 = time.time()
    for n, i in enumerate(todo, start=1):
        name = os.path.splitext(os.path.basename(files[i]))[0]
        points = stack_sweeps(files, i, args.sweeps, args.frame_dt)
        pred = inferencer(dict(points=points))["predictions"][0]

        objects = []
        for label, score, box in zip(pred["labels_3d"], pred["scores_3d"], pred["bboxes_3d"]):
            if score < args.score_thr:
                continue
            obj = {"class": classes[label], "score": round(float(score), 4),
                   # box centre at the bottom face, size, heading (radians, from the x axis)
                   "x": box[0], "y": box[1], "z": box[2],
                   "dx": box[3], "dy": box[4], "dz": box[5], "yaw": box[6]}
            if len(box) >= 9:
                obj["vx"], obj["vy"] = box[7], box[8]
            objects.append({k: (round(float(v), 4) if isinstance(v, float) else v)
                            for k, v in obj.items()})

        with open(os.path.join(args.out, name + ".json"), "w") as fh:
            json.dump({"frame": name, "points_used": int(len(points)),
                       "score_threshold": args.score_thr, "objects": objects}, fh, indent=1)

        counts = {c: 0 for c in classes}
        for o in objects:
            counts[o["class"]] += 1
            totals[o["class"]] += 1
        rows.append({"frame": name, "total": len(objects), **counts})

        if n % 20 == 0 or n == len(todo):
            fps = n / (time.time() - t0)
            print(f"[{n}/{len(todo)}] {name}: {len(objects)} objects  ({fps:.1f} frames/s)")

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["frame", "total"] + classes)
        writer.writeheader()
        writer.writerows(rows)

    print("\nobjects found over all frames (score >= %.2f):" % args.score_thr)
    for c in classes:
        if totals[c]:
            print(f"  {c:22s} {totals[c]}")
    if not any(totals.values()):
        print("  none - try a lower --score-thr, --rotate-z 90 in the preprocessing, "
              "or a different --sweeps")
    print(f"\nresults saved in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
