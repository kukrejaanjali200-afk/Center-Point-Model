#!/usr/bin/env python3
"""
Preprocess LiDAR .pcd frames into CenterPoint input.

For every input frame this script:
  1. reads the .pcd file (binary or ascii)                -> x, y, z, intensity
     and optionally rotates it about z (--rotate-z) and shifts it up/down (--z-shift)
  2. drops invalid returns (NaN / inf / all-zero points)
  3. drops points closer than --min-range to the sensor
  4. crops to the detection range (--pc-range)
  5. scales intensity  (--intensity-mode, see below)
  6. saves  points/<frame>.bin   float32, shape (N, 4)  or (N, 5) with --time-channel
     (with --format npy it saves points/<frame>.npy instead, the layout OpenPCDet's
      custom dataset reads)

Intensity modes (match the model you will use):
  nuscenes  clip at --intensity-max, rescale to 0..255   (CenterPoint nuScenes configs)
  unit      clip at --intensity-max, rescale to 0..1     (KITTI-style)
  tanh      tanh(raw / --intensity-max)                  (Waymo-style)

With --voxels it also builds the 3D voxel tensors that CenterPoint-Voxel consumes
(frameworks normally do this step themselves, so it is optional):
  7. saves  voxels/<frame>.npz   with
        voxels      (V, max_points, C)   points grouped per voxel, zero padded
        coords      (V, 3)               voxel index as (z, y, x)
        num_points  (V,)                 real points in each voxel
        mean        (V, C)               mean of the points in each voxel
                                         (the "MeanVFE" feature CenterPoint-Voxel uses)

Only numpy is required.

Example:
    python preprocess_centerpoint.py --input lidar --output processed_centerpoint
    python preprocess_centerpoint.py --input lidar --output processed_centerpoint --voxels
"""
import argparse
import glob
import json
import os

import numpy as np

PCD_TYPES = {("F", 4): "<f4", ("F", 8): "<f8",
             ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8",
             ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8"}


def read_pcd(path):
    """Return a structured numpy array with one entry per point."""
    with open(path, "rb") as fh:
        header = {}
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: no DATA line in header")
            line = line.decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break

        fields = header["FIELDS"]
        sizes = [int(s) for s in header["SIZE"]]
        types = header["TYPE"]
        counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
        n_points = int(header["POINTS"][0])
        dtype = np.dtype([(f, PCD_TYPES[(t, s)], (c,)) if c > 1 else (f, PCD_TYPES[(t, s)])
                          for f, s, t, c in zip(fields, sizes, types, counts)])

        encoding = header["DATA"][0].lower()
        if encoding == "binary":
            return np.frombuffer(fh.read(n_points * dtype.itemsize), dtype=dtype, count=n_points)
        if encoding == "ascii":
            raw = np.loadtxt(fh, dtype=np.float64, ndmin=2)
            out = np.zeros(len(raw), dtype=dtype)
            for col, name in enumerate(fields):
                out[name] = raw[:, col]
            return out
        raise ValueError(f"{path}: DATA {encoding} is not supported (use binary or ascii)")


def scale_intensity(raw, mode, intensity_max):
    raw = np.maximum(raw, 0.0)
    if mode == "nuscenes":
        return np.minimum(raw, intensity_max) / intensity_max * 255.0
    if mode == "unit":
        return np.minimum(raw, intensity_max) / intensity_max
    if mode == "tanh":
        return np.tanh(raw / intensity_max)
    raise ValueError(mode)


def clean_points(cloud, pc_range, min_range, intensity_mode, intensity_max, time_channel,
                 rotate_z=0.0, z_shift=0.0):
    """Steps 1b-5. Returns float32 (N, 4 or 5) and a dict of how many points each step removed."""
    n_ch = 5 if time_channel else 4
    pts = np.zeros((len(cloud), n_ch), dtype=np.float32)
    x = cloud["x"].astype(np.float64)
    y = cloud["y"].astype(np.float64)
    if rotate_z:
        a = np.radians(rotate_z)
        x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    pts[:, 0], pts[:, 1], pts[:, 2] = x, y, cloud["z"].astype(np.float64) + z_shift
    pts[:, 3] = cloud["intensity"] if "intensity" in cloud.dtype.names else 0.0
    # column 4 (if present) is the nuScenes "time lag" feature: 0 for a single sweep
    stats = {"raw": len(pts)}

    dist = np.linalg.norm(pts[:, :2], axis=1)   # distance from the sensor axis (unaffected by --z-shift)
    dist = np.hypot(dist, cloud["z"].astype(np.float32))
    valid = np.isfinite(pts).all(axis=1) & (dist > 1e-6)
    stats["invalid"] = int((~valid).sum())

    near = valid & (dist < min_range)
    stats["too_close"] = int(near.sum())
    valid &= ~near

    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    inside = ((pts[:, 0] >= x_min) & (pts[:, 0] < x_max) &
              (pts[:, 1] >= y_min) & (pts[:, 1] < y_max) &
              (pts[:, 2] >= z_min) & (pts[:, 2] < z_max))
    stats["out_of_range"] = int((valid & ~inside).sum())
    valid &= inside

    pts = pts[valid]
    pts[:, 3] = scale_intensity(pts[:, 3], intensity_mode, intensity_max)
    stats["kept"] = len(pts)
    return pts, stats


def voxelize(pts, pc_range, voxel_size, max_points, max_voxels, rng):
    """Step 7. Group points into 3D voxels."""
    lo = np.array(pc_range[:3], dtype=np.float64)
    hi = np.array(pc_range[3:], dtype=np.float64)
    vs = np.array(voxel_size, dtype=np.float64)
    grid = np.round((hi - lo) / vs).astype(np.int64)           # (nx, ny, nz)

    pts = pts[rng.permutation(len(pts))]   # so that over-full voxels keep a random subset
    idx = np.clip(((pts[:, :3] - lo) / vs).astype(np.int64), 0, grid - 1)
    key = (idx[:, 2] * grid[1] + idx[:, 1]) * grid[0] + idx[:, 0]

    order = np.argsort(key, kind="stable")
    pts, key = pts[order], key[order]
    uniq, start, count = np.unique(key, return_index=True, return_counts=True)

    if len(uniq) > max_voxels:             # too many non-empty voxels: keep a random subset
        keep = np.sort(rng.choice(len(uniq), max_voxels, replace=False))
        uniq, start, count = uniq[keep], start[keep], count[keep]

    n_vox = len(uniq)
    num_points = np.minimum(count, max_points).astype(np.int32)
    slot = np.arange(max_points)[None, :]
    filled = slot < num_points[:, None]
    voxels = np.zeros((n_vox, max_points, pts.shape[1]), dtype=np.float32)
    voxels[filled] = pts[(start[:, None] + slot)[filled]]
    mean = (voxels.sum(axis=1) / num_points[:, None]).astype(np.float32)

    coords = np.zeros((n_vox, 3), dtype=np.int32)              # (z, y, x)
    coords[:, 2] = uniq % grid[0]
    coords[:, 1] = (uniq // grid[0]) % grid[1]
    coords[:, 0] = uniq // (grid[0] * grid[1])
    return voxels, coords, num_points, mean, grid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with .pcd files")
    ap.add_argument("--output", required=True, help="folder to write results to")
    ap.add_argument("--pc-range", type=float, nargs=6,
                    default=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                    metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                    help="detection range in metres (default: CenterPoint nuScenes range)")
    ap.add_argument("--rotate-z", type=float, default=0.0,
                    help="rotate the cloud about the vertical axis by this many degrees "
                         "(90 turns x-forward data into nuScenes axes, where y is forward)")
    ap.add_argument("--z-shift", type=float, default=0.0,
                    help="add this to every z value, in metres (e.g. -0.24 moves the ground "
                         "from -1.6 m to nuScenes' -1.84 m)")
    ap.add_argument("--min-range", type=float, default=1.0,
                    help="drop points closer than this to the sensor, in metres")
    ap.add_argument("--intensity-mode", choices=["nuscenes", "unit", "tanh"], default="nuscenes")
    ap.add_argument("--intensity-max", type=float, default=1300.0,
                    help="raw intensity treated as the top of the scale")
    ap.add_argument("--time-channel", action="store_true",
                    help="add a 5th column of zeros (nuScenes time lag) for 5-feature models")
    ap.add_argument("--format", choices=["bin", "npy"], default="bin",
                    help="bin: KITTI / MMDetection3D layout; npy: OpenPCDet custom dataset layout")
    ap.add_argument("--voxels", action="store_true", help="also save 3D voxel tensors (.npz)")
    ap.add_argument("--voxel-size", type=float, nargs=3, default=[0.1, 0.1, 0.2], metavar=("DX", "DY", "DZ"))
    ap.add_argument("--max-points", type=int, default=10, help="max points kept per voxel")
    ap.add_argument("--max-voxels", type=int, default=90000, help="max non-empty voxels per frame")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input, "*.pcd")))
    if not files:
        raise SystemExit(f"no .pcd files found in {args.input}")

    # the network downsamples the x-y grid by 8, so the grid must divide evenly
    for i, name in ((0, "x"), (1, "y")):
        cells = (args.pc_range[i + 3] - args.pc_range[i]) / args.voxel_size[i]
        if abs(cells - round(cells)) > 1e-6 or round(cells) % 8:
            print(f"WARNING: {name} range / voxel size = {cells:g} cells, which is not a multiple of 8")

    points_dir = os.path.join(args.output, "points")
    os.makedirs(points_dir, exist_ok=True)
    if args.voxels:
        voxels_dir = os.path.join(args.output, "voxels")
        os.makedirs(voxels_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    totals, voxel_counts, grid = {}, [], None
    for i, path in enumerate(files):
        name = os.path.splitext(os.path.basename(path))[0]
        pts, stats = clean_points(read_pcd(path), args.pc_range, args.min_range,
                                  args.intensity_mode, args.intensity_max, args.time_channel,
                                  args.rotate_z, args.z_shift)
        if args.format == "bin":
            pts.tofile(os.path.join(points_dir, name + ".bin"))
        else:
            np.save(os.path.join(points_dir, name + ".npy"), pts)
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v

        if args.voxels:
            voxels, coords, num_points, mean, grid = voxelize(
                pts, args.pc_range, args.voxel_size, args.max_points, args.max_voxels, rng)
            np.savez_compressed(os.path.join(voxels_dir, name + ".npz"), voxels=voxels,
                                coords=coords, num_points=num_points, mean=mean)
            voxel_counts.append(len(coords))

        if (i + 1) % 50 == 0 or i + 1 == len(files):
            print(f"[{i + 1}/{len(files)}] {name}: kept {stats['kept']} of {stats['raw']} points")

    n = len(files)
    columns = "x, y, z, intensity" + (", time_lag (0)" if args.time_channel else "")
    summary = {
        "frames": n,
        "pc_range": args.pc_range,
        "rotate_z_deg": args.rotate_z,
        "z_shift": args.z_shift,
        "min_range": args.min_range,
        "intensity_mode": args.intensity_mode,
        "intensity_max": args.intensity_max,
        "point_format": f"float32 (N, {5 if args.time_channel else 4}): {columns}",
        "file_format": args.format,
        "mean_points_per_frame": {k: round(v / n, 1) for k, v in totals.items()},
    }
    if args.voxels:
        summary.update({
            "voxel_size": args.voxel_size,
            "grid_size_xyz": [int(g) for g in grid],
            "max_points_per_voxel": args.max_points,
            "max_voxels": args.max_voxels,
            "voxels_per_frame": {"min": int(min(voxel_counts)),
                                 "mean": round(float(np.mean(voxel_counts)), 1),
                                 "max": int(max(voxel_counts))},
        })
    with open(os.path.join(args.output, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
