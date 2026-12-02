#!/usr/bin/env python3
"""
Draw the CenterPoint detections for one frame on top of its point cloud (bird's-eye view).

Example:
    python visualize_detections.py --frame 000100
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# nuScenes classes folded into five groups (colour-blind-safe palette, every box also labelled)
GROUPS = {
    "car": ("car", "#2a78d6"),
    "truck": ("large vehicle", "#eb6834"), "bus": ("large vehicle", "#eb6834"),
    "trailer": ("large vehicle", "#eb6834"), "construction_vehicle": ("large vehicle", "#eb6834"),
    "pedestrian": ("pedestrian", "#1baf7a"),
    "bicycle": ("two-wheeler", "#6250d6"), "motorcycle": ("two-wheeler", "#6250d6"),
    "barrier": ("barrier / cone", "#eda100"), "traffic_cone": ("barrier / cone", "#eda100"),
}
SHORT = {"car": "car", "truck": "truck", "bus": "bus", "trailer": "trailer",
         "construction_vehicle": "constr.", "pedestrian": "ped", "bicycle": "bike",
         "motorcycle": "moto", "barrier": "barrier", "traffic_cone": "cone"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"


def box_corners(o):
    """Four corners of the box seen from above."""
    c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
    hx, hy = o["dx"] / 2, o["dy"] / 2
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy], [hx, hy]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + [o["x"], o["y"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="processed_centerpoint/points")
    ap.add_argument("--results", default="results")
    ap.add_argument("--frame", default="000000")
    ap.add_argument("--range", type=float, default=51.2, help="half-width of the view in metres")
    ap.add_argument("--cols", type=int, default=5, help="values per point in the .bin files")
    args = ap.parse_args()

    pts = np.fromfile(os.path.join(args.points, args.frame + ".bin"), dtype=np.float32)
    pts = pts.reshape(-1, args.cols)
    with open(os.path.join(args.results, args.frame + ".json")) as fh:
        det = json.load(fh)
    objects = det["objects"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    fig, ax = plt.subplots(figsize=(11, 10.5), dpi=110)
    ax.scatter(pts[:, 0], pts[:, 1], s=0.5, c="#c4c9d1", lw=0, rasterized=True)

    used = {}
    for o in objects:
        group, colour = GROUPS.get(o["class"], ("other", "#6b7280"))
        used[group] = colour
        xy = box_corners(o)
        ax.plot(xy[:, 0], xy[:, 1], color="white", lw=3.6, solid_joinstyle="round")   # surface ring
        ax.plot(xy[:, 0], xy[:, 1], color=colour, lw=1.8, solid_joinstyle="round")
        head = (xy[0] + xy[3]) / 2                                                       # front edge
        ax.plot([o["x"], head[0]], [o["y"], head[1]], color=colour, lw=1.4)
        ax.text(xy[:4, 0].max() + 0.3, xy[:4, 1].max() + 0.3,
                f'{SHORT.get(o["class"], o["class"])} {o["score"]:.2f}', fontsize=7.5, color=INK,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))

    ax.plot([0], [0], marker="o", ms=6, color=INK)
    ax.set_xlim(-args.range, args.range)
    ax.set_ylim(-args.range, args.range)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f'CenterPoint detections, frame {args.frame}: {len(objects)} objects '
                 f'(score >= {det["score_threshold"]:.2f})')
    if used:
        handles = [Line2D([], [], color=c, lw=2.2, label=g) for g, c in used.items()]
        ax.legend(handles=handles, loc="upper left", frameon=False, ncol=len(handles),
                  bbox_to_anchor=(0, 1.0))
    out = f"detections_{args.frame}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
