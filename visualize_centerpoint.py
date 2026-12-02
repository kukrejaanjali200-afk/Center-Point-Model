import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser(description="Plot one frame preprocessed for CenterPoint.")
ap.add_argument("--input", default="lidar", help="folder with the original .pcd files")
ap.add_argument("--processed", default="processed_centerpoint", help="output folder of preprocess_centerpoint.py")
ap.add_argument("--frame", default="000000")
args = ap.parse_args()
frame = args.frame

# read the range and point layout that preprocess_centerpoint.py used
with open(os.path.join(args.processed, "summary.json")) as fh:
    summary = json.load(fh)
R = tuple(summary["pc_range"])
COLS = 5 if "(N, 5)" in summary["point_format"] else 4
VS = (0.1, 0.1, 0.2)                           # CenterPoint-Voxel cell size, for panel 4
GRID = (int(round((R[4] - R[1]) / VS[1])), int(round((R[3] - R[0]) / VS[0])))   # (ny, nx)

dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2")])
with open(os.path.join(args.input, frame + ".pcd"), "rb") as fh:
    while not fh.readline().startswith(b"DATA"):
        pass
    raw = np.frombuffer(fh.read(), dtype=dt)
raw = raw[np.isfinite(raw["x"])]
# apply the same rotation / height shift as the preprocessing, so raw and kept points line up
rx, ry, rz = raw["x"].astype(np.float64), raw["y"].astype(np.float64), raw["z"].astype(np.float64)
ang = np.radians(summary.get("rotate_z_deg", 0.0))
rx, ry = rx * np.cos(ang) - ry * np.sin(ang), rx * np.sin(ang) + ry * np.cos(ang)
rz = rz + summary.get("z_shift", 0.0)
p = np.fromfile(os.path.join(args.processed, "points", frame + ".bin"), dtype=np.float32).reshape(-1, COLS)
# voxel index (z, y, x) of every point, then the unique non-empty voxels
idx = np.floor((p[:, :3] - np.array(R[:3])) / np.array(VS)).astype(np.int64)
c = np.unique(idx[:, ::-1], axis=0)

blue = LinearSegmentedColormap.from_list("b", ["#b9d3ee", "#5b93cf", "#1f5fa8", "#0b2f5e"])
ink, muted, grid = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": muted,
    "xtick.color": muted, "ytick.color": muted, "axes.titlecolor": ink,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})
fig = plt.figure(figsize=(17, 15.5), dpi=110)
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62], hspace=0.28, wspace=0.14)
V = (-42, 42, -22, 38)


def style(a, xl="x (m)", yl="y (m)"):
    a.set_xlabel(xl)
    a.set_ylabel(yl)
    a.grid(color=grid, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def zoom(a):
    a.set_xlim(V[0], V[1])
    a.set_ylim(V[2], V[3])
    a.set_aspect("equal")
    style(a)


# 1. raw vs kept
a = fig.add_subplot(gs[0, 0])
a.scatter(rx, ry, s=0.4, c="#c4c9d1", lw=0, rasterized=True, label=f"removed ({len(raw) - len(p):,})")
a.scatter(p[:, 0], p[:, 1], s=0.4, c="#1f5fa8", lw=0, rasterized=True, label=f"kept ({len(p):,})")
a.add_patch(Rectangle((R[0], R[1]), R[3] - R[0], R[4] - R[1], fill=False, ec=ink, lw=1.2, ls="--"))
a.set_xlim(-160, 205)
a.set_ylim(-125, 135)
a.set_aspect("equal")
style(a)
a.set_title("1. Before and after: raw scan with the crop box (dashed)")
a.legend(loc="upper left", markerscale=14, frameon=False)

# 2. height
a = fig.add_subplot(gs[0, 1])
s = a.scatter(p[:, 0], p[:, 1], s=1.0, c=p[:, 2], cmap=blue, vmin=-1.8, vmax=3.0, lw=0, rasterized=True)
zoom(a)
a.set_title("2. Cleaned points from above, coloured by height (zoomed in)")
fig.colorbar(s, ax=a, label="z (m): light = ground, dark = high", shrink=0.85, pad=0.02).outline.set_visible(False)

# 3. intensity
a = fig.add_subplot(gs[1, 0])
o = np.argsort(p[:, 3])
s = a.scatter(p[o, 0], p[o, 1], s=1.0, c=p[o, 3], cmap=blue, vmin=0, vmax=255, lw=0, rasterized=True)
zoom(a)
a.set_title("3. Same view, coloured by intensity (nuScenes scale, 0 to 255)")
fig.colorbar(s, ax=a, label="intensity", shrink=0.85, pad=0.02).outline.set_visible(False)

# 4. voxels seen from above: number of occupied voxels in each x-y column
a = fig.add_subplot(gs[1, 1])
col = c[:, 1] * GRID[1] + c[:, 2]
u, k = np.unique(col, return_counts=True)
occ = np.full(GRID, np.nan)
occ[u // GRID[1], u % GRID[1]] = k
im = a.imshow(occ, origin="lower", extent=[R[0], R[3], R[1], R[4]], cmap=blue,
              norm=LogNorm(1, 40), interpolation="nearest")
zoom(a)
a.set_title(f"4. Voxel grid (0.1 x 0.1 x 0.2 m): {len(c):,} non-empty voxels")
cb = fig.colorbar(im, ax=a, label="occupied voxels stacked in the column", shrink=0.85, pad=0.02,
                  ticks=[1, 2, 5, 10, 20, 40])
cb.ax.set_yticklabels(["1", "2", "5", "10", "20", "40"])
cb.outline.set_visible(False)

# 5. side view
a = fig.add_subplot(gs[2, :])
m = (rx > R[0]) & (rx < R[3]) & (ry > R[1]) & (ry < R[4])
a.scatter(rx[m], rz[m], s=0.5, c="#c4c9d1", lw=0, rasterized=True, label=f"removed (above {R[5]:g} m)")
a.scatter(p[:, 0], p[:, 2], s=0.5, c="#1f5fa8", lw=0, rasterized=True, label="kept")
a.axhline(R[5], color=ink, lw=1.0, ls="--")
a.axhline(R[2], color=ink, lw=1.0, ls="--")
a.text(R[3] - 1, R[5] + 0.3, f"z max = {R[5]:g} m", ha="right", color=ink)
a.text(R[3] - 1, R[2] + 0.3, f"z min = {R[2]:g} m", ha="right", color=ink)
a.plot([0], [0], marker="o", ms=7, color=ink)
a.annotate("sensor", (0, 0), (2.5, 4.5), color=ink, bbox=dict(fc="white", ec="none", pad=1.5), arrowprops=dict(arrowstyle="-", color=ink, lw=0.9))
a.set_xlim(R[0], R[3])
a.set_ylim(R[2] - 0.6, 14)
style(a, "x (m)", "z (m)")
a.set_title(f"5. Side view: the height crop keeps everything between z = {R[2]:g} m and z = {R[5]:g} m")
a.legend(loc="upper left", markerscale=14, frameon=False, ncol=2)

fig.suptitle(f"LiDAR frame {frame} preprocessed for CenterPoint", x=0.125, y=0.925, ha="left",
             fontsize=15, fontweight="bold", color=ink)
out = f"centerpoint_frame_{frame}.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
