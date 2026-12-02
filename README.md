# LiDAR object detection with CenterPoint (Windows + VS Code)

This project takes the raw `.pcd` LiDAR frames, preprocesses them for CenterPoint,
runs a pretrained CenterPoint model on them, and plots the detected objects.

```
lidar/*.pcd  ->  preprocess_centerpoint.py  ->  processed_centerpoint/points/*.bin
                                                         |
                                     run_centerpoint.py  v   (pretrained on nuScenes)
                                                   results/*.json + summary.csv
                                                         |
                                 visualize_detections.py v
                                                 detections_<frame>.png
```

## What you need

- Windows 10 or 11 with an **NVIDIA GPU** and an up-to-date NVIDIA driver
  (run `nvidia-smi` in a terminal; the driver must support CUDA 11.8 or newer).
- **Python 3.10** (64-bit) from python.org. Other versions will not match the prebuilt packages.
  You can keep your other Python versions; this project uses its own `.venv`.
- VS Code with the **Python** extension (Microsoft).
- About 6 GB of free disk space (PyTorch alone is about 2.5 GB).

> **RTX 50-series cards (5060, 5070, 5080, 5090) do not work with this setup**, because
> PyTorch 2.1 / CUDA 11.8 has no support for them. Tell me if you have one and I'll adjust it.

## Folder layout

Put the project somewhere **without spaces and outside OneDrive**, for example `C:\lidar-centerpoint`.
OneDrive syncing and spaces in the path both cause problems with the 3D libraries.

```
C:\lidar-centerpoint\
├── lidar\                        <- copy your 236 .pcd files here
├── .vscode\                      run buttons and interpreter setting
├── setup_windows.ps1             installs everything into .venv
├── check_setup.py                checks the installation
├── preprocess_centerpoint.py     step 1: preprocessing
├── visualize_centerpoint.py      plot of one preprocessed frame
├── run_centerpoint.py            step 2: CenterPoint detection
└── visualize_detections.py       step 3: plot of the detections
```

## Step 1 - Open the folder in VS Code

File > Open Folder > `C:\lidar-centerpoint`. Open a terminal with Terminal > New Terminal.

## Step 2 - Install (once, 10-20 minutes)

```
powershell -ExecutionPolicy Bypass -File setup_windows.ps1
```

It creates `.venv`, installs PyTorch with CUDA, mmcv, mmdet and mmdet3d, then runs
`check_setup.py`. The last lines should all say `OK` and end with `All good`.

Then press `Ctrl+Shift+P` > **Python: Select Interpreter** > choose `.venv\Scripts\python.exe`,
close the terminal and open a new one. The prompt should start with `(.venv)`.

## Step 3 - Preprocess the data

```
python preprocess_centerpoint.py --input lidar --output processed_centerpoint --time-channel --z-shift -0.24
```

What it does to every frame:

| Step | Method | Setting |
|---|---|---|
| 1 | read the `.pcd` file | x, y, z, intensity |
| 2 | height shift | -0.24 m, so the ground sits at about -1.84 m like nuScenes |
| 3 | invalid point removal | drop NaN / empty returns |
| 4 | near point removal | closer than 1 m |
| 5 | region-of-interest crop | x, y from -51.2 to 51.2 m; z from -5 to 3 m |
| 6 | intensity scaling | clip at 1300, rescale to 0-255 (nuScenes scale) |
| 7 | time channel | 5th column = 0 (time lag of this frame) |

Output: `processed_centerpoint/points/000000.bin ... 000235.bin`, float32, N x 5
(x, y, z, intensity, time), plus `summary.json` with the settings. This is the
input format CenterPoint (nuScenes) expects. It takes under a minute.

To look at one frame:

```
python visualize_centerpoint.py --frame 000000
```

## Step 4 - Run CenterPoint

```
python run_centerpoint.py --points processed_centerpoint/points --out results
```

The first run downloads the pretrained weights automatically (an internet connection is needed once).

- The model is **CenterPoint-Pillar** (0.2 m pillars) trained on nuScenes.
  `--model voxel` uses CenterPoint-Voxel (0.1 m voxels), which is more accurate but heavier.
- nuScenes models were trained on 10 LiDAR sweeps stacked together. Your sensor does not move,
  so the script stacks the current frame with the 9 previous ones in the same way
  (`--sweeps 10 --frame-dt 0.1`). `--frame-dt` is the time between frames: 0.1 s for a 10 Hz
  sensor. Change it if your sensor runs at a different rate, or use `--sweeps 1` for single frames.
- Only detections with a score of at least 0.3 are kept (`--score-thr`).
- To test quickly on a few frames first: `--limit 10`.

Output in `results\`:

- `000000.json ...` one file per frame, every object with its class, score, centre
  (x, y, z of the bottom face), size (dx, dy, dz), heading `yaw` in radians and speed (vx, vy)
- `summary.csv` number of objects of each class per frame (opens in Excel)

The 10 classes are: car, truck, construction_vehicle, bus, trailer, barrier,
motorcycle, bicycle, pedestrian, traffic_cone.

## Step 5 - Plot the detections

```
python visualize_detections.py --frame 000100
```

Saves `detections_000100.png` with the points from above and a labelled box for every object.

## One-click runs in VS Code

Open the **Run and Debug** panel (`Ctrl+Shift+D`), pick a step from the list at the top
(1. Check setup ... 5. Plot detections) and press the green play button.

## What to expect

The model was trained on nuScenes, recorded with a 32-beam sensor on a car in Boston and
Singapore. Your data comes from a 128-beam sensor in a fixed position, so results will not be
as good as on nuScenes: expect missed objects and some false detections. Things to try:

- `--rotate-z 90` in the preprocessing (nuScenes uses y as the forward axis)
- a lower `--score-thr`, such as 0.2
- `--sweeps 1` or `--sweeps 5`
- `--model voxel`

For reliable results you need to label some of your own frames with 3D boxes and fine-tune
the model on them.

## Troubleshooting

**`py -3.10` not found** - install Python 3.10 (64-bit) from python.org, then run the setup again.

**`torch + GPU: FAIL ... CUDA is not available`** - the NVIDIA driver is missing or too old.
Update it from nvidia.com, restart, and check with `nvidia-smi`.

**mmcv: "no matching distribution" / setup stops at step 5** - Python is not 3.10 or torch is not
2.1.0+cu118. Delete the `.venv` folder and run the setup again.

**`FAIL mmcv: ... Voxelization`** - the CPU-only mmcv got installed. Run:
`.venv\Scripts\python -m pip uninstall -y mmcv mmcv-lite` and run the setup again.

**`CUDA error: no kernel image is available`** - your GPU is newer than CUDA 11.8 supports
(RTX 50-series). This setup cannot run on it.

**`CUDA out of memory`** - use `--sweeps 5` or `--sweeps 1`.

**`...does not hold 5 values per point`** - the preprocessing was run without `--time-channel`.

**Weights download fails** - download the `.pth` file from the link printed at the start of
`run_centerpoint.py` in your browser, put it in the project folder, and add
`--weights <file name>.pth`.
