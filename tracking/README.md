# 第 2 项复现

使用第 1 项已导出的 `final/poses.json`、`final/pointclouds/`、`final/pointcloud_stats.json` 和原始 `../scene_manip`。从 3D 仓库根目录执行。环境为 Python 3.12，Ubuntu 24.04 的 MediaPipe 轮子需要 `libgles2`。追踪与导出可以全程使用 CPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tracking/requirements.txt
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p work/models
curl -fL 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task' -o work/models/pose.task
curl -fL 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -o work/models/hand.task
python extract.py ../scene_manip work/images --jobs 5
python -m tracking.detect ../scene_manip work/images work/models work/landmarks --jobs 6
python -m tracking.solve ../scene_manip final work/landmarks final/task2
python -m tracking.render final final/task2 --jobs 6
python -m tracking.validate ../scene_manip final work/landmarks final/task2
```

`pose.task` 的 SHA-256 为 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`。`hand.task` 的 SHA-256 为 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`。标定和轨迹使用第 1 项的世界坐标。[MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) · [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)

`tracking.json` 保存逐帧 21 个身体点和每手 21 个关节。`body_edges` 和 `hand_edges` 是从 0 开始的连接索引。`xyz_m`、`source`、`supporting_images` 和 `reprojection_px` 按关节名称表同序排列。重投影误差取时间平滑前使用的图像内点的中位数，缺少该值记为 `null`。留出相机复核见 `tracking_validation.json`。把工作目录用于缓存，修改检测参数后选用新目录。
