# scene_manip 三维重建

最终交付位于 `final/`。下方给出基础重建和最终深度细化的复现命令。

输出区间为 `[240, 270)` 秒。每隔 3 个原始 30 fps 帧重建一次，包含帧号 7200、7203、…、8097，共 300 个时刻，对应 30 秒、10 fps 的输出。所有坐标单位均为米。

| 文件 | 内容 |
|---|---|
| `pointclouds/007200.ply` 等 | 二进制小端 PLY，字段按 `x y z red green blue` 排列。位置为 float32，颜色为 uint8。 |
| `poses.json` | 每个时刻五台设备的左相机到房间坐标系的 4×4 矩阵，以及十路原始捕获时间戳。 |
| `reconstruction.mp4` | 30 秒三维点云渲染，左侧为房间和人物，右侧为头戴相机近景。 |
| `reconstruction.rrd` | 同一段重建的交互录制，包含可旋转的点云、五台相机光轴、头戴轨迹和两路原图。 |
| `说明.pdf` | 方法、数据检查、定量结果和已知缺口，2 页。 |
| `validation.json` | 导出完整性检查、时间同步、头戴轨迹和几何统计。 |
| `fixed_calibration.json`、`pointcloud_stats.json` | 固定设备注册、留出样本检查、地板拟合、逐帧点数。 |

## 第 2 项全身与双手追踪

第 2 项成果在 `final/task2/`，包含逐帧骨架、点云叠加视频、说明和验证记录。复现命令见 [追踪 README](tracking/README.md)。

## 从原始数据复现

在此目录用 Python 3.12 运行。命令默认相邻目录中的 `../scene_manip` 为输入。工作缓存约需 4 GB，输出约需 2 GB。可根据可用内存和 CPU 核数调整 `--jobs`。输入为原始 MCAP 和各设备的出厂标定，预览 MP4 可用于人工对照。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p work reproduced
python extract.py ../scene_manip work --jobs 5
python poses.py ../scene_manip work reproduced --jobs 7
python dense.py ../scene_manip work --jobs 7
python export.py work reproduced --jobs 6
python verify.py reproduced --cache work --dataset ../scene_manip
```

`work` 保存 JPEG、特征和双目点候选。重跑同一数据可复用缓存，改变数据或参数后用新工作目录。PyAV 使用安装包提供的 FFmpeg 库进行 H.264 解码和 libx264 编码。可用 MeshLab、CloudCompare 或 Open3D 查看单帧 PLY。

## 最终版手部细化

在基础重建的同一坐标系下，保持已验证的灰度双目观测，以 3×3 和 7×7 两种彩色 SGBM 匹配共同支持的深度填补一部分缺口，再用 C-Fast-FoundationStereo 双向视差一致的深度补充其余缺口。神经网络只处理头戴左右图中同一块工作区，裁剪不改变视差单位。固定设备点和位姿沿用基础重建。

用原始帧 7200、7500、7800、8097 比较基础、彩色补点、模型补点和组合补点。模型通过核对的 SHA-256 为 `2c79bbb274dc0aef687a8732b987077e9e3aa26ff9dd653141cda48c57dad5d3`。权重与运行时单独安装。 [NVIDIA ONNX 权重](https://huggingface.co/nvidia/c-fast-foundationstereo/tree/main/onnx) · [Fast-FoundationStereo 代码和论文](https://github.com/NVlabs/Fast-FoundationStereo)

以下命令使用基础复现产生的 `work/` 和 `reproduced/`。

```bash
python -m pip install onnxruntime==1.32.0
curl -fL -o ffs.onnx https://huggingface.co/nvidia/c-fast-foundationstereo/resolve/main/onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx
printf '%s\n' '2c79bbb274dc0aef687a8732b987077e9e3aa26ff9dd653141cda48c57dad5d3  ffs.onnx' | sha256sum -c
python refine_depth.py audit ../scene_manip work reproduced work/hand_audit --model ffs.onnx
python refine_depth.py refine ../scene_manip work reproduced work/refined --method combined_consensus --model ffs.onnx --jobs 1
mkdir -p final
cp reproduced/poses.json reproduced/fixed_calibration.json final/
python export.py work/refined final --jobs 6
python verify.py final --cache work/refined --dataset ../scene_manip
python -m pip install rerun-sdk==0.47.0
python export_rerun.py final --cache work
rerun rrd verify final/reconstruction.rrd
```

有 CUDA 12 和 cuDNN 9 的计算环境可在独立虚拟环境中使用 `onnxruntime-gpu==1.23.2` 替换 CPU 版，并为 `refine_depth.py` 加上 `--provider cuda --jobs 1`。本次完整结果用 RTX 3060 的 CUDA 后端生成。

## 交互查看

在 Rerun Viewer 中打开 `reconstruction.rrd`。默认使用捕获秒数时间轴，也可以切换到原始帧号或纳秒捕获时间。左侧可旋转和缩放点云，右侧显示头戴和正面固定相机的左目原图。静态背景只存一次，各帧记录活动区域的点。

安装可选的 Rerun SDK 后，可以从上述复现目录重新导出。省略 `--cache` 可仅根据 PLY 和位姿生成三维录制。

```bash
python -m pip install rerun-sdk==0.47.0
python export_rerun.py reproduced --cache work
rerun rrd verify reproduced/reconstruction.rrd
rerun reproduced/reconstruction.rrd
```

控制台及格式说明见 [Rerun RRD 文档](https://rerun.com/docs/data-model/rrd-format)。本地 Git 跟踪代码、依赖和说明。原始数据、缓存及重建输出由 `.gitignore` 排除。

## 坐标与时间

- 房间坐标原点在固定设备 `AZEG9610014` 的左相机光心，轴方向为该设备 OpenCV 光学坐标的右、下、前。矩阵用列向量，`p_room = T_room_from_cam @ [x, y, z, 1]`。全部设备都以 YAML 中 `cam_0` 和 MCAP 的 `/camera/left` 为参考。
- `frame_index` 从头戴左相机第一帧起以 0 计数。 `time_s` 为帧号除以 30 的名义时间。 `timestamp_ns` 是该头戴左相机实际捕获时刻， `capture_ns` 保存各相机各自的纳秒时间戳。IMU 用于独立核对地板法向和头戴旋转增量。位姿和点云由图像估计。
- 固定场景来自四台设备的早期空场 stereo 帧，桌面和人物活动区域每帧使用该时刻的图像更新。头戴视图贡献近距离点，固定机位提供人体的其他视角。穿过玻璃的纹理、纯白表面、反光、运动模糊和遮挡会造成孔洞、重影或少量漂浮点。

## 查阅资料与实现依赖

实际调用的开源组件

- 按捕获时间读取 MCAP 和解码 Protobuf 视频消息。 [Foxglove MCAP Python](https://github.com/foxglove/mcap/tree/main/python) · [MCAP Reader API](https://mcap.dev/docs/python/mcap-apidoc/mcap.reader) · [CompressedVideo 规范](https://docs.foxglove.dev/docs/sdk/schemas/compressed-video)
- 解码 Annex B H.264、保留帧关联并编码渲染。 [PyAV](https://github.com/PyAV-Org/PyAV)
- 鱼眼去畸变、重映射、SIFT、PnP、稠密双目及 WLS 视差约束。 [OpenCV 鱼眼模型](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html) · [StereoSGBM 源码](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/src/stereosgbm.cpp) · [视差滤波源码](https://github.com/opencv/opencv_contrib/blob/4.x/modules/ximgproc/src/disparity_filters.cpp)
- 稀疏非线性最小二乘和 SO(3) 插值。 [SciPy](https://github.com/scipy/scipy)

用于算法选择的资料

| 环节 | 参考和本任务中的取舍 |
|---|---|
| 鱼眼标定 | [Kannala–Brandt](https://pubmed.ncbi.nlm.nih.gov/16886867/) 解释了以入射角多项式建模的做法，与出厂 YAML 的 KB 参数一致。 |
| 特征与相机位姿 | [Lowe 的 SIFT](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) · [EPnP](https://doi.org/10.1007/s11263-008-0152-6)。宽基线匹配以静态场景为主，先用 PnP 建图，再联合优化四台固定设备和共享点。 |
| 固定双目与多相机结构 | [COLMAP rig 文档](https://colmap.github.io/rigs.html) · [Stereo DSO](https://arxiv.org/abs/1708.07878) · [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)。保留每台双目的内部刚性约束和米制基线，头戴位姿同时使用房间锚点和逐帧双目里程计。 |
| 双目深度 | [Hirschmüller SGM](https://pubmed.ncbi.nlm.nih.gov/18084062/) · [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) · [IGEV-Stereo](https://arxiv.org/abs/2303.06615) · [FoundationStereo](https://github.com/NVlabs/FoundationStereo)。基础版使用 SGBM、左右一致性和受限 WLS，最终版结合了经过双向检查的模型视差。 |
| 惯性核对 | [Kalibr YAML 文档](https://github.com/ethz-asl/kalibr/wiki/yaml-formats)。按出厂的相机与 IMU 旋转和时间偏移进行对照。 |
| 点云融合 | [Curless–Levoy 体融合](https://graphics.stanford.edu/papers/volrange/) · [Open3D](https://github.com/isl-org/Open3D)。房间点做体素聚合，动态点按单时刻合并，避免跨时刻积累人体与工具运动。 |
