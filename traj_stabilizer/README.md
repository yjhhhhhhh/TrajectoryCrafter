# `traj_stabilizer` —— 基于 StabiGS 的独立视频相机轨迹去抖工具箱（直连 TrajectoryCrafter）

本目录是一个**完全独立、零侵入**的模块（未修改原 `TrajectoryCrafter` 或 `stabigs_unofficial` 中的任何文件），专门用于：

> **输入原始抖动视频（或已有 COLMAP 重建） → 提取相机位姿 → 使用 StabiGS 轨迹去抖算法平滑相机路径 → 直接导出可供 `TrajectoryCrafter` 使用的去抖相机轨迹包与防抖运行脚本。**

无需安装 `gsplat`、无需训练 3DGS、无需 Grounded-SAM-2 / ProPainter。

---

## 目录结构

```text
traj_stabilizer/
├── README.md                              # 本说明文档
├── requirements.txt                       # 轻量依赖（无需 gsplat）
├── stabilize_trajectory.py                # 核心入口：原视频 / 图像目录 / COLMAP -> 去抖相机轨迹包
├── run_trajectorycrafter_stabilize.py     # 零侵入对接脚本：不改原仓库，直接加载去抖轨迹跑 TrajectoryCrafter
├── configs/
│   ├── pspline_auto_segments.yaml         # 推荐默认：平移+朝向独立静止检测 + 分段 P-Spline + 测地旋转锚点
│   ├── pspline_global.yaml                # 全局 P-Spline（20/20 控制点 + 二阶差分平滑）
│   ├── bspline_lowdim.yaml                # 低维三次 B-Spline（8/12 控制点，强去高频抖动）
│   └── frame_smooth.yaml                  # 纯几何逐帧 StabiGS 优化（L_smooth + L_prox + SO(3) 拉普拉斯）
├── core/
│   ├── video.py                           # ffmpeg / OpenCV 抽帧
│   ├── colmap_runner.py                   # COLMAP / GLOMAP 自动位姿估计
│   ├── colmap_io.py                       # COLMAP cameras/images/points3D 解析与稀疏深度读取
│   ├── rot6d.py / se3.py                  # 连续 6D 旋转、SE(3) 变换与 SO(3) 李群 log/exp
│   ├── motion_segmentation.py             # 平移与旋转解耦的自动静止/运动状态检测
│   ├── spline_trajectory.py               # B-Spline / P-Spline / 自动分段 / 测地锚点去抖核心
│   ├── frame_optimizer.py                 # 纯几何逐帧平滑优化器
│   └── exporter.py                        # TrajectoryCrafter 轨迹导出器 + DepthCrafter 稀疏尺度对齐
└── tests/
    └── test_pipeline_synthetic.py         # 合成抖动轨迹端到端单元测试
```

---

## 依赖准备

在已有的 `trajcrafter` Conda 环境中，只需要确认有 `colmap`（以及可选的 `ffmpeg`、`matplotlib`）：

```bash
conda activate trajcrafter
pip install matplotlib PyYAML
# 若服务器还没有 COLMAP / ffmpeg：
conda install -c conda-forge colmap ffmpeg -y
```

---

## 第 1 步：从原视频生成去抖相机轨迹

### 方式 A：直接输入原始抖动视频（一键抽帧 → COLMAP → 去抖 → 导出）

```bash
python traj_stabilizer/stabilize_trajectory.py \
    --video /Data/yanjiahui/datasets/TrajectoryCrafter/videos/shaky.mp4 \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter/my_video_traj \
    --config traj_stabilizer/configs/pspline_auto_segments.yaml \
    --sfm_backend auto \
    --device cpu
```

- `--sfm_backend` 支持 `auto`（有 `glomap` 自动用 `glomap`，否则用标准 `colmap mapper`）、`colmap`、`glomap`、`colmap-global`。
- 切换去抖风格只需换 `--config`：
  - `configs/pspline_auto_segments.yaml`（推荐：含静止段锁死 + 零加速度启停）
  - `configs/pspline_global.yaml`（全程连续运镜）
  - `configs/bspline_lowdim.yaml`（高频剧烈抖动强平滑）
  - `configs/frame_smooth.yaml`（原版 StabiGS 逐帧速度/加速度平滑 + SO(3) 拉普拉斯）

### 方式 B：如果你已经有 COLMAP `sparse/0`（跳过 SfM，几秒算完）

```bash
python traj_stabilizer/stabilize_trajectory.py \
    --sparse /path/to/colmap/sparse/0 \
    --image_dir /path/to/images \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter/my_video_traj \
    --config traj_stabilizer/configs/pspline_auto_segments.yaml \
    --device cpu
```

### 输出文件说明（生成在 `--out_dir` 下）

| 文件 | 用途 |
| :--- | :--- |
| **`trajectorycrafter_poses.pt`** | **核心导出包（推荐直接给 TrajectoryCrafter 用）**：含 `pose_s`（`w2c_src`）、`pose_t`（6-DoF `w2c_stable`）、`pose_t_rot_only`（纯旋转兜底版）、缩放好的内参 `K`、`K_orig`、对齐帧名 `image_names` 与 COLMAP 稀疏深度观测 `sparse_obs` |
| `stable_poses.json` | 兼容 StabiGS 的 `stabigs_trajectory_v1` 格式 JSON |
| `traj_approx.txt` | 近似 3 行 `(theta / phi / r)` 文本，可直接传给未改动的原版 `inference.py --camera traj --traj_txt`（注：原生 3 行 txt 无法表达滚转角 Roll 和 x/y 平移，完整防抖请用 `.pt`） |
| `metrics.json` | 定量去抖指标（平移/旋转加速度下降比例、最大偏移角等） |
| `trajectory_diagnostics.png` | 去抖前后相机位置、步长、角速度对比图 |

---

## 第 2 步：直接运用于 TrajectoryCrafter 生成防抖视频（零修改原仓库）

### 快速预检（先用 `--render_only` 几秒钟看点云投影 `render.mp4`，不跑扩散）

```bash
CKPT_DIR=/Data/yanjiahui/datasets/TrajectoryCrafter/checkpoints

CUDA_VISIBLE_DEVICES=0 python traj_stabilizer/run_trajectorycrafter_stabilize.py \
    --traj_pt /Data/yanjiahui/results/TrajectoryCrafter/my_video_traj/trajectorycrafter_poses.pt \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter \
    --stab_type 6dof \
    --render_only \
    --unet_path "${CKPT_DIR}/DepthCrafter" \
    --pre_train_path "${CKPT_DIR}/stable-video-diffusion-img2vid-xt"
```

### 完整防抖生成（自动适配 24GB 显存 + 横竖屏 + 长视频 49 帧滑窗拼接）

```bash
CKPT_DIR=/Data/yanjiahui/datasets/TrajectoryCrafter/checkpoints

CUDA_VISIBLE_DEVICES=0 python traj_stabilizer/run_trajectorycrafter_stabilize.py \
    --traj_pt /Data/yanjiahui/results/TrajectoryCrafter/my_video_traj/trajectorycrafter_poses.pt \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter \
    --stab_type 6dof \
    --start_frame 0 \
    --num_frames 49 \
    --low_gpu_memory_mode True \
    --cpu_offload sequential \
    --model_name "${CKPT_DIR}/CogVideoX-Fun-V1.1-5b-InP" \
    --transformer_path "${CKPT_DIR}/TrajectoryCrafter" \
    --unet_path "${CKPT_DIR}/DepthCrafter" \
    --pre_train_path "${CKPT_DIR}/stable-video-diffusion-img2vid-xt" \
    --blip_path "${CKPT_DIR}/blip2-opt-2.7b"
```

- 想处理**超过 49 帧的整段长视频**：去掉 `--num_frames 49`（或设成总帧数），脚本会自动按 49 帧滑动窗口（默认重叠 `--chunk_overlap 9` 帧）分段接力生成并做线性羽化融合。
- 如果某段视频稀疏 3D 点较少、6-DoF 深度对齐效果不理想：只需把 `--stab_type 6dof` 改成 `--stab_type rotation_only` 即可无缝切换纯旋转防抖。
- 脚本内置了安全封装，即便原仓库 `models/pipeline_trajectorycrafter.py` 未修复 `meta tensor` bug，在 `--low_gpu_memory_mode True` 下也能直接正常跑通。

---

## 自检测试

```bash
python traj_stabilizer/tests/test_pipeline_synthetic.py
```
