# TrajectoryCrafter 视频防抖与轨迹重定向运行指南

> **说明**：本项目直接加载预训练模型权重进行推理（无需从头训练），下面整理了在服务器上最常用的**一键防抖指令**、**分步运行指令**、**原版轨迹重定向指令**，以及各项**关键参数的详细说明与调参建议**。

---

## 一、常用运行指令速查

### 1. 一键全流程视频防抖（最推荐）

输入原始抖动视频，自动完成：`抽帧 → COLMAP 位姿估计 → StabiGS 轨迹去抖 → TrajectoryCrafter 完整视频生成 → 自动清理中间图片与分块缓存`。

```bash
cd ~/TrajectoryCrafter
conda activate trajcrafter

# 1）默认推荐：全局 P-Spline 6-DoF 防抖（完整长度、24GB 显存模式、自动防闪烁、结束后自动删中间图片）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4

# 2）先用前 49 帧快速试效果（推荐新视频先试）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --num-frames 49

# 3）几秒钟快速预览防抖投影 render.mp4（不跑 50 步扩散，用于检查轨迹和深度对齐是否正常）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --render-only

# 4）纯旋转防抖兜底（当 6-DoF 深度对齐不准或动态物体太多时使用）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --stab-type rotation_only

# 5）已有 COLMAP sparse/0 时直接复用（跳过抽帧和 COLMAP）
./traj_stabilizer/run_stabilize_server.sh \
    --sparse /path/to/colmap/sparse/0 \
    --image-dir /path/to/images

# 6）只生成去抖相机轨迹（不跑 TrajectoryCrafter）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --traj-only
```

---

### 2. 分步运行指令（需要精细调参时使用）

#### Step 1：单独生成去抖相机轨迹（CPU 即可运行）

```bash
python traj_stabilizer/stabilize_trajectory.py \
    --video /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter/my_exp/trajectory \
    --config traj_stabilizer/configs/pspline_global.yaml \
    --sfm_backend auto \
    --device cpu
```

#### Step 2：直接调用原生 `inference.py --mode stabilize` 生成完整防抖视频

```bash
CKPT_DIR=/Data/yanjiahui/datasets/TrajectoryCrafter/checkpoints

CUDA_VISIBLE_DEVICES=0 python inference.py \
    --mode stabilize \
    --traj_pt /Data/yanjiahui/results/TrajectoryCrafter/my_exp/trajectory/trajectorycrafter_poses.pt \
    --source_video /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter \
    --exp_name my_exp_video \
    --stab_type 6dof \
    --chunk_overlap 9 \
    --mask \
    --low_gpu_memory_mode True \
    --cpu_offload sequential \
    --diffusion_guidance_scale 3.0 \
    --diffusion_inference_steps 50 \
    --model_name "${CKPT_DIR}/CogVideoX-Fun-V1.1-5b-InP" \
    --transformer_path "${CKPT_DIR}/TrajectoryCrafter" \
    --unet_path "${CKPT_DIR}/DepthCrafter" \
    --pre_train_path "${CKPT_DIR}/stable-video-diffusion-img2vid-xt" \
    --blip_path "${CKPT_DIR}/blip2-opt-2.7b"
```

---

### 3. 原版 TrajectoryCrafter 新视角重定向指令（49 帧以内）

```bash
CKPT_DIR=/Data/yanjiahui/datasets/TrajectoryCrafter/checkpoints

CUDA_VISIBLE_DEVICES=0 python inference.py \
    --video_path ./test/videos/p7.mp4 \
    --stride 2 \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter \
    --radius_scale 1 \
    --camera target \
    --mode gradual \
    --mask \
    --target_pose 0 -30 0.3 0 0 \
    --low_gpu_memory_mode True \
    --cpu_offload sequential \
    --model_name "${CKPT_DIR}/CogVideoX-Fun-V1.1-5b-InP" \
    --transformer_path "${CKPT_DIR}/TrajectoryCrafter" \
    --unet_path "${CKPT_DIR}/DepthCrafter" \
    --pre_train_path "${CKPT_DIR}/stable-video-diffusion-img2vid-xt" \
    --blip_path "${CKPT_DIR}/blip2-opt-2.7b"
```

---

## 二、关键参数详细讲解

### A. 一键脚本 `run_stabilize_server.sh` 常用参数

| 参数 | 默认值 | 意义与使用建议 |
| :--- | :--- | :--- |
| `<video.mp4>` / `--video` | 必填（或用 `--sparse`） | 输入原始抖动视频路径 |
| `--sparse` & `--image-dir` | 空 | 已有 COLMAP `sparse/0` 和对应图片目录时传入，跳过耗时的抽帧与 COLMAP |
| `--config` | `configs/pspline_global.yaml` | 轨迹去抖算法配置文件（详见下文“四、去抖配置选择”） |
| `--stab-type` | `6dof` | 防抖自由度：`6dof`（旋转+平移全防抖，需深度尺度对齐）；`rotation_only`（纯旋转防抖，免深度尺度依赖，最稳妥的兜底选项） |
| `--sfm-backend` | `auto` | 位姿估计后端：`auto`（有 `glomap` 用 `glomap`，否则用 `colmap` 增量建图），也可显式指定 `colmap` / `glomap` / `colmap-global` |
| `--start-frame` | `0` | 从第几帧开始生成视频 |
| `--num-frames` | 全部帧 | 生成总帧数；不填则自动用 49 帧滑动窗口跑完整条视频 |
| `--stride` | `1` | 从视频抽帧的步长（如 `2` 表示隔一帧抽一帧；正常防抖建议保持 `1`） |
| `--fps` | 自动读取原片（无原片默认 `30`） | 输出视频帧率；传入原视频时会自动探测原 FPS 并合回原音轨 |
| `--cfg` | `3.0` | 透传给扩散模型的 `--diffusion_guidance_scale`（文本引导强度） |
| `--per-chunk-prompt` | 关闭 | 开启后每 49 帧窗口单独用 BLIP-2 重新描述（适合场景变化极大的长视频；单一场景建议保持关闭以防块间色调跳变） |
| `--no-color-match` | 关闭（即默认开启校准） | 关闭基于有效重投影区域的逐帧亮度/色彩防闪烁校准（一般不建议关闭） |
| `--traj-only` | 关闭 | 只跑完 Step 1 生成去抖轨迹包就停止 |
| `--render-only` | 关闭 | 跑完轨迹 + DepthCrafter + 点云重投影导出 `render.mp4` 后停止，不跑扩散 |
| `--keep-intermediate` | 关闭 | 保留抽帧图片目录 `sfm_work` 和临时 `chunks/` 缓存；默认会在最终视频输出完成后自动删除以节省硬盘 |
| `--gpu` | `0` | 指定使用的 GPU 编号（`CUDA_VISIBLE_DEVICES`） |
| `--out-name` | `时间戳_视频名` | 指定 `/Data/yanjiahui/results/TrajectoryCrafter/` 下的结果子文件夹名 |
| `--colmap-bin` | 自动探测 | 手动指定独立 `colmap` 所在的 `bin` 目录 |

---

### B. 轨迹去抖脚本 `stabilize_trajectory.py` 关键参数

| 参数 | 默认值 | 意义与使用建议 |
| :--- | :--- | :--- |
| `--method` | 跟随 YAML | 覆盖配置中的去抖算法：`spline`（B-Spline/P-Spline）或 `frame_smooth`（逐帧平滑 + $SO(3)$ 拉普拉斯） |
| `--camera_model` | `SIMPLE_RADIAL` | COLMAP 相机模型，普通手机/相机推荐 `SIMPLE_RADIAL` 并配合去畸变 |
| `--matcher` | `sequential` | COLMAP 特征匹配策略：视频强烈推荐 `sequential`（时序匹配快且稳）；极短视频可选 `exhaustive` |
| `--sequential_overlap` | `30` | 时序匹配向前向后搜索的重叠帧数；运动快或帧率高（如 60fps）可适当调大到 `40~60` |
| `--no_undistort` | 关闭 | 默认开启 `image_undistorter` 消除镜头畸变，保证重投影几何准确；仅当输入已去畸变时开启此项 |
| `--tc_width` / `--tc_height` | 自动（横 `1024×576` / 竖 `576×1024`） | 导出内参矩阵 `K` 缩放的目标分辨率 |
| `--device` | `cpu` | 轨迹拟合设备；纯几何样条优化很轻量，在 `cpu` 上只需几秒且不占显存 |

---

### C. 核心推理脚本 `inference.py` 关键参数

#### 1. 模式与防抖长视频参数

| 参数 | 默认值 | 意义与使用建议 |
| :--- | :--- | :--- |
| `--mode` | `gradual` | 运行模式：`stabilize`（完整视频防抖）、`gradual`（平滑过渡重定向）、`direct`（直切目标视角）、`bullet`（子弹时间）、`zoom`（希区柯克变焦） |
| `--traj_pt` | `None` | `stabilize_trajectory.py` 导出的 `trajectorycrafter_poses.pt`（含 `pose_s`、`pose_t`、内参 `K` 和稀疏深度点） |
| `--stable_traj_json` | `None` | 替代 `--traj_pt`，直接读取 `stable_poses.json`（若不含源轨迹需配合 `--colmap_sparse`） |
| `--source_video` | `None` | 原始视频路径，用于自动读取原片精确 FPS 并在结尾无损合回原音轨（生成 `gen_with_audio.mp4`） |
| `--chunk_overlap` | `9` | 长视频 49 帧滑窗的相邻块重叠帧数。建议取 **$4m+1$**（如 `9` 或 `13`），与 CogVideoX 3D VAE 的 4 倍时间压缩对齐 |
| `--proc_width` / `--proc_height` | 自动（横 `1024×576` / 竖 `576×1024`） | DepthCrafter 深度估计与点云投影的工作分辨率（必须为 64 的倍数） |
| `--sample_size` | 自动（横 `384 672` / 竖 `672 384`） | 扩散模型输出分辨率 `[高度, 宽度]`（必须为 16 的倍数）；不建议盲目调大，否则显存暴涨且易崩画质 |
| `--mask` | `False`（脚本已默认开启） | 开启后在点云重投影时清理深度断层处的“拉丝/飞点”伪影，**强烈建议开启** |
| `--no_fill_missing_frames` | `False` | 默认开启 COLMAP 漏注册帧自动 $SE(3)$ 测地插值补全，保证视频 1 帧不丢；开启此参数可禁用 |
| `--no_resume` | `False` | 默认开启分块断点续跑（每跑完一个 49 帧块会暂存 `chunks/chunk_*.pt`，意外中断后重跑自动跳过已完成块）；加此参数强制从头重算 |
| `--keep_chunks` | `False` | 完成后保留 `chunks/chunk_*.pt`；默认在最终视频写完后自动删除 |
| `--blend_dilate_px` | `4` | 高保真融合 `gen_blended.mp4` 中，对空洞掩码向外膨胀的像素宽度（盖住点云边缘小锯齿） |
| `--blend_feather_px` | `8` | 高保真融合 `gen_blended.mp4` 中，从空洞边缘向外高斯羽化过渡的像素宽度（消除接缝） |
| `--no_blend` | `False` | 禁用高保真掩码融合（默认会同时输出高分辨率贴回版 `gen_blended.mp4` / `viz_blended.mp4` 与纯扩散版 `gen.mp4` / `viz.mp4`） |

#### 2. 显存、深度与扩散生成核心参数

| 参数 | 默认值 | 意义与使用建议 |
| :--- | :--- | :--- |
| `--low_gpu_memory_mode` | `False`（24GB 必设 `True`） | 开启 `sequential_cpu_offload` 逐层卸载，是 **24GB 显存稳跑的必备开关**（代价是推理变慢） |
| `--cpu_offload` | `model`（24GB 建议 `sequential`） | DepthCrafter 阶段的卸载策略：`sequential`（最省显存） / `model`（模块级） / `none`（全驻 GPU） |
| `--diffusion_guidance_scale` | `stabilize` 默认 **`3.0`**，其余默认 `6.0` | CFG 文本引导强度。值越高越听从文字描述（易把暗调视频拉亮或过度重绘），纯防抖建议 **`2.5 ~ 3.5`** |
| `--diffusion_inference_steps` | `50` | 扩散去噪步数。**不影响显存**，只影响耗时与细节质量；想提速可降到 `30~40` |
| `--refine_prompt` | `stabilize` 默认 **`""`** | 附加在 BLIP-2 描述后的画质修饰后缀；防抖模式默认置空以保持原片真实曝光和色调 |
| `--prompt` | `None` | 手动指定提示词（传入后会跳过加载 BLIP-2，更省时间） |
| `--sampler_name` | `DDIM_Origin` | 扩散采样器，可选 `Euler`、`Euler A`、`DPM++`、`PNDM`、`DDIM_Cog`、`DDIM_Origin` |
| `--window_size` / `--overlap` | `110` / `25`（24GB 防抖自动压到 `≤64` / `≤16`） | DepthCrafter 处理长视频时的时间滑窗大小与重叠帧数；显存吃紧时可继续调小 |
| `--depth_inference_steps` | `5` | DepthCrafter 深度估计去噪步数，一般保持 `5` 即可 |
| `--seed` | `43` | 随机种子，保证实验可复现 |

#### 3. 5 个预训练模型路径参数

| 参数 | 对应模型 | 作用 |
| :--- | :--- | :--- |
| `--transformer_path` | `TrajectoryCrafter/TrajectoryCrafter` | 作者训练的核心双流 `CrossTransformer3D` 权重 |
| `--model_name` | `alibaba-pai/CogVideoX-Fun-V1.1-5b-InP` | 3D VAE、T5 文本编码器与采样调度器 |
| `--unet_path` | `tencent/DepthCrafter` | 视频深度估计 UNet 权重 |
| `--pre_train_path` | `stabilityai/stable-video-diffusion-img2vid-xt` | DepthCrafter 的 SVD 底座骨架 |
| `--blip_path` | `Salesforce/blip2-opt-2.7b` | 看图自动生成英文画面描述 |

---

## 三、4 套轨迹去抖配置文件怎么选？

配置文件位于 `traj_stabilizer/configs/`：

| 配置文件 | 原理特点 | 适用场景 |
| :--- | :--- | :--- |
| **`pspline_global.yaml`**（默认推荐） | 全局三次 P-Spline（12/12 控制点 + `0.5 / 2.0` 二阶差分平滑） | **最通用稳妥**，能有效压平走路颠簸与左右摇晃，且适合 30fps/60fps 缓慢转弯，不会误锁死猛甩 |
| `bspline_lowdim.yaml` | 低维三次 B-Spline（8 位置 / 12 旋转控制点） | **剧烈高频抖动**（强力低通滤波），但复杂多转弯长视频可能略微削峰 |
| `pspline_auto_segments.yaml` | 平移+旋转独立静止检测 + 分段 P-Spline + 测地旋转锚点 | 明确包含**长时间静止不动段落**（想把静止段完全锁死零漂移）的视频；⚠️ **60fps 视频需先把 YAML 中 `fps` 改为 `60.0` 并调低 `rotation_enter/exit_threshold_deg`**（如 `0.015 / 0.04`） |
| `frame_smooth.yaml` | 逐帧速度/加速度平滑 + $SO(3)$ 李群拉普拉斯后平滑 | 希望严格复现原版 StabiGS 纯几何逐帧平滑效果时使用 |

---

## 四、常见问题与快速调参排查

1. **输出视频偏亮、偏暗或跨块一闪一闪**：
   - 保持默认的色彩防闪烁校准（不要加 `--no-color-match`）、保持 `--cfg 3.0`（或降到 `2.5`）、同一场景保持关闭 `--per-chunk-prompt`。
2. **镜头转弯感觉生硬、像猛甩过去**：
   - 使用默认的 `pspline_global.yaml`，不要在未调阈值的情况下对 60fps 慢转弯视频直接套用 `pspline_auto_segments.yaml`；先检查 `trajectory/trajectory_diagnostics.png` 确认曲线平滑。
3. **重投影 `render.mp4` 画面变形、拉丝或视差怪异**：
   - 查看 `video_*/depth_alignment.json` 中的 `median_rel_depth_error`；若大于 `0.35` 或稀疏点太少，说明动态物体/弱纹理影响了 6-DoF 深度对齐，改用 `--stab-type rotation_only` 即可恢复稳定。
4. **24GB 显存报 CUDA OOM**：
   - 确认开启 `--low_gpu_memory_mode True --cpu_offload sequential`；若是长视频在 DepthCrafter 阶段 OOM，进一步调小 `--window_size 48 --overlap 12`。
