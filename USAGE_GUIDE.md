# TrajectoryCrafter 视频防抖与轨迹重定向运行指南

> **说明**：本项目直接加载预训练模型权重进行推理（无需从头训练），下面整理了在服务器上最常用的**一键防抖指令**、**分步运行指令**、**原版轨迹重定向指令**，以及各项**关键参数的详细说明与调参建议**。

---

## 一、常用运行指令速查

### 1. 一键全流程视频防抖（最推荐：Grounded-SAM-2 前背景分离 + GLOMAP + 单遍 ProPainter）

输入原始抖动视频，自动完成：`抽帧 → Grounded-SAM-2 动态前景分割（默认提示词 "person"） → 屏蔽动态区跑 GLOMAP 位姿估计 & 畸变同步重映射 → StabiGS 轨迹去抖 → 纯静态背景 6-DoF 投影 + 单遍 ProPainter 补全 → 前景平面单应刚性稳像 + RGB 引导滤波发丝精细抠图/去色溢 + 脚底接触阴影融合 & 静态遮挡校验 → 合回原音轨 → 自动清理中间图片与临时目录`。

> **依赖与目录约定**：
> - **ProPainter 与 Grounded-SAM-2 放同一目录**：脚本默认自动探测 `${DATA_ROOT}/ProPainter`（或 `~/preprocess/ProPainter`），并自动定位同目录下的 `Grounded-SAM-2` 文件夹（也可通过 `--propainter-root` / `--gsam2-root` 显式指定）。
> - **在 `trajcrafter` 环境中直接运行 Grounded-SAM-2**：现有环境已含 `torch==2.4.0` 与 `transformers==4.47`（可直接驱动 HuggingFace GroundingDINO，**无需编译 GroundingDINO C++ CUDA 扩展，也不需要 `supervision`**），只需补装 2 个纯轻量依赖：
>   ```bash
>   pip install hydra-core iopath
>   ```
>   （完全不会改动 `torch` / `transformers` / `diffusers` / `xformers`；若服务器已有独立 `grounded_sam2` / `preprocess` 环境，脚本也会自动探测或支持 `--gsam2-python` 指定）。

```bash
cd ~/TrajectoryCrafter
conda activate trajcrafter

# 1）默认推荐：Grounded-SAM-2 ("person") + GLOMAP + 前背景分层 6-DoF + 单遍 ProPainter（24GB 显存友好）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4

# 2）自定义动态前景提示词（如人物+车辆）并配合轻度 6% 裁边缩小黑边
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 \
    --fg-prompt "person. car." --crop-ratio 0.06

# 3）关闭前背景分离（退回纯单层 6-DoF 防抖，适合纯风景无动态人物视频）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --no-fg-decouple

# 4）切换 SfM 后端（默认 glomap；若无 glomap 可换 colmap-global 或 colmap）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --sfm-backend colmap-global

# 5）切回原版 5B TrajectoryCrafter 扩散补洞后端（同样支持前背景分层）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --inpaint-backend diffusion

# 6）先用前 60 帧快速试效果（推荐新视频先试）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --num-frames 60

# 7）几秒钟快速预览纯静态背景防抖投影 render.mp4（不跑补洞）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --render-only

# 8）纯旋转防抖兜底（免深度尺度依赖）
./traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 --stab-type rotation_only

# 9）已有 COLMAP/GLOMAP sparse/0 时直接复用（跳过抽帧与 SfM）
./traj_stabilizer/run_stabilize_server.sh \
    --sparse /path/to/colmap/sparse/0 \
    --image-dir /path/to/images

# 10）只生成去抖相机轨迹（含对齐的前景 Mask，不跑重投影与补洞）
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

#### Step 2：直接调用 `inference.py --mode stabilize` 生成完整防抖视频

**方式 A：ProPainter 高清纯补洞模式（默认推荐，无需加载 BLIP-2 与 5B 扩散模型）**

```bash
CKPT_DIR=/Data/yanjiahui/datasets/TrajectoryCrafter/checkpoints
PROPAINTER_ROOT=/Data/yanjiahui/datasets/TrajectoryCrafter/ProPainter

CUDA_VISIBLE_DEVICES=0 python inference.py \
    --mode stabilize \
    --inpaint_backend propainter \
    --propainter_root "${PROPAINTER_ROOT}" \
    --propainter_scale 1.0 \
    --propainter_mask_dilate 4 \
    --propainter_chunk_core 100 \
    --propainter_chunk_context 12 \
    --crop_ratio 0.0 \
    --traj_pt /Data/yanjiahui/results/TrajectoryCrafter/my_exp/trajectory/trajectorycrafter_poses.pt \
    --source_video /Data/yanjiahui/datasets/TrajectoryCrafter/videos/你的视频.mp4 \
    --out_dir /Data/yanjiahui/results/TrajectoryCrafter \
    --exp_name my_exp_video \
    --stab_type 6dof \
    --mask \
    --low_gpu_memory_mode True \
    --cpu_offload sequential \
    --unet_path "${CKPT_DIR}/DepthCrafter" \
    --pre_train_path "${CKPT_DIR}/stable-video-diffusion-img2vid-xt"
```

**方式 B：原版 5B TrajectoryCrafter 扩散补洞模式（向后兼容）**

```bash
CKPT_DIR=/Data/yanjiahui/datasets/TrajectoryCrafter/checkpoints

CUDA_VISIBLE_DEVICES=0 python inference.py \
    --mode stabilize \
    --inpaint_backend diffusion \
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
| `--inpaint-backend` | `propainter` | 黑洞修补后端：`propainter`（默认，高速高清纯补洞，跳过 BLIP-2/5B 扩散）或 `diffusion`（原版 5B CogVideoX） |
| `--crop-ratio` | `0.0` | 3D 重投影后、补洞前的可选中心缩放裁剪比例（范围 `0.0 ~ 0.4`）。`0.0` 不裁剪；跑步等超大黑边场景建议 `0.06 ~ 0.10`（四周各裁 3%~5%）显著减小黑洞 |
| `--propainter-root` | `${DATA_ROOT}/ProPainter` | ProPainter 源码与 `weights/` 目录路径 |
| `--propainter-scale` | `1.0` | ProPainter 初始推理分辨率缩放比（`1.0` = 满 `1024×576`；24GB 显存如触发 OOM 会自动逐档降到 `0.75` / `0.50` 重试） |
| `--propainter-mask-dilate` | `4` | 送入 ProPainter 前对反转后的黑洞 mask 进行膨胀的像素半径（消除点云边缘锯齿残留） |
| `--propainter-subvideo-length` | `40` | ProPainter 内部 `--subvideo_length` 窗口长度（首档值，OOM 时自动减小） |
| `--propainter-neighbor-length` | `10` | ProPainter 内部局部邻域帧数 `--neighbor_length` |
| `--propainter-ref-stride` | `10` | ProPainter 全局参考帧步长 `--ref_stride` |
| `--propainter-chunk-core` | `100` | 长视频外层分块的核心帧数（每块只拼回核心帧） |
| `--propainter-chunk-context` | `12` | 每个外层分块前后额外携带的上下文帧数，保证块边界光流连续无接缝 |
| `--propainter-fp32` | 关闭（默认 `--fp16`） | 关闭 ProPainter 的 `--fp16` 半精度推理 |
| `--config` | `configs/pspline_global.yaml` | 轨迹去抖算法配置文件（详见下文“三、4 套轨迹去抖配置文件怎么选”） |
| `--stab-type` | `6dof` | 防抖自由度：`6dof`（旋转+平移全防抖，需深度尺度对齐）；`rotation_only`（纯旋转防抖，免深度尺度依赖，最稳妥的兜底选项） |
| `--sfm-backend` | `colmap-global` | 位姿估计后端：默认 `colmap-global`（COLMAP 内置新版 GLOMAP，数据库版本完全一致）；可选 `glomap`（独立版，自动同目录配对） / `colmap` / `auto` |
| `--fg-prompt` | `"person"` | Grounded-SAM-2 动态前景提示词（自动转为小写句点分隔格式如 `"person."`；多类别如 `"person. car."`） |
| `--no-fg-decouple` | 关闭（默认开启） | 关闭 Grounded-SAM-2 前背景分离与分层合成，回退至单层 6-DoF 防抖 |
| `--gsam2-root` | ProPainter 同级 `Grounded-SAM-2` | Grounded-SAM-2 仓库根目录（含 `sam2/` 与 `checkpoints/`） |
| `--gsam2-python` | 自动探测 | 指定运行 Grounded-SAM-2 的 Python 解释器（默认先检测当前 `trajcrafter` 环境，缺依赖则自动搜索独立 conda 环境） |
| `--fg-bg-dilate` | `2` | 纯静态背景重投影前对前景 Mask 外扩抹除的像素半径（收紧至 2px 避免人物周围出现宽模糊光晕） |
| `--fg-shadow-px` | `8` | 脚底接触阴影的向下擦除与柔和乘法迁移高度（`0` 关闭） |
| `--fg-matte-radius` | `2` | 未启用 MatAnyone 时的紧致 RGB 引导滤波发丝软 Alpha 抠图半径 |
| `--fg-min-area` | `0.005` | 前景主体的最小画面面积占比阈值（自动过滤远景背景小路人） |
| `--fg-max-depth-ratio` | `0.80` | 前景深度相对周边静态背景的最大比值（自动过滤无视差断层的远景小人与玻璃反光） |
| `--matanyone-root` | 自动探测同级 `MatAnyone` | 可选 `pq-yang/MatAnyone` 目录；存在时自动启用发丝级视频精细抠图（受 SAM2 14px 包络保护不漂移） |
| `--fg-occl-margin` | `0.25` | 静态近景（如路灯杆）反遮挡动态前景的相对深度门控阈值（`0` 关闭） |
| `--colmap-mask-dilate` | `8` | 传给 GLOMAP/COLMAP 特征提取排除动态区的 Mask 外扩像素半径 |
| `--start-frame` | `0` | 从第几帧开始生成视频 |
| `--num-frames` | 全部帧 | 生成总帧数；不填则自动分块跑完整条视频 |
| `--stride` | `1` | 从视频抽帧的步长（如 `2` 表示隔一帧抽一帧；正常防抖建议保持 `1`） |
| `--fps` | 自动读取原片（无原片默认 `30`） | 输出视频帧率；传入原视频时会自动探测原 FPS 并合回原音轨（生成 `gen_blended_with_audio.mp4`） |
| `--blend-dilate` | `4` | 高清羽化贴回 `gen_blended.mp4` 中，洞区向外膨胀像素宽度 |
| `--blend-feather` | `8` | 高清羽化贴回 `gen_blended.mp4` 中，洞区向外高斯羽化过渡宽度 |
| `--no-blend` | 关闭 | 跳过高清羽化贴回（默认生成 `gen_blended.mp4` 与 `viz_blended.mp4`） |
| `--cfg` | `3.0` | 仅 `diffusion` 后端生效：透传 `--diffusion_guidance_scale` |
| `--per-chunk-prompt` | 关闭 | 仅 `diffusion` 后端生效：每 49 帧单独用 BLIP-2 生成描述 |
| `--no-color-match` | 关闭 | 仅 `diffusion` 后端生效：关闭扩散输出的逐帧亮度/色彩防闪烁校准 |
| `--traj-only` | 关闭 | 只跑完 Step 1 生成去抖轨迹包就停止 |
| `--render-only` | 关闭 | 跑完轨迹 + DepthCrafter + 点云重投影导出 `render.mp4` 后停止，不跑补洞 |
| `--keep-intermediate` | 关闭 | 保留抽帧图片目录 `sfm_work`、ProPainter 临时帧目录 `_propainter_tmp` 与扩散分块 `chunks/`；默认在成品视频写完后自动删除 |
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
| `--inpaint_backend` | `propainter` | `stabilize` 模式的补洞后端：`propainter`（默认，子进程调用 ProPainter 并自动分块与 OOM 降级）或 `diffusion`（原版 5B 扩散） |
| `--crop_ratio` | `0.0` | 可选中心裁剪比例（`[0.0, 0.4]`），在重投影后、补洞前缩小四周超大黑边并等比缩放回处理分辨率 |
| `--propainter_root` | `/Data/yanjiahui/datasets/TrajectoryCrafter/ProPainter` | ProPainter 源码与 `weights/` 根目录 |
| `--propainter_scale` | `1.0` | ProPainter 初始推理分辨率倍率（宽高自动取 8 的倍数）；OOM 时自动按 `1.0 → 1.0(小窗) → 0.75 → 0.50` 多档重试 |
| `--propainter_mask_dilate` | `4` | ProPainter 输入黑洞 mask（`255`=洞、`0`=已知）的膨胀像素半径；调用 ProPainter 时会自动传 `--mask_dilation 0` 避免二次膨胀 |
| `--propainter_subvideo_length` / `--propainter_neighbor_length` / `--propainter_ref_stride` | `40` / `10` / `10` | ProPainter 首档推理窗口与参考帧步长参数 |
| `--propainter_chunk_core` / `--propainter_chunk_context` | `100` / `12` | 长视频分块的核心帧数与两侧对称上下文帧数；零黑洞分块自动跳过 |
| `--propainter_fp32` | `False` | 禁用 `--fp16`（默认开启半精度省显存） |
| `--keep_intermediate` | `False` | 保留 ProPainter 临时目录 `_propainter_tmp/` 和扩散 `chunks/` 缓存；默认成品写出后自动清理 |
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

#### 3. 预训练模型路径参数

| 参数 | 对应模型 | 作用（及所需后端） |
| :--- | :--- | :--- |
| `--propainter_root` | `sczhou/ProPainter` (`ProPainter.pth`, `recurrent_flow_completion.pth`, `raft-things.pth`) | 光流补全与视频纯补洞模型（`propainter` 默认后端） |
| `--unet_path` | `tencent/DepthCrafter` | 视频深度估计 UNet 权重（两后端均需） |
| `--pre_train_path` | `stabilityai/stable-video-diffusion-img2vid-xt` | DepthCrafter 的 SVD 底座骨架（两后端均需） |
| `--transformer_path` | `TrajectoryCrafter/TrajectoryCrafter` | 作者训练的核心双流 `CrossTransformer3D` 权重（仅 `diffusion` 与重定向模式） |
| `--model_name` | `alibaba-pai/CogVideoX-Fun-V1.1-5b-InP` | 3D VAE、T5 文本编码器与采样调度器（仅 `diffusion` 与重定向模式） |
| `--blip_path` | `Salesforce/blip2-opt-2.7b` | 看图自动生成英文画面描述（仅 `diffusion` 与重定向模式） |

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
   - **ProPainter 后端**：内建 4 档 OOM 自动降配重试（先缩 `--subvideo_length` / `--neighbor_length`，再降分辨率 `0.75` → `0.50` 并无损 LANCZOS 放回高清分辨率贴回已知区），可在 `video_*/propainter_meta.json` 查看实际命中的档位与重试日志；若想一步到位省显存，可直接传 `--propainter-scale 0.75`。
   - **DepthCrafter / Diffusion 阶段**：确认开启 `--low_gpu_memory_mode True --cpu_offload sequential`；若是长视频在 DepthCrafter 阶段 OOM，进一步调小 `--window_size 48 --overlap 12`。
5. **剧烈跑步/手持大幅摇晃导致边缘黑洞过大（15%~25%）**：
   - 在一键脚本中加 `--crop-ratio 0.06`（或 `0.08`~`0.10`），先裁掉外圈 3%~5% 极端黑边再等比缩放回高清分辨率交由 ProPainter 补洞，可同时提升补洞自然度与推理速度；具体黑洞缩减比例会记录在 `video_*/crop_stats.json` 和 `propainter_meta.json` 中。
