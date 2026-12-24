#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-click server script:
#   Video -> Grounded-SAM-2 FG/BG Split -> Masked GLOMAP -> StabiGS Trajectory
#         -> Static-BG 6DoF Warp + DiffuEraser Inpainting -> Rigid FG Composite (+ fg_only.mp4)
#
# Examples:
#   # 1. Default (Grounded-SAM-2 "person" + GLOMAP + Layered DiffuEraser HD):
#   bash traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/test.mp4
#
#   # 2. Custom dynamic prompt (e.g. people & vehicles) + mild 6% crop:
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --fg-prompt "person. car." --crop-ratio 0.06
#
#   # 3. Disable FG/BG decoupling (pure single-layer 6DoF stabilization):
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --no-fg-decouple
#
#   # 4. Switch back to legacy 5B TrajectoryCrafter diffusion backend:
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --inpaint-backend diffusion
#
#   # 5. Only generate stabilized camera trajectory (+ aligned FG masks):
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --traj-only
#
#   # 6. Reuse an existing COLMAP sparse/0 (skip frame extraction & GLOMAP):
#   bash traj_stabilizer/run_stabilize_server.sh --sparse /path/to/sparse/0 --image-dir /path/to/images
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------- Server paths (edit once if needed) ----------
DATA_ROOT="/Data/yanjiahui/datasets/TrajectoryCrafter"
RESULT_ROOT="/Data/yanjiahui/results/TrajectoryCrafter"
CKPT_DIR="${DATA_ROOT}/checkpoints"
DIFFUERASER_ROOT="${DATA_ROOT}/DiffuEraser"
DIFFUERASER_PYTHON=""         # Empty = auto-detect isolated diffueraser env or active trajcrafter python
DIFFUERASER_WEIGHTS_DIR=""    # Empty = auto-detect <DiffuEraser>/weights or checkpoints/DiffuEraser
PROPAINTER_ROOT="${DATA_ROOT}/ProPainter"
GSAM2_ROOT=""                 # Empty = auto-resolve sibling Grounded-SAM-2 next to PROPAINTER_ROOT
GSAM2_PYTHON=""               # Empty = auto-detect active trajcrafter python or isolated sam2 env
GSAM2_RUNNER=""               # Empty = built-in models/grounded_sam2_worker.py
GSAM2_CKPT_DIR="${CKPT_DIR}/Grounded-SAM-2"
GSAM2_CHECKPOINT=""
GSAM2_CONFIG=""
GSAM2_GROUNDING_MODEL=""      # Empty = auto-detect local HF dir under GSAM2_CKPT_DIR or HF hub
MATANYONE_ROOT=""             # Empty = auto-detect sibling MatAnyone / MatAnyone2 next to ProPainter
MATANYONE_PYTHON=""           # Empty = auto-detect active python or isolated matanyone env
MATANYONE_CKPT=""             # Empty = auto-detect pretrained_models/matanyone.pth or checkpoints/MatAnyone/
MATANYONE_MAX_SIZE="1080"
NO_MATANYONE="false"
CONDA_ENV_SEARCH_ROOT="/Data/yanjiahui/conda_envs"

export HF_HOME="${DATA_ROOT}/hf_cache"
export TORCH_HOME="${DATA_ROOT}/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Optional: manually pin COLMAP / GLOMAP bin directories (leave empty for auto-discovery)
COLMAP_BIN_DIR=""
GLOMAP_BIN_DIR=""

# ---------- Default runtime parameters ----------
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG_PATH="${SCRIPT_DIR}/configs/pspline_global.yaml"
STAB_TYPE="6dof"              # "6dof" or "rotation_only"
SFM_BACKEND="colmap-global"   # "colmap-global" (default, built-in GLOMAP), "glomap", "colmap", or "auto"
FG_DECOUPLE="true"            # true = Grounded-SAM-2 FG/BG split + masked SfM + layered stabilization
FG_PROMPT="person"            # Grounded-SAM-2 text prompt (default: "person")
GSAM2_STEP="20"
GSAM2_BOX_THRESH="0.35"
GSAM2_TEXT_THRESH="0.25"
GSAM2_MAX_SIDE="0"            # 0 = full original resolution for crisp SAM2 boundaries
COLMAP_MASK_DILATE="8"
FG_BG_DILATE="0"              # 0px pre-warp; DiffuEraser applies official mask_dilation_iter=8 internally
FG_SHADOW_PX="0"              # 0px = handled cleanly by DiffuEraser mask_dilation_iter=8
FG_MATTE_RADIUS="2"           # Tight 2px RGB Guided-Filter matting (when MatAnyone is off or small subject)
FG_OCCL_MARGIN="0.25"
FG_MIN_AREA_RATIO="0.0"       # 0.0 = keep ALL SAM2-segmented people (erase all & composite all back)
FG_MAX_LOCAL_DEPTH_RATIO="0.0" # 0.0 = keep ALL SAM2-segmented people including distant passersby
MATANYONE_MIN_AREA_RATIO="0.005" # Run MatAnyone on large subjects (>=0.5% area); small passersby use fast Guided Filter
NO_PREWARP_FG_ERASE="false"   # false = Stage-1 official DiffuEraser pre-warp erasure -> Stage-2 warp + outer-border fill -> Stage-3 composite all
BORDER_INPAINT_BACKEND="same" # Stage-2 outer-border fill backend: "same", "diffueraser", or "propainter"
EXTERNAL_FG_MASK_DIR=""
INPAINT_BACKEND="diffueraser" # "diffueraser" (default, diffusion inpainting), "propainter", or "diffusion" (legacy 5B)
CROP_RATIO="0.0"              # 0.0 = no crop; e.g. 0.06 removes ~3% per side to shrink extreme holes
OUT_MAX_RES="1280"            # HD warp & composite output long edge (1280=720p, 1920=1080p, 0=proc res)
FG_DEPTH_GAP="0.18"           # Depth gap threshold to protect closer foreground from mask bleed
NO_FG_PROTECT="false"
NO_PREFILL_PINHOLES="false"
NO_BICUBIC_REFINE="false"
FLYING_PIXEL_THRESH="0.08"    # Filter steep depth-ramp flying pixels before 6dof warp (0=off)
DEPTH_WINDOW_SIZE=""
DEPTH_OVERLAP=""
DEPTH_VAE_CHUNK="0"
DIFFUERASER_CKPT="2-Step"
DIFFUERASER_MAX_IMG_SIZE="960"
DIFFUERASER_MASK_DILATION="8"
DIFFUERASER_BORDER_MASK_DILATION="4"
DIFFUERASER_SUBVIDEO_LEN="50"
DIFFUERASER_NEIGHBOR_LEN="10"
DIFFUERASER_REF_STRIDE="10"
DIFFUERASER_CHUNK_CORE="150"
DIFFUERASER_CHUNK_CONTEXT="16"
DIFFUERASER_NO_BLEND="false"
DIFFUERASER_BG_PROMPT=""
DIFFUERASER_CFG=""
AUTO_BG_PROMPT="false"
NO_AUTO_BG_PROMPT="false"
ONION_PEEL_PRIOR="false"
NO_ONION_PEEL_PRIOR="false"
FLOW_ONLY_MASK="false"
NO_FLOW_ONLY_MASK="false"
MULTIFRAME_BG_FILL="false"
NO_MULTIFRAME_BG_FILL="false"
POISSON_BLEND="false"
NO_POISSON_BLEND="false"
PROPAINTER_SCALE="1.0"        # Initial ProPainter scale (1.0 = full base res; auto-fallbacks on OOM)
PROPAINTER_MASK_DILATE="2"    # Depth-safe hole mask dilation px before ProPainter
PROPAINTER_SUBVIDEO_LEN="40"
PROPAINTER_NEIGHBOR_LEN="10"
PROPAINTER_REF_STRIDE="10"
PROPAINTER_CHUNK_CORE="100"
PROPAINTER_CHUNK_CONTEXT="12"
PROPAINTER_FP32="false"
LOW_VRAM="True"               # "True" recommended for 24GB GPUs
CPU_OFFLOAD="sequential"      # "sequential", "model", or "none"
START_FRAME="0"
NUM_FRAMES=""                 # empty = process all frames
CHUNK_OVERLAP="9"
VIDEO_FPS="30"
EXTRACT_STRIDE="1"
GUIDANCE_SCALE=""             # empty = use stabilize default (3.0, diffusion backend only)
PER_CHUNK_PROMPT="false"
NO_COLOR_MATCH="false"
KEEP_INTERMEDIATE="false"     # false = auto-delete extracted frames, sfm_work, & temp chunk dirs after finish
BLEND_DILATE="1"
BLEND_FEATHER="3"
NO_BLEND="false"

VIDEO_PATH=""
SPARSE_DIR=""
IMAGE_DIR=""
EXTERNAL_TRAJ_PT=""
OUT_NAME=""
TRAJ_ONLY="false"
RENDER_ONLY="false"

usage() {
    cat <<EOF
Usage:
  bash traj_stabilizer/run_stabilize_server.sh <video.mp4> [options]
  bash traj_stabilizer/run_stabilize_server.sh --sparse <sparse/0> --image-dir <images> [options]
  bash traj_stabilizer/run_stabilize_server.sh --traj-pt <trajectorycrafter_poses.pt> [options]

Options:
  --traj-pt <file.pt>             Resume Step 2 directly from an existing stabilized trajectory .pt (skips COLMAP)
  --inpaint-backend <name>        diffueraser (default), propainter, or diffusion (legacy 5B CogVideoX)
  --diffueraser-root <dir>        DiffuEraser repo root (default: auto-detect ~/preprocess/DiffuEraser or ${DATA_ROOT}/DiffuEraser)
  --diffueraser-python <python>   Optional Python binary for DiffuEraser subprocess (default: auto-detect)
  --diffueraser-weights <dir>     Optional DiffuEraser weights root (default: <DiffuEraser>/weights or checkpoints/DiffuEraser)
  --diffueraser-ckpt <preset>     DiffuEraser PCM checkpoint preset (default: 2-Step matching official run_diffueraser.py)
  --diffueraser-max-img-size <px> DiffuEraser max_img_size for attempt 1 (default: 960 matching official run_diffueraser.py)
  --diffueraser-mask-dilation <n> DiffuEraser mask_dilation_iter for person erasure (default: 8 matching official run_diffueraser.py)
  --diffueraser-border-mask-dilation <n> DiffuEraser mask_dilation_iter for Stage-2 outer-border fill (default: 4)
  --no-prewarp-fg-erase           Disable Stage-1 pre-warp official full-people erasure (use legacy single-pass post-warp)
  --border-inpaint-backend <name> Stage-2 outer-border fill backend: same (default), diffueraser, or propainter
  --diffueraser-chunk-core <n>    Outer chunk core frames for long-video DiffuEraser (default: 150)
  --diffueraser-chunk-context <n> Symmetric context frames around each DiffuEraser chunk (default: 16)
  --diffueraser-no-blend          Disable DiffuEraser internal 21x21 Gaussian blending (default: on)
  --bg-prompt <text>              Optional manual background prompt for DiffuEraser (default: empty matching official)
  --diffueraser-cfg <float>       Override DiffuEraser CFG guidance scale (default: 0.0 matching official)
  --auto-bg-prompt                Enable experimental automatic BLIP-2 background prompt (default: off)
  --no-auto-bg-prompt             Disable automatic BLIP-2 background prompt (default)
  --onion-peel-prior              Enable experimental 3x3 onion-peel prior hook (default: off = official ProPainter)
  --no-onion-peel-prior           Disable 3x3 onion-peel prior hook (default)
  --flow-only-mask                Enable experimental ProPainter flow-only dead-zone handoff (default: off)
  --no-flow-only-mask             Disable ProPainter flow-only dead-zone handoff (default)
  --multiframe-bg-fill            Enable experimental multi-frame 3D static background backfill (default: off)
  --no-multiframe-bg-fill         Disable multi-frame 3D static background backfill (default)
  --poisson-blend                 Enable experimental Harmonic/Poisson seamless blending (default: off = official feather)
  --no-poisson-blend              Disable Harmonic/Poisson seamless blending (default)
  --crop-ratio <float>            Optional center-crop ratio in [0.0, 0.4] before inpainting (default: 0.0)
  --out-max-res <int>             Max long edge for HD warp & output (1280=720p default, 1920=1080p, 0=proc res)
  --fg-depth-gap <float>          Relative depth threshold for foreground contour protection (default: 0.18)
  --no-fg-protect                 Disable depth-gated foreground contour protection
  --no-prefill-pinholes           Disable continuous-surface micro-pinhole prefilling after warping
  --no-bicubic-refine             Disable backward bicubic refinement in 6dof warping
  --flying-pixel-thresh <float>   Flying-pixel depth-ramp filter threshold (0=off, default: 0.08)
  --window-size <int>             Override DepthCrafter sliding window size
  --overlap <int>                 Override DepthCrafter sliding window overlap
  --depth-vae-chunk <int>         Override DepthCrafter VAE encode/decode frame chunk size (0=auto)
  --propainter-root <dir>         ProPainter repo root (default: ${DATA_ROOT}/ProPainter)
  --propainter-scale <float>      Initial ProPainter resolution scale (default: 1.0)
  --propainter-mask-dilate <px>   Depth-safe hole dilation px sent to ProPainter (default: 2)
  --propainter-subvideo-length <n> ProPainter --subvideo_length (default: 40)
  --propainter-neighbor-length <n> ProPainter --neighbor_length (default: 10)
  --propainter-ref-stride <n>     ProPainter --ref_stride (default: 10)
  --propainter-chunk-core <n>     Outer chunk core frames for long videos (default: 100)
  --propainter-chunk-context <n>  Symmetric context frames around each chunk (default: 12)
  --propainter-fp32               Disable --fp16 in ProPainter (default uses --fp16)
  --traj-only                     Stop after generating stabilized trajectory package
  --render-only                   Run trajectory + DepthCrafter + point-cloud warp only (fast preview)
  --stab-type <mode>              6dof (default) or rotation_only
  --config <yaml>                 Trajectory config YAML (default: configs/pspline_global.yaml)
  --sfm-backend <backend>         colmap-global (default, COLMAP built-in GLOMAP) | glomap | colmap | auto
  --fg-prompt <text>              Grounded-SAM-2 dynamic foreground prompt (default: "person")
  --no-fg-decouple                Disable Grounded-SAM-2 FG/BG decoupling (single-layer stabilization)
  --gsam2-root <dir>              Grounded-SAM-2 repo root (default: sibling Grounded-SAM-2 beside ProPainter)
  --gsam2-python <python>         Python binary for Grounded-SAM-2 (default: auto-detect)
  --gsam2-runner <script>         Optional custom Grounded-SAM-2 runner script
  --gsam2-ckpt-dir <dir>          Directory holding SAM2 & GroundingDINO weights (default: ${CKPT_DIR}/Grounded-SAM-2)
  --gsam2-checkpoint <pt>         Optional explicit SAM2 checkpoint path
  --gsam2-config <yaml>           Optional explicit SAM2 Hydra config path
  --gsam2-grounding-model <path>  Optional local GroundingDINO HF dir or model ID
  --gsam2-step <int>              Keyframe re-detection stride for SAM2 tracking (default: 20)
  --gsam2-max-side <int>          Max image long edge passed to SAM2 tracker (0=full res default)
  --colmap-mask-dilate <px>       Foreground exclusion dilation (px) for GLOMAP/COLMAP SIFT (default: 8)
  --fg-mask-dir <dir>             Reuse precomputed aligned foreground binary masks (skips SAM2)
  --fg-bg-dilate <px>             Foreground removal dilation (px) on static BG before warp (default: 0)
  --fg-shadow-px <px>             Downward foot contact-shadow band in px (0=off, default: 0)
  --fg-matte-radius <px>          Tight RGB Guided-Filter alpha matting radius (default: 2)
  --fg-occl-margin <float>        Static-in-front-of-dynamic occlusion depth margin (default: 0.25)
  --fg-min-area <float>           Min screen-area ratio to keep a SAM2 subject (default: 0.0 = keep ALL people)
  --fg-max-depth-ratio <float>    Max instance/surrounding-BG depth ratio to keep (default: 0.0 = keep ALL people)
  --matanyone-min-area <float>    Min area ratio for MatAnyone (default: 0.005; smaller subjects auto-use fast Guided Filter)
  --matanyone-root <dir>          Optional pq-yang/MatAnyone repo for hair-strand video matting
  --matanyone-python <python>     Optional Python binary for MatAnyone
  --matanyone-ckpt <pth>          Optional explicit MatAnyone checkpoint path
  --matanyone-max-size <int>      MatAnyone --max_size short-side cap (default: 1080)
  --no-matanyone                  Disable MatAnyone even if auto-detected
  --start-frame <int>             Start frame index (default: 0)
  --num-frames <int>              Number of frames to process (default: all frames)
  --stride <int>                  Frame extraction stride from video (default: 1)
  --fps <int>                     Output video FPS (default: auto-probe source video or 30)
  --cfg <float>                   Override diffusion guidance scale (diffusion backend only, default: 3.0)
  --per-chunk-prompt              Generate a separate BLIP-2 prompt per 49-frame chunk (diffusion only)
  --no-color-match                Disable luminance/color flicker calibration (diffusion only)
  --blend-dilate <px>             Background-only hole dilation px for HD gen_blended.mp4 (default: 1)
  --blend-feather <px>            Outward feather radius px into background for gen_blended.mp4 (default: 3)
  --no-blend                      Skip high-res mask-feathered compositing into gen_blended.mp4
  --keep-intermediate             Keep temporary extracted frames, sfm_work, fg_masks, ProPainter tmp & chunks
  --gpu <id>                      CUDA_VISIBLE_DEVICES id (default: 0)
  --out-name <name>               Custom experiment folder name under ${RESULT_ROOT}
  --colmap-bin <dir>              Directory containing colmap binary
  --glomap-bin <dir>              Directory containing glomap binary
  -h, --help                      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --video)                      VIDEO_PATH="$2"; shift 2 ;;
        --sparse)                     SPARSE_DIR="$2"; shift 2 ;;
        --image-dir)                  IMAGE_DIR="$2"; shift 2 ;;
        --traj-pt)                    EXTERNAL_TRAJ_PT="$2"; shift 2 ;;
        --inpaint-backend)            INPAINT_BACKEND="$2"; shift 2 ;;
        --diffueraser-root)           DIFFUERASER_ROOT="$2"; shift 2 ;;
        --diffueraser-python)         DIFFUERASER_PYTHON="$2"; shift 2 ;;
        --diffueraser-weights)        DIFFUERASER_WEIGHTS_DIR="$2"; shift 2 ;;
        --diffueraser-ckpt)           DIFFUERASER_CKPT="$2"; shift 2 ;;
        --diffueraser-max-img-size)   DIFFUERASER_MAX_IMG_SIZE="$2"; shift 2 ;;
        --diffueraser-mask-dilation)  DIFFUERASER_MASK_DILATION="$2"; shift 2 ;;
        --diffueraser-border-mask-dilation) DIFFUERASER_BORDER_MASK_DILATION="$2"; shift 2 ;;
        --no-prewarp-fg-erase)        NO_PREWARP_FG_ERASE="true"; shift ;;
        --border-inpaint-backend)     BORDER_INPAINT_BACKEND="$2"; shift 2 ;;
        --diffueraser-subvideo-length) DIFFUERASER_SUBVIDEO_LEN="$2"; shift 2 ;;
        --diffueraser-neighbor-length) DIFFUERASER_NEIGHBOR_LEN="$2"; shift 2 ;;
        --diffueraser-ref-stride)     DIFFUERASER_REF_STRIDE="$2"; shift 2 ;;
        --diffueraser-chunk-core)     DIFFUERASER_CHUNK_CORE="$2"; shift 2 ;;
        --diffueraser-chunk-context)  DIFFUERASER_CHUNK_CONTEXT="$2"; shift 2 ;;
        --diffueraser-no-blend)       DIFFUERASER_NO_BLEND="true"; shift ;;
        --bg-prompt)                  DIFFUERASER_BG_PROMPT="$2"; shift 2 ;;
        --diffueraser-cfg)            DIFFUERASER_CFG="$2"; shift 2 ;;
        --auto-bg-prompt)             AUTO_BG_PROMPT="true"; shift ;;
        --no-auto-bg-prompt)          NO_AUTO_BG_PROMPT="true"; shift ;;
        --onion-peel-prior)           ONION_PEEL_PRIOR="true"; shift ;;
        --no-onion-peel-prior)        NO_ONION_PEEL_PRIOR="true"; shift ;;
        --flow-only-mask)             FLOW_ONLY_MASK="true"; shift ;;
        --no-flow-only-mask)          NO_FLOW_ONLY_MASK="true"; shift ;;
        --multiframe-bg-fill)         MULTIFRAME_BG_FILL="true"; shift ;;
        --no-multiframe-bg-fill)      NO_MULTIFRAME_BG_FILL="true"; shift ;;
        --poisson-blend)              POISSON_BLEND="true"; shift ;;
        --no-poisson-blend)           NO_POISSON_BLEND="true"; shift ;;
        --crop-ratio)                 CROP_RATIO="$2"; shift 2 ;;
        --out-max-res)                OUT_MAX_RES="$2"; shift 2 ;;
        --fg-depth-gap)               FG_DEPTH_GAP="$2"; shift 2 ;;
        --no-fg-protect)              NO_FG_PROTECT="true"; shift ;;
        --no-prefill-pinholes)        NO_PREFILL_PINHOLES="true"; shift ;;
        --no-bicubic-refine)          NO_BICUBIC_REFINE="true"; shift ;;
        --flying-pixel-thresh)        FLYING_PIXEL_THRESH="$2"; shift 2 ;;
        --window-size)                DEPTH_WINDOW_SIZE="$2"; shift 2 ;;
        --overlap)                    DEPTH_OVERLAP="$2"; shift 2 ;;
        --depth-vae-chunk)            DEPTH_VAE_CHUNK="$2"; shift 2 ;;
        --propainter-root)            PROPAINTER_ROOT="$2"; shift 2 ;;
        --propainter-scale)           PROPAINTER_SCALE="$2"; shift 2 ;;
        --propainter-mask-dilate)     PROPAINTER_MASK_DILATE="$2"; shift 2 ;;
        --propainter-subvideo-length) PROPAINTER_SUBVIDEO_LEN="$2"; shift 2 ;;
        --propainter-neighbor-length) PROPAINTER_NEIGHBOR_LEN="$2"; shift 2 ;;
        --propainter-ref-stride)      PROPAINTER_REF_STRIDE="$2"; shift 2 ;;
        --propainter-chunk-core)      PROPAINTER_CHUNK_CORE="$2"; shift 2 ;;
        --propainter-chunk-context)   PROPAINTER_CHUNK_CONTEXT="$2"; shift 2 ;;
        --propainter-fp32)            PROPAINTER_FP32="true"; shift ;;
        --traj-only)                  TRAJ_ONLY="true"; shift ;;
        --render-only)                RENDER_ONLY="true"; shift ;;
        --stab-type)                  STAB_TYPE="$2"; shift 2 ;;
        --config)                     CONFIG_PATH="$2"; shift 2 ;;
        --sfm-backend)                SFM_BACKEND="$2"; shift 2 ;;
        --fg-prompt)                  FG_PROMPT="$2"; shift 2 ;;
        --no-fg-decouple)             FG_DECOUPLE="false"; shift ;;
        --gsam2-root)                 GSAM2_ROOT="$2"; shift 2 ;;
        --gsam2-python)               GSAM2_PYTHON="$2"; shift 2 ;;
        --gsam2-runner)               GSAM2_RUNNER="$2"; shift 2 ;;
        --gsam2-ckpt-dir)             GSAM2_CKPT_DIR="$2"; shift 2 ;;
        --gsam2-checkpoint)           GSAM2_CHECKPOINT="$2"; shift 2 ;;
        --gsam2-config)               GSAM2_CONFIG="$2"; shift 2 ;;
        --gsam2-grounding-model)      GSAM2_GROUNDING_MODEL="$2"; shift 2 ;;
        --gsam2-step)                 GSAM2_STEP="$2"; shift 2 ;;
        --gsam2-box-thresh)           GSAM2_BOX_THRESH="$2"; shift 2 ;;
        --gsam2-text-thresh)          GSAM2_TEXT_THRESH="$2"; shift 2 ;;
        --gsam2-max-side)             GSAM2_MAX_SIDE="$2"; shift 2 ;;
        --colmap-mask-dilate)         COLMAP_MASK_DILATE="$2"; shift 2 ;;
        --fg-mask-dir)                EXTERNAL_FG_MASK_DIR="$2"; shift 2 ;;
        --fg-bg-dilate)               FG_BG_DILATE="$2"; shift 2 ;;
        --fg-shadow-px)               FG_SHADOW_PX="$2"; shift 2 ;;
        --fg-matte-radius)            FG_MATTE_RADIUS="$2"; shift 2 ;;
        --fg-occl-margin)             FG_OCCL_MARGIN="$2"; shift 2 ;;
        --fg-min-area)                FG_MIN_AREA_RATIO="$2"; shift 2 ;;
        --fg-max-depth-ratio)         FG_MAX_LOCAL_DEPTH_RATIO="$2"; shift 2 ;;
        --matanyone-min-area)         MATANYONE_MIN_AREA_RATIO="$2"; shift 2 ;;
        --matanyone-root)             MATANYONE_ROOT="$2"; shift 2 ;;
        --matanyone-python)           MATANYONE_PYTHON="$2"; shift 2 ;;
        --matanyone-ckpt)             MATANYONE_CKPT="$2"; shift 2 ;;
        --matanyone-max-size)         MATANYONE_MAX_SIZE="$2"; shift 2 ;;
        --no-matanyone)               NO_MATANYONE="true"; shift ;;
        --start-frame)                START_FRAME="$2"; shift 2 ;;
        --num-frames)                 NUM_FRAMES="$2"; shift 2 ;;
        --stride)                     EXTRACT_STRIDE="$2"; shift 2 ;;
        --fps)                        VIDEO_FPS="$2"; shift 2 ;;
        --cfg)                        GUIDANCE_SCALE="$2"; shift 2 ;;
        --per-chunk-prompt)           PER_CHUNK_PROMPT="true"; shift ;;
        --no-color-match)             NO_COLOR_MATCH="true"; shift ;;
        --blend-dilate)               BLEND_DILATE="$2"; shift 2 ;;
        --blend-feather)              BLEND_FEATHER="$2"; shift 2 ;;
        --no-blend)                   NO_BLEND="true"; shift ;;
        --keep-intermediate)          KEEP_INTERMEDIATE="true"; shift ;;
        --gpu)                        GPU_ID="$2"; shift 2 ;;
        --out-name)                   OUT_NAME="$2"; shift 2 ;;
        --colmap-bin)                 COLMAP_BIN_DIR="$2"; shift 2 ;;
        --glomap-bin)                 GLOMAP_BIN_DIR="$2"; shift 2 ;;
        -h|--help)                    usage; exit 0 ;;
        -*)                           echo "Unknown option: $1" >&2; usage; exit 1 ;;
        *)
            if [[ -z "${VIDEO_PATH}" ]]; then
                VIDEO_PATH="$1"
            else
                echo "Unexpected positional argument: $1" >&2; usage; exit 1
            fi
            shift ;;
    esac
done

if [[ -z "${VIDEO_PATH}" && -z "${SPARSE_DIR}" && -z "${EXTERNAL_TRAJ_PT}" ]]; then
    echo "Error: Please pass a video file, --sparse <sparse/0>, or --traj-pt <poses.pt>." >&2
    usage
    exit 1
fi

if [[ "${INPAINT_BACKEND}" != "diffueraser" && "${INPAINT_BACKEND}" != "propainter" && "${INPAINT_BACKEND}" != "diffusion" ]]; then
    echo "[ERROR] Invalid --inpaint-backend: '${INPAINT_BACKEND}' (must be 'diffueraser', 'propainter', or 'diffusion')." >&2
    exit 1
fi
if [[ "${BORDER_INPAINT_BACKEND}" != "same" && "${BORDER_INPAINT_BACKEND}" != "diffueraser" && "${BORDER_INPAINT_BACKEND}" != "propainter" ]]; then
    echo "[ERROR] Invalid --border-inpaint-backend: '${BORDER_INPAINT_BACKEND}' (must be 'same', 'diffueraser', or 'propainter')." >&2
    exit 1
fi

if [[ ! -f "${DIFFUERASER_ROOT}/diffueraser/diffueraser.py" ]]; then
    for cand in "${HOME}/preprocess/DiffuEraser" "${DATA_ROOT}/DiffuEraser" "${HOME}/DiffuEraser"; do
        if [[ -f "${cand}/diffueraser/diffueraser.py" ]]; then
            echo "[INFO] Auto-detected DiffuEraser at: ${cand}"
            DIFFUERASER_ROOT="${cand}"
            break
        fi
    done
fi

if [[ -z "${DIFFUERASER_WEIGHTS_DIR}" ]]; then
    for cand in "${DIFFUERASER_ROOT}/weights" "${CKPT_DIR}/DiffuEraser"; do
        if [[ -d "${cand}/diffuEraser" ]]; then
            DIFFUERASER_WEIGHTS_DIR="${cand}"
            break
        fi
    done
fi

if [[ ! -f "${PROPAINTER_ROOT}/inference_propainter.py" ]]; then
    for cand in "${HOME}/preprocess/ProPainter" "${DATA_ROOT}/ProPainter"; do
        if [[ -f "${cand}/inference_propainter.py" ]]; then
            echo "[INFO] Auto-detected ProPainter at: ${cand}"
            PROPAINTER_ROOT="${cand}"
            break
        fi
    done
fi

if [[ "${INPAINT_BACKEND}" == "diffueraser" && "${TRAJ_ONLY}" != "true" && "${RENDER_ONLY}" != "true" ]]; then
    if [[ ! -f "${DIFFUERASER_ROOT}/diffueraser/diffueraser.py" ]]; then
        echo "[ERROR] DiffuEraser repo not found: ${DIFFUERASER_ROOT}/diffueraser/diffueraser.py" >&2
        echo "        Clone DiffuEraser to ${HOME}/preprocess/DiffuEraser or ${DATA_ROOT}/DiffuEraser," >&2
        echo "        or override via --diffueraser-root <dir>." >&2
        exit 1
    fi
fi

if [[ ( "${INPAINT_BACKEND}" == "propainter" || "${BORDER_INPAINT_BACKEND}" == "propainter" ) && "${TRAJ_ONLY}" != "true" && "${RENDER_ONLY}" != "true" ]]; then
    if [[ ! -f "${PROPAINTER_ROOT}/inference_propainter.py" ]]; then
        echo "[ERROR] ProPainter inference script not found: ${PROPAINTER_ROOT}/inference_propainter.py" >&2
        echo "        Place ProPainter at ${PROPAINTER_ROOT} or override via --propainter-root <dir>." >&2
        exit 1
    fi
fi

# Resolve sibling Grounded-SAM-2 directory next to DiffuEraser / ProPainter if --gsam2-root was not explicitly set.
if [[ -z "${GSAM2_ROOT}" ]]; then
    SIBLING_GSAM2="$(dirname "${DIFFUERASER_ROOT}")/Grounded-SAM-2"
    SIBLING_GSAM2_PP="$(dirname "${PROPAINTER_ROOT}")/Grounded-SAM-2"
    for cand in "${SIBLING_GSAM2}" "${SIBLING_GSAM2_PP}" "${DATA_ROOT}/Grounded-SAM-2" "${HOME}/preprocess/Grounded-SAM-2"; do
        if [[ -d "${cand}" ]]; then
            GSAM2_ROOT="${cand}"
            break
        fi
    done
    if [[ -z "${GSAM2_ROOT}" ]]; then
        GSAM2_ROOT="${SIBLING_GSAM2}"
    fi
fi

# Resolve optional sibling MatAnyone / MatAnyone2 directory next to DiffuEraser / ProPainter if not explicitly set.
if [[ "${FG_DECOUPLE}" == "true" && "${NO_MATANYONE}" != "true" && -z "${MATANYONE_ROOT}" ]]; then
    DE_PARENT="$(dirname "${DIFFUERASER_ROOT}")"
    PP_PARENT="$(dirname "${PROPAINTER_ROOT}")"
    for cand in \
        "${DE_PARENT}/MatAnyone" \
        "${DE_PARENT}/MatAnyone2" \
        "${PP_PARENT}/MatAnyone" \
        "${PP_PARENT}/MatAnyone2" \
        "${DATA_ROOT}/MatAnyone" \
        "${DATA_ROOT}/MatAnyone2" \
        "${HOME}/preprocess/MatAnyone" \
        "${HOME}/preprocess/MatAnyone2"; do
        if [[ -f "${cand}/inference_matanyone.py" || -f "${cand}/inference_matanyone2.py" ]]; then
            MATANYONE_ROOT="${cand}"
            break
        fi
    done
fi

if [[ "${FG_DECOUPLE}" == "true" && "${NO_MATANYONE}" != "true" && -n "${MATANYONE_ROOT}" && -z "${MATANYONE_CKPT}" ]]; then
    for cand in \
        "${CKPT_DIR}/MatAnyone/matanyone2.pth" \
        "${CKPT_DIR}/MatAnyone/matanyone.pth" \
        "${MATANYONE_ROOT}/pretrained_models/matanyone2.pth" \
        "${MATANYONE_ROOT}/pretrained_models/matanyone.pth"; do
        if [[ -f "${cand}" ]]; then
            MATANYONE_CKPT="${cand}"
            break
        fi
    done
fi

# Pin the active Python interpreter (e.g. trajcrafter conda env) before discovering COLMAP / GLOMAP.
PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
    echo "[ERROR] No python executable found in PATH." >&2
    exit 1
fi

# ---------- Auto-verify / discover Python environment for DiffuEraser ----------
if [[ "${INPAINT_BACKEND}" == "diffueraser" && "${TRAJ_ONLY}" != "true" && "${RENDER_ONLY}" != "true" ]]; then
    if [[ -z "${DIFFUERASER_PYTHON}" ]]; then
        # Prefer a dedicated isolated `diffueraser` conda env if present, otherwise use active env
        for env_base in "${CONDA_ENV_SEARCH_ROOT}" "${HOME}/miniconda3/envs" "${HOME}/anaconda3/envs" "/opt/conda/envs"; do
            [[ -d "${env_base}" ]] || continue
            cand_py="${env_base}/diffueraser/bin/python"
            if [[ -x "${cand_py}" ]] && "${cand_py}" -c "import torch, diffusers, peft, scipy, cv2" >/dev/null 2>&1; then
                DIFFUERASER_PYTHON="${cand_py}"
                echo "[INFO] Auto-detected isolated DiffuEraser Python at: ${DIFFUERASER_PYTHON}"
                break
            fi
        done
        if [[ -z "${DIFFUERASER_PYTHON}" ]]; then
            if "${PYTHON_BIN}" -c "import torch, diffusers, peft, scipy, cv2" >/dev/null 2>&1; then
                DIFFUERASER_PYTHON="${PYTHON_BIN}"
            else
                echo "[ERROR] DiffuEraser requires 'peft' and 'scipy' in the active env (${PYTHON_BIN})." >&2
                echo "        Install safely WITHOUT touching PyTorch/diffusers/transformers:" >&2
                echo "          pip install --no-deps peft==0.13.2 && pip install psutil scipy matplotlib" >&2
                echo "        Or pass an isolated DiffuEraser env via --diffueraser-python /path/to/env/bin/python." >&2
                exit 1
            fi
        fi
    fi
fi

# ---------- Auto-verify / discover Python environment for Grounded-SAM-2 ----------
NEED_GSAM2="false"
if [[ "${FG_DECOUPLE}" == "true" && -z "${EXTERNAL_TRAJ_PT}" && -z "${EXTERNAL_FG_MASK_DIR}" ]]; then
    NEED_GSAM2="true"
fi

if [[ "${NEED_GSAM2}" == "true" ]]; then
    if [[ ! -d "${GSAM2_ROOT}" ]]; then
        echo "[ERROR] Grounded-SAM-2 directory not found: ${GSAM2_ROOT}" >&2
        echo "        Pass --gsam2-root <dir> or disable FG/BG decoupling via --no-fg-decouple." >&2
        exit 1
    fi
    if [[ -z "${GSAM2_PYTHON}" ]]; then
        if "${PYTHON_BIN}" -c "import hydra, iopath, transformers, torch" >/dev/null 2>&1; then
            GSAM2_PYTHON="${PYTHON_BIN}"
        else
            for env_base in "${CONDA_ENV_SEARCH_ROOT}" "${HOME}/miniconda3/envs" "${HOME}/anaconda3/envs" "/opt/conda/envs"; do
                [[ -d "${env_base}" ]] || continue
                for env_name in grounded_sam2 gsam2 sam2 preprocess; do
                    cand_py="${env_base}/${env_name}/bin/python"
                    if [[ -x "${cand_py}" ]] && "${cand_py}" -c "import hydra, iopath, torch" >/dev/null 2>&1; then
                        GSAM2_PYTHON="${cand_py}"
                        echo "[INFO] Auto-detected Grounded-SAM-2 Python at: ${GSAM2_PYTHON}"
                        break 2
                    fi
                done
            done
        fi
    fi
    if [[ -z "${GSAM2_PYTHON}" ]]; then
        echo "[ERROR] Grounded-SAM-2 requires 'hydra-core' and 'iopath' in the active env (${PYTHON_BIN})." >&2
        echo "        Install safely WITHOUT touching PyTorch/transformers/diffusers:" >&2
        echo "          pip install hydra-core iopath" >&2
        echo "        Or pass an existing SAM2 env via --gsam2-python /path/to/env/bin/python," >&2
        echo "        or disable FG/BG decoupling via --no-fg-decouple." >&2
        exit 1
    fi
fi

# ---------- Auto-discover isolated COLMAP / GLOMAP bin without touching trajcrafter env ----------
if [[ -n "${COLMAP_BIN_DIR}" && -d "${COLMAP_BIN_DIR}" ]]; then
    export TRAJ_STAB_COLMAP_BIN_DIR="${COLMAP_BIN_DIR}"
    export PATH="${PATH}:${COLMAP_BIN_DIR}"
fi
if [[ -n "${GLOMAP_BIN_DIR}" && -d "${GLOMAP_BIN_DIR}" ]]; then
    export TRAJ_STAB_GLOMAP_BIN_DIR="${GLOMAP_BIN_DIR}"
    export PATH="${PATH}:${GLOMAP_BIN_DIR}"
fi

# When standalone `glomap` is explicitly requested, prefer a bin directory that contains BOTH
# `colmap` and `glomap` together so their SQLite database schemas are guaranteed compatible.
if [[ -z "${SPARSE_DIR}" && -z "${EXTERNAL_TRAJ_PT}" && "${SFM_BACKEND}" == "glomap" && -z "${TRAJ_STAB_COLMAP_BIN_DIR:-}" && -z "${TRAJ_STAB_GLOMAP_BIN_DIR:-}" ]]; then
    for base in "${CONDA_ENV_SEARCH_ROOT}" "${HOME}/miniconda3/envs" "${HOME}/anaconda3/envs" "/opt/conda/envs"; do
        [[ -d "${base}" ]] || continue
        while IFS= read -r gbin; do
            [[ -n "${gbin}" ]] || continue
            gdir="$(dirname "${gbin}")"
            if [[ -x "${gdir}/colmap" ]]; then
                echo "[INFO] Auto-detected co-located COLMAP+GLOMAP at: ${gdir}"
                export TRAJ_STAB_COLMAP_BIN_DIR="${gdir}"
                export TRAJ_STAB_GLOMAP_BIN_DIR="${gdir}"
                export PATH="${PATH}:${gdir}"
                break 2
            fi
        done < <(find "${base}" -maxdepth 3 -path "*/bin/glomap" -type f 2>/dev/null || true)
    done
fi

if [[ -z "${SPARSE_DIR}" && -z "${EXTERNAL_TRAJ_PT}" && -z "${TRAJ_STAB_COLMAP_BIN_DIR:-}" ]] && ! command -v colmap >/dev/null 2>&1; then
    FOUND_COLMAP=""
    if [[ -d "${CONDA_ENV_SEARCH_ROOT}" ]]; then
        FOUND_COLMAP="$(find "${CONDA_ENV_SEARCH_ROOT}" -maxdepth 3 -path "*/bin/colmap" -type f 2>/dev/null | head -n 1 || true)"
    fi
    if [[ -z "${FOUND_COLMAP}" ]]; then
        for base in "${HOME}/miniconda3/envs" "${HOME}/anaconda3/envs" "/opt/conda/envs"; do
            if [[ -d "${base}" ]]; then
                FOUND_COLMAP="$(find "${base}" -maxdepth 3 -path "*/bin/colmap" -type f 2>/dev/null | head -n 1 || true)"
                [[ -n "${FOUND_COLMAP}" ]] && break
            fi
        done
    fi
    if [[ -n "${FOUND_COLMAP}" ]]; then
        FOUND_DIR="$(dirname "${FOUND_COLMAP}")"
        echo "[INFO] Auto-detected isolated COLMAP at: ${FOUND_COLMAP}"
        export TRAJ_STAB_COLMAP_BIN_DIR="${FOUND_DIR}"
        # Append (never prepend) so the isolated env's python/ffmpeg never shadows the active env.
        export PATH="${PATH}:${FOUND_DIR}"
    else
        echo "[ERROR] 'colmap' not found in PATH or under ${CONDA_ENV_SEARCH_ROOT}." >&2
        echo "        Create an isolated env without touching trajcrafter:" >&2
        echo "        conda create -p ${CONDA_ENV_SEARCH_ROOT}/colmap_env -c conda-forge colmap -y" >&2
        exit 1
    fi
fi

if [[ -z "${SPARSE_DIR}" && -z "${EXTERNAL_TRAJ_PT}" && "${SFM_BACKEND}" == "glomap" && -z "${TRAJ_STAB_GLOMAP_BIN_DIR:-}" ]] && ! command -v glomap >/dev/null 2>&1; then
    FOUND_GLOMAP=""
    if [[ -d "${CONDA_ENV_SEARCH_ROOT}" ]]; then
        FOUND_GLOMAP="$(find "${CONDA_ENV_SEARCH_ROOT}" -maxdepth 3 -path "*/bin/glomap" -type f 2>/dev/null | head -n 1 || true)"
    fi
    if [[ -z "${FOUND_GLOMAP}" ]]; then
        for base in "${HOME}/miniconda3/envs" "${HOME}/anaconda3/envs" "/opt/conda/envs"; do
            if [[ -d "${base}" ]]; then
                FOUND_GLOMAP="$(find "${base}" -maxdepth 3 -path "*/bin/glomap" -type f 2>/dev/null | head -n 1 || true)"
                [[ -n "${FOUND_GLOMAP}" ]] && break
            fi
        done
    fi
    if [[ -n "${FOUND_GLOMAP}" ]]; then
        FOUND_GDIR="$(dirname "${FOUND_GLOMAP}")"
        echo "[INFO] Auto-detected isolated GLOMAP at: ${FOUND_GLOMAP}"
        export TRAJ_STAB_GLOMAP_BIN_DIR="${FOUND_GDIR}"
        export PATH="${PATH}:${FOUND_GDIR}"
    else
        echo "[ERROR] 'glomap' not found in PATH or under ${CONDA_ENV_SEARCH_ROOT}." >&2
        echo "        Pass --glomap-bin <dir>, or use COLMAP's built-in global mapper via --sfm-backend colmap-global." >&2
        exit 1
    fi
fi

# ---------- Prepare output folder names ----------
STAMP="$(date +%Y%m%d_%H%M)"
if [[ -z "${OUT_NAME}" ]]; then
    if [[ -n "${VIDEO_PATH}" ]]; then
        BASE_NAME="$(basename "${VIDEO_PATH}")"
        BASE_NAME="${BASE_NAME%.*}"
        OUT_NAME="${STAMP}_${BASE_NAME}"
    elif [[ -n "${EXTERNAL_TRAJ_PT}" ]]; then
        OUT_NAME="${STAMP}_from_traj"
    else
        OUT_NAME="${STAMP}_from_sparse"
    fi
fi

TRAJ_OUT_DIR="${RESULT_ROOT}/${OUT_NAME}/trajectory"
VIDEO_OUT_ROOT="${RESULT_ROOT}/${OUT_NAME}"
mkdir -p "${TRAJ_OUT_DIR}"

echo "============================================================"
echo " Output Root : ${VIDEO_OUT_ROOT}"
echo " Python      : ${PYTHON_BIN}"
echo " Config      : ${CONFIG_PATH}"
echo " SfM Backend : ${SFM_BACKEND}"
echo " Stab Type   : ${STAB_TYPE}"
echo " Backend     : ${INPAINT_BACKEND}"
echo " Out Max Res : ${OUT_MAX_RES}"
echo " Crop Ratio  : ${CROP_RATIO}"
if [[ "${FG_DECOUPLE}" == "true" ]]; then
    echo " FG Decouple : on (prompt=\"${FG_PROMPT}\", prewarp_erase=$( [[ "${NO_PREWARP_FG_ERASE}" == "true" ]] && echo "off" || echo "on" ), border_backend=${BORDER_INPAINT_BACKEND}, min_area=${FG_MIN_AREA_RATIO})"
    echo " GroundSAM2  : ${GSAM2_ROOT} (max_side=${GSAM2_MAX_SIDE}, python=${GSAM2_PYTHON:-auto})"
    if [[ "${NO_MATANYONE}" != "true" && -n "${MATANYONE_ROOT}" ]]; then
        echo " MatAnyone   : ${MATANYONE_ROOT} (ckpt=${MATANYONE_CKPT:-auto}, max_size=${MATANYONE_MAX_SIZE}, min_area=${MATANYONE_MIN_AREA_RATIO})"
    else
        echo " MatAnyone   : off (using tight ${FG_MATTE_RADIUS}px Guided-Filter matting)"
    fi
else
    echo " FG Decouple : off"
fi
echo " FG Protect  : $( [[ "${NO_FG_PROTECT}" == "true" ]] && echo "off" || echo "on (gap=${FG_DEPTH_GAP})" )"
if [[ -n "${EXTERNAL_TRAJ_PT}" ]]; then
    echo " Resume Traj : ${EXTERNAL_TRAJ_PT}"
fi
if [[ "${INPAINT_BACKEND}" == "diffueraser" ]]; then
    echo " DiffuEraser : ${DIFFUERASER_ROOT} (ckpt=${DIFFUERASER_CKPT}, max_size=${DIFFUERASER_MAX_IMG_SIZE}, dilate=${DIFFUERASER_MASK_DILATION}, core=${DIFFUERASER_CHUNK_CORE}, ctx=${DIFFUERASER_CHUNK_CONTEXT}, python=${DIFFUERASER_PYTHON:-auto})"
    if [[ -n "${DIFFUERASER_WEIGHTS_DIR}" ]]; then
        echo " DE Weights  : ${DIFFUERASER_WEIGHTS_DIR}"
    fi
elif [[ "${INPAINT_BACKEND}" == "propainter" ]]; then
    echo " ProPainter  : ${PROPAINTER_ROOT} (scale=${PROPAINTER_SCALE}, dilate=${PROPAINTER_MASK_DILATE}, core=${PROPAINTER_CHUNK_CORE}, ctx=${PROPAINTER_CHUNK_CONTEXT})"
fi
echo " GPU         : ${GPU_ID}"
echo "============================================================"

# ---------- Step 1: Extract & stabilize camera trajectory ----------
if [[ -n "${EXTERNAL_TRAJ_PT}" ]]; then
    TRAJ_PT="${EXTERNAL_TRAJ_PT}"
    if [[ ! -f "${TRAJ_PT}" ]]; then
        echo "[ERROR] --traj-pt file not found: ${TRAJ_PT}" >&2
        exit 1
    fi
    echo "[Step 1/2] Skipping COLMAP & trajectory fitting (reusing ${TRAJ_PT})."
else
    TRAJ_CMD=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/stabilize_trajectory.py"
        --out_dir "${TRAJ_OUT_DIR}"
        --config "${CONFIG_PATH}"
        --sfm_backend "${SFM_BACKEND}"
        --device cpu
    )

    if [[ -n "${SPARSE_DIR}" ]]; then
        TRAJ_CMD+=(--sparse "${SPARSE_DIR}")
        if [[ -n "${IMAGE_DIR}" ]]; then
            TRAJ_CMD+=(--image_dir "${IMAGE_DIR}")
        fi
    else
        TRAJ_CMD+=(--video "${VIDEO_PATH}" --stride "${EXTRACT_STRIDE}")
    fi

    if [[ "${FG_DECOUPLE}" == "true" ]]; then
        if [[ -n "${EXTERNAL_FG_MASK_DIR}" ]]; then
            TRAJ_CMD+=(--fg_mask_dir "${EXTERNAL_FG_MASK_DIR}")
        else
            TRAJ_CMD+=(
                --enable_fg_seg
                --gsam2_root "${GSAM2_ROOT}"
                --gsam2_prompt "${FG_PROMPT}"
                --gsam2_step "${GSAM2_STEP}"
                --gsam2_box_threshold "${GSAM2_BOX_THRESH}"
                --gsam2_text_threshold "${GSAM2_TEXT_THRESH}"
                --gsam2_max_side "${GSAM2_MAX_SIDE}"
                --colmap_mask_dilate_px "${COLMAP_MASK_DILATE}"
            )
            if [[ -n "${GSAM2_PYTHON}" ]]; then
                TRAJ_CMD+=(--gsam2_python "${GSAM2_PYTHON}")
            fi
            if [[ -n "${GSAM2_RUNNER}" ]]; then
                TRAJ_CMD+=(--gsam2_runner "${GSAM2_RUNNER}")
            fi
            if [[ -n "${GSAM2_CKPT_DIR}" && -d "${GSAM2_CKPT_DIR}" ]]; then
                TRAJ_CMD+=(--gsam2_ckpt_dir "${GSAM2_CKPT_DIR}")
            fi
            if [[ -n "${GSAM2_CHECKPOINT}" ]]; then
                TRAJ_CMD+=(--gsam2_checkpoint "${GSAM2_CHECKPOINT}")
            fi
            if [[ -n "${GSAM2_CONFIG}" ]]; then
                TRAJ_CMD+=(--gsam2_config "${GSAM2_CONFIG}")
            fi
            if [[ -n "${GSAM2_GROUNDING_MODEL}" ]]; then
                TRAJ_CMD+=(--gsam2_grounding_model_id "${GSAM2_GROUNDING_MODEL}")
            fi
        fi
    fi

    echo "[Step 1/2] Generating stabilized camera trajectory (sfm=${SFM_BACKEND}, fg_seg=${FG_DECOUPLE})..."
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${TRAJ_CMD[@]}"

    TRAJ_PT="${TRAJ_OUT_DIR}/trajectorycrafter_poses.pt"
    if [[ ! -f "${TRAJ_PT}" ]]; then
        echo "[ERROR] Expected trajectory bundle not found: ${TRAJ_PT}" >&2
        exit 1
    fi
fi

if [[ "${TRAJ_ONLY}" == "true" ]]; then
    echo "[DONE] --traj-only set. Stabilized trajectory saved to: ${TRAJ_OUT_DIR}"
    exit 0
fi

# ---------- Step 2: Run 3D warp + hole inpainting (--mode stabilize) ----------
TC_CMD=(
    "${PYTHON_BIN}" "${TC_ROOT}/inference.py"
    --mode stabilize
    --inpaint_backend "${INPAINT_BACKEND}"
    --crop_ratio "${CROP_RATIO}"
    --out_max_res "${OUT_MAX_RES}"
    --fg_depth_gap "${FG_DEPTH_GAP}"
    --flying_pixel_thresh "${FLYING_PIXEL_THRESH}"
    --depth_vae_chunk_size "${DEPTH_VAE_CHUNK}"
    --diffueraser_root "${DIFFUERASER_ROOT}"
    --diffueraser_ckpt "${DIFFUERASER_CKPT}"
    --diffueraser_max_img_size "${DIFFUERASER_MAX_IMG_SIZE}"
    --diffueraser_mask_dilation "${DIFFUERASER_MASK_DILATION}"
    --diffueraser_border_mask_dilation "${DIFFUERASER_BORDER_MASK_DILATION}"
    --border_inpaint_backend "${BORDER_INPAINT_BACKEND}"
    --diffueraser_subvideo_length "${DIFFUERASER_SUBVIDEO_LEN}"
    --diffueraser_neighbor_length "${DIFFUERASER_NEIGHBOR_LEN}"
    --diffueraser_ref_stride "${DIFFUERASER_REF_STRIDE}"
    --diffueraser_chunk_core "${DIFFUERASER_CHUNK_CORE}"
    --diffueraser_chunk_context "${DIFFUERASER_CHUNK_CONTEXT}"
    --propainter_root "${PROPAINTER_ROOT}"
    --propainter_scale "${PROPAINTER_SCALE}"
    --propainter_mask_dilate "${PROPAINTER_MASK_DILATE}"
    --propainter_subvideo_length "${PROPAINTER_SUBVIDEO_LEN}"
    --propainter_neighbor_length "${PROPAINTER_NEIGHBOR_LEN}"
    --propainter_ref_stride "${PROPAINTER_REF_STRIDE}"
    --propainter_chunk_core "${PROPAINTER_CHUNK_CORE}"
    --propainter_chunk_context "${PROPAINTER_CHUNK_CONTEXT}"
    --traj_pt "${TRAJ_PT}"
    --out_dir "${VIDEO_OUT_ROOT}"
    --exp_name "video_${STAB_TYPE}"
    --stab_type "${STAB_TYPE}"
    --start_frame "${START_FRAME}"
    --chunk_overlap "${CHUNK_OVERLAP}"
    --fps "${VIDEO_FPS}"
    --low_gpu_memory_mode "${LOW_VRAM}"
    --cpu_offload "${CPU_OFFLOAD}"
    --model_name "${CKPT_DIR}/CogVideoX-Fun-V1.1-5b-InP"
    --transformer_path "${CKPT_DIR}/TrajectoryCrafter"
    --unet_path "${CKPT_DIR}/DepthCrafter"
    --pre_train_path "${CKPT_DIR}/stable-video-diffusion-img2vid-xt"
    --blip_path "${CKPT_DIR}/blip2-opt-2.7b"
)

if [[ -n "${VIDEO_PATH}" ]]; then
    TC_CMD+=(--source_video "${VIDEO_PATH}")
fi
if [[ -n "${IMAGE_DIR}" ]]; then
    TC_CMD+=(--image_dir "${IMAGE_DIR}")
fi
if [[ -n "${NUM_FRAMES}" ]]; then
    TC_CMD+=(--num_frames "${NUM_FRAMES}")
fi
if [[ -n "${GUIDANCE_SCALE}" ]]; then
    TC_CMD+=(--diffusion_guidance_scale "${GUIDANCE_SCALE}")
fi
if [[ "${PER_CHUNK_PROMPT}" == "true" ]]; then
    TC_CMD+=(--per_chunk_prompt)
fi
if [[ "${NO_COLOR_MATCH}" == "true" ]]; then
    TC_CMD+=(--no_color_match)
fi
if [[ "${PROPAINTER_FP32}" == "true" ]]; then
    TC_CMD+=(--propainter_fp32)
fi
if [[ -n "${DIFFUERASER_PYTHON}" ]]; then
    TC_CMD+=(--diffueraser_python "${DIFFUERASER_PYTHON}")
fi
if [[ -n "${DIFFUERASER_WEIGHTS_DIR}" ]]; then
    TC_CMD+=(--diffueraser_weights_dir "${DIFFUERASER_WEIGHTS_DIR}")
fi
if [[ "${DIFFUERASER_NO_BLEND}" == "true" ]]; then
    TC_CMD+=(--diffueraser_no_blend)
fi
if [[ "${NO_PREWARP_FG_ERASE}" == "true" ]]; then
    TC_CMD+=(--no_prewarp_fg_erase)
fi
if [[ -n "${DIFFUERASER_BG_PROMPT}" ]]; then
    TC_CMD+=(--diffueraser_prompt "${DIFFUERASER_BG_PROMPT}")
fi
if [[ -n "${DIFFUERASER_CFG}" ]]; then
    TC_CMD+=(--diffueraser_guidance_scale "${DIFFUERASER_CFG}")
fi
if [[ "${AUTO_BG_PROMPT}" == "true" ]]; then
    TC_CMD+=(--auto_bg_prompt)
fi
if [[ "${NO_AUTO_BG_PROMPT}" == "true" ]]; then
    TC_CMD+=(--no_auto_bg_prompt)
fi
if [[ "${ONION_PEEL_PRIOR}" == "true" ]]; then
    TC_CMD+=(--onion_peel_prior)
fi
if [[ "${NO_ONION_PEEL_PRIOR}" == "true" ]]; then
    TC_CMD+=(--no_onion_peel_prior)
fi
if [[ "${FLOW_ONLY_MASK}" == "true" ]]; then
    TC_CMD+=(--flow_only_mask)
fi
if [[ "${NO_FLOW_ONLY_MASK}" == "true" ]]; then
    TC_CMD+=(--no_flow_only_mask)
fi
if [[ "${MULTIFRAME_BG_FILL}" == "true" ]]; then
    TC_CMD+=(--multiframe_bg_fill)
fi
if [[ "${NO_MULTIFRAME_BG_FILL}" == "true" ]]; then
    TC_CMD+=(--no_multiframe_bg_fill)
fi
if [[ "${POISSON_BLEND}" == "true" ]]; then
    TC_CMD+=(--poisson_blend)
fi
if [[ "${NO_POISSON_BLEND}" == "true" ]]; then
    TC_CMD+=(--no_poisson_blend)
fi
TC_CMD+=(--blend_dilate_px "${BLEND_DILATE}" --blend_feather_px "${BLEND_FEATHER}")
if [[ "${NO_BLEND}" == "true" ]]; then
    TC_CMD+=(--no_blend)
fi
if [[ "${KEEP_INTERMEDIATE}" == "true" ]]; then
    TC_CMD+=(--keep_intermediate --keep_chunks)
fi
if [[ "${NO_FG_PROTECT}" == "true" ]]; then
    TC_CMD+=(--no_fg_protect)
fi
if [[ "${NO_PREFILL_PINHOLES}" == "true" ]]; then
    TC_CMD+=(--no_prefill_pinholes)
fi
if [[ "${NO_BICUBIC_REFINE}" == "true" ]]; then
    TC_CMD+=(--no_bicubic_refine)
fi
if [[ "${FG_DECOUPLE}" != "true" ]]; then
    TC_CMD+=(--no_fg_decouple)
else
    TC_CMD+=(
        --fg_bg_dilate_px "${FG_BG_DILATE}"
        --fg_shadow_px "${FG_SHADOW_PX}"
        --fg_matte_radius "${FG_MATTE_RADIUS}"
        --fg_occl_depth_margin "${FG_OCCL_MARGIN}"
        --fg_min_area_ratio "${FG_MIN_AREA_RATIO}"
        --fg_max_local_depth_ratio "${FG_MAX_LOCAL_DEPTH_RATIO}"
    )
    if [[ -n "${EXTERNAL_FG_MASK_DIR}" ]]; then
        TC_CMD+=(--fg_mask_dir "${EXTERNAL_FG_MASK_DIR}")
    fi
    if [[ "${NO_MATANYONE}" == "true" ]]; then
        TC_CMD+=(--no_matanyone)
    elif [[ -n "${MATANYONE_ROOT}" ]]; then
        TC_CMD+=(--matanyone_root "${MATANYONE_ROOT}" --matanyone_max_size "${MATANYONE_MAX_SIZE}" --matanyone_min_area_ratio "${MATANYONE_MIN_AREA_RATIO}")
        if [[ -n "${MATANYONE_PYTHON}" ]]; then
            TC_CMD+=(--matanyone_python "${MATANYONE_PYTHON}")
        fi
        if [[ -n "${MATANYONE_CKPT}" ]]; then
            TC_CMD+=(--matanyone_ckpt "${MATANYONE_CKPT}")
        fi
    fi
fi
if [[ -n "${DEPTH_WINDOW_SIZE}" ]]; then
    TC_CMD+=(--window_size "${DEPTH_WINDOW_SIZE}")
fi
if [[ -n "${DEPTH_OVERLAP}" ]]; then
    TC_CMD+=(--overlap "${DEPTH_OVERLAP}")
fi
if [[ "${RENDER_ONLY}" == "true" ]]; then
    TC_CMD+=(--render_only)
fi

echo "[Step 2/2] Running 3D warp + ${INPAINT_BACKEND} inpainting (--mode stabilize)..."
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${TC_CMD[@]}"

# ---------- Auto-clean temporary frame image folders & COLMAP workspace after final video ----------
if [[ "${KEEP_INTERMEDIATE}" != "true" && "${RENDER_ONLY}" != "true" && -z "${SPARSE_DIR}" && -z "${EXTERNAL_TRAJ_PT}" ]]; then
    SFM_WORK_DIR="${TRAJ_OUT_DIR}/sfm_work"
    if [[ -d "${SFM_WORK_DIR}" ]]; then
        echo "[Cleanup] Removing temporary frame images & COLMAP workspace: ${SFM_WORK_DIR}"
        rm -rf "${SFM_WORK_DIR}"
    fi
    for tmp_mask_dir in "${TRAJ_OUT_DIR}/fg_masks" "${TRAJ_OUT_DIR}/fg_instance_ids"; do
        if [[ -d "${tmp_mask_dir}" ]]; then
            echo "[Cleanup] Removing temporary foreground mask folder: ${tmp_mask_dir}"
            rm -rf "${tmp_mask_dir}"
        fi
    done
fi

echo "============================================================"
echo "[ALL DONE] (backend=${INPAINT_BACKEND}, sfm=${SFM_BACKEND}, fg_decouple=${FG_DECOUPLE}, crop_ratio=${CROP_RATIO})"
echo "  Trajectory    : ${TRAJ_OUT_DIR}"
echo "  Blended (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen_blended.mp4"
if [[ "${FG_DECOUPLE}" == "true" ]]; then
    if [[ "${NO_PREWARP_FG_ERASE}" != "true" && "${INPAINT_BACKEND}" != "diffusion" ]]; then
        echo "  Prewarp Clean : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/src_bg_clean.mp4"
    fi
    echo "  Static BG (HD): ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/bg_clean.mp4"
    echo "  FG Only (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/fg_only.mp4"
fi
echo "  Raw Inpaint   : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen.mp4"
echo "  Compare (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/viz_blended.mp4"
if [[ -n "${VIDEO_PATH}" ]]; then
    echo "  With Audio    : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen_blended_with_audio.mp4"
fi
echo "============================================================"
