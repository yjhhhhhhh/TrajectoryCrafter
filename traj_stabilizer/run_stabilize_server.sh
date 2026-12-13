#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-click server script: Video -> StabiGS Trajectory Stabilization -> TrajectoryCrafter
#
# Examples:
#   # 1. Full end-to-end stabilization from a raw shaky video:
#   bash traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/test.mp4
#
#   # 2. Only generate stabilized camera trajectory (no diffusion):
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --traj-only
#
#   # 3. Preview depth + point-cloud stabilized render.mp4 quickly (no diffusion):
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --render-only
#
#   # 4. Reuse an existing COLMAP sparse/0 (skip frame extraction & COLMAP):
#   bash traj_stabilizer/run_stabilize_server.sh --sparse /path/to/sparse/0 --image-dir /path/to/images
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------- Server paths (edit once if needed) ----------
DATA_ROOT="/Data/yanjiahui/datasets/TrajectoryCrafter"
RESULT_ROOT="/Data/yanjiahui/results/TrajectoryCrafter"
CKPT_DIR="${DATA_ROOT}/checkpoints"
CONDA_ENV_SEARCH_ROOT="/Data/yanjiahui/conda_envs"

export HF_HOME="${DATA_ROOT}/hf_cache"
export TORCH_HOME="${DATA_ROOT}/hf_cache"

# Optional: manually pin a COLMAP bin directory (leave empty for auto-discovery)
COLMAP_BIN_DIR=""

# ---------- Default runtime parameters ----------
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG_PATH="${SCRIPT_DIR}/configs/pspline_global.yaml"
STAB_TYPE="6dof"              # "6dof" or "rotation_only"
SFM_BACKEND="auto"            # "auto", "colmap", "glomap", or "colmap-global"
LOW_VRAM="True"               # "True" recommended for 24GB GPUs
CPU_OFFLOAD="sequential"      # "sequential", "model", or "none"
START_FRAME="0"
NUM_FRAMES=""                 # empty = process all frames (uses 49-frame sliding window if >49)
CHUNK_OVERLAP="9"
VIDEO_FPS="30"
EXTRACT_STRIDE="1"
GUIDANCE_SCALE=""             # empty = use stabilize default (3.0)
PER_CHUNK_PROMPT="false"
NO_COLOR_MATCH="false"
KEEP_INTERMEDIATE="false"     # false = auto-delete extracted/undistorted frame images & sfm_work after finish
BLEND_DILATE="4"
BLEND_FEATHER="8"
NO_BLEND="false"

VIDEO_PATH=""
SPARSE_DIR=""
IMAGE_DIR=""
OUT_NAME=""
TRAJ_ONLY="false"
RENDER_ONLY="false"

usage() {
    cat <<EOF
Usage:
  bash traj_stabilizer/run_stabilize_server.sh <video.mp4> [options]
  bash traj_stabilizer/run_stabilize_server.sh --sparse <sparse/0> --image-dir <images> [options]

Options:
  --traj-only                 Stop after generating stabilized trajectory package
  --render-only               Run trajectory + DepthCrafter + point-cloud warp only (fast preview)
  --stab-type <mode>          6dof (default) or rotation_only
  --config <yaml>             Trajectory config YAML (default: configs/pspline_global.yaml)
  --sfm-backend <backend>     auto | colmap | glomap | colmap-global (default: auto)
  --start-frame <int>         Start frame index for TrajectoryCrafter (default: 0)
  --num-frames <int>          Number of frames to process (default: all frames)
  --stride <int>              Frame extraction stride from video (default: 1)
  --fps <int>                 Output video FPS (default: 30)
  --cfg <float>               Override diffusion guidance scale (default: 3.0 in stabilize mode)
  --per-chunk-prompt          Generate a separate BLIP-2 prompt for every 49-frame chunk
  --no-color-match            Disable luminance/color flicker calibration
  --blend-dilate <px>         Hole dilation px for high-res gen_blended.mp4 (default: 4)
  --blend-feather <px>        Outward feather radius px for gen_blended.mp4 (default: 8)
  --no-blend                  Skip generating high-res mask-feathered gen_blended.mp4
  --keep-intermediate         Keep temporary extracted/undistorted frame images, sfm_work, and chunk caches
  --gpu <id>                  CUDA_VISIBLE_DEVICES id (default: 0)
  --out-name <name>           Custom experiment folder name under ${RESULT_ROOT}
  --colmap-bin <dir>          Directory containing colmap binary
  -h, --help                  Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --video)            VIDEO_PATH="$2"; shift 2 ;;
        --sparse)           SPARSE_DIR="$2"; shift 2 ;;
        --image-dir)        IMAGE_DIR="$2"; shift 2 ;;
        --traj-only)        TRAJ_ONLY="true"; shift ;;
        --render-only)      RENDER_ONLY="true"; shift ;;
        --stab-type)        STAB_TYPE="$2"; shift 2 ;;
        --config)           CONFIG_PATH="$2"; shift 2 ;;
        --sfm-backend)      SFM_BACKEND="$2"; shift 2 ;;
        --start-frame)      START_FRAME="$2"; shift 2 ;;
        --num-frames)       NUM_FRAMES="$2"; shift 2 ;;
        --stride)           EXTRACT_STRIDE="$2"; shift 2 ;;
        --fps)              VIDEO_FPS="$2"; shift 2 ;;
        --cfg)              GUIDANCE_SCALE="$2"; shift 2 ;;
        --per-chunk-prompt) PER_CHUNK_PROMPT="true"; shift ;;
        --no-color-match)   NO_COLOR_MATCH="true"; shift ;;
        --blend-dilate)     BLEND_DILATE="$2"; shift 2 ;;
        --blend-feather)    BLEND_FEATHER="$2"; shift 2 ;;
        --no-blend)         NO_BLEND="true"; shift ;;
        --keep-intermediate) KEEP_INTERMEDIATE="true"; shift ;;
        --gpu)              GPU_ID="$2"; shift 2 ;;
        --out-name)         OUT_NAME="$2"; shift 2 ;;
        --colmap-bin)       COLMAP_BIN_DIR="$2"; shift 2 ;;
        -h|--help)          usage; exit 0 ;;
        -*)                 echo "Unknown option: $1" >&2; usage; exit 1 ;;
        *)
            if [[ -z "${VIDEO_PATH}" ]]; then
                VIDEO_PATH="$1"
            else
                echo "Unexpected positional argument: $1" >&2; usage; exit 1
            fi
            shift ;;
    esac
done

if [[ -z "${VIDEO_PATH}" && -z "${SPARSE_DIR}" ]]; then
    echo "Error: Please pass a video file or --sparse <sparse/0>." >&2
    usage
    exit 1
fi

# Pin the active Python interpreter (e.g. trajcrafter conda env) before discovering COLMAP.
PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
    echo "[ERROR] No python executable found in PATH." >&2
    exit 1
fi

# ---------- Auto-discover isolated COLMAP / GLOMAP bin without touching trajcrafter env ----------
if [[ -n "${COLMAP_BIN_DIR}" && -d "${COLMAP_BIN_DIR}" ]]; then
    export TRAJ_STAB_COLMAP_BIN_DIR="${COLMAP_BIN_DIR}"
    export PATH="${PATH}:${COLMAP_BIN_DIR}"
fi

if [[ -z "${SPARSE_DIR}" && -z "${TRAJ_STAB_COLMAP_BIN_DIR:-}" ]] && ! command -v colmap >/dev/null 2>&1; then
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

# ---------- Prepare output folder names ----------
STAMP="$(date +%Y%m%d_%H%M)"
if [[ -z "${OUT_NAME}" ]]; then
    if [[ -n "${VIDEO_PATH}" ]]; then
        BASE_NAME="$(basename "${VIDEO_PATH}")"
        BASE_NAME="${BASE_NAME%.*}"
        OUT_NAME="${STAMP}_${BASE_NAME}"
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
echo " Stab Type   : ${STAB_TYPE}"
echo " GPU         : ${GPU_ID}"
echo "============================================================"

# ---------- Step 1: Extract & stabilize camera trajectory ----------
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

echo "[Step 1/2] Generating stabilized camera trajectory..."
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${TRAJ_CMD[@]}"

TRAJ_PT="${TRAJ_OUT_DIR}/trajectorycrafter_poses.pt"
if [[ ! -f "${TRAJ_PT}" ]]; then
    echo "[ERROR] Expected trajectory bundle not found: ${TRAJ_PT}" >&2
    exit 1
fi

if [[ "${TRAJ_ONLY}" == "true" ]]; then
    echo "[DONE] --traj-only set. Stabilized trajectory saved to: ${TRAJ_OUT_DIR}"
    exit 0
fi

# ---------- Step 2: Run native TrajectoryCrafter (--mode stabilize) ----------
TC_CMD=(
    "${PYTHON_BIN}" "${TC_ROOT}/inference.py"
    --mode stabilize
    --traj_pt "${TRAJ_PT}"
    --out_dir "${VIDEO_OUT_ROOT}"
    --exp_name "video_${STAB_TYPE}"
    --stab_type "${STAB_TYPE}"
    --start_frame "${START_FRAME}"
    --chunk_overlap "${CHUNK_OVERLAP}"
    --fps "${VIDEO_FPS}"
    --mask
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
TC_CMD+=(--blend_dilate_px "${BLEND_DILATE}" --blend_feather_px "${BLEND_FEATHER}")
if [[ "${NO_BLEND}" == "true" ]]; then
    TC_CMD+=(--no_blend)
fi
if [[ "${KEEP_INTERMEDIATE}" == "true" ]]; then
    TC_CMD+=(--keep_chunks)
fi
if [[ "${RENDER_ONLY}" == "true" ]]; then
    TC_CMD+=(--render_only)
fi

echo "[Step 2/2] Running native TrajectoryCrafter (--mode stabilize)..."
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${TC_CMD[@]}"

# ---------- Auto-clean temporary frame image folders & COLMAP workspace after final video ----------
if [[ "${KEEP_INTERMEDIATE}" != "true" && "${RENDER_ONLY}" != "true" && -z "${SPARSE_DIR}" ]]; then
    SFM_WORK_DIR="${TRAJ_OUT_DIR}/sfm_work"
    if [[ -d "${SFM_WORK_DIR}" ]]; then
        echo "[Cleanup] Removing temporary frame images & COLMAP workspace: ${SFM_WORK_DIR}"
        rm -rf "${SFM_WORK_DIR}"
    fi
fi

echo "============================================================"
echo "[ALL DONE]"
echo "  Trajectory    : ${TRAJ_OUT_DIR}"
echo "  Blended (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen_blended.mp4"
echo "  Diffusion     : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen.mp4"
echo "  Compare (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/viz_blended.mp4"
echo "============================================================"
