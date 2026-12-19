#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-click server script: Video -> StabiGS Trajectory Stabilization -> 3D Warp -> ProPainter / Diffusion
#
# Examples:
#   # 1. Default (ProPainter pure hole-inpainting, fast & sharp HD):
#   bash traj_stabilizer/run_stabilize_server.sh /Data/yanjiahui/datasets/TrajectoryCrafter/videos/test.mp4
#
#   # 2. Severe walking/running shake (mild 6% center crop before ProPainter):
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --crop-ratio 0.06
#
#   # 3. Switch back to legacy 5B TrajectoryCrafter diffusion backend:
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --inpaint-backend diffusion
#
#   # 4. Only generate stabilized camera trajectory (no warping / inpainting):
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --traj-only
#
#   # 5. Preview depth + point-cloud stabilized render.mp4 quickly:
#   bash traj_stabilizer/run_stabilize_server.sh /path/to/test.mp4 --render-only
#
#   # 6. Reuse an existing COLMAP sparse/0 (skip frame extraction & COLMAP):
#   bash traj_stabilizer/run_stabilize_server.sh --sparse /path/to/sparse/0 --image-dir /path/to/images
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------- Server paths (edit once if needed) ----------
DATA_ROOT="/Data/yanjiahui/datasets/TrajectoryCrafter"
RESULT_ROOT="/Data/yanjiahui/results/TrajectoryCrafter"
CKPT_DIR="${DATA_ROOT}/checkpoints"
PROPAINTER_ROOT="${DATA_ROOT}/ProPainter"
CONDA_ENV_SEARCH_ROOT="/Data/yanjiahui/conda_envs"

export HF_HOME="${DATA_ROOT}/hf_cache"
export TORCH_HOME="${DATA_ROOT}/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Optional: manually pin a COLMAP bin directory (leave empty for auto-discovery)
COLMAP_BIN_DIR=""

# ---------- Default runtime parameters ----------
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG_PATH="${SCRIPT_DIR}/configs/pspline_global.yaml"
STAB_TYPE="6dof"              # "6dof" or "rotation_only"
SFM_BACKEND="auto"            # "auto", "colmap", "glomap", or "colmap-global"
INPAINT_BACKEND="propainter"  # "propainter" (default, fast & sharp) or "diffusion" (legacy 5B)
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
  --inpaint-backend <name>        propainter (default) or diffusion (legacy 5B CogVideoX)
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
  --sfm-backend <backend>         auto | colmap | glomap | colmap-global (default: auto)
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
  --keep-intermediate             Keep temporary extracted frames, sfm_work, ProPainter tmp & chunk caches
  --gpu <id>                      CUDA_VISIBLE_DEVICES id (default: 0)
  --out-name <name>               Custom experiment folder name under ${RESULT_ROOT}
  --colmap-bin <dir>              Directory containing colmap binary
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

if [[ "${INPAINT_BACKEND}" != "propainter" && "${INPAINT_BACKEND}" != "diffusion" ]]; then
    echo "[ERROR] Invalid --inpaint-backend: '${INPAINT_BACKEND}' (must be 'propainter' or 'diffusion')." >&2
    exit 1
fi

if [[ "${INPAINT_BACKEND}" == "propainter" && "${TRAJ_ONLY}" != "true" && "${RENDER_ONLY}" != "true" ]]; then
    if [[ ! -f "${PROPAINTER_ROOT}/inference_propainter.py" ]]; then
        echo "[ERROR] ProPainter inference script not found: ${PROPAINTER_ROOT}/inference_propainter.py" >&2
        echo "        Place ProPainter at ${PROPAINTER_ROOT} or override via --propainter-root <dir>." >&2
        exit 1
    fi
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
echo " Stab Type   : ${STAB_TYPE}"
echo " Backend     : ${INPAINT_BACKEND}"
echo " Out Max Res : ${OUT_MAX_RES}"
echo " Crop Ratio  : ${CROP_RATIO}"
echo " FG Protect  : $( [[ "${NO_FG_PROTECT}" == "true" ]] && echo "off" || echo "on (gap=${FG_DEPTH_GAP})" )"
if [[ -n "${EXTERNAL_TRAJ_PT}" ]]; then
    echo " Resume Traj : ${EXTERNAL_TRAJ_PT}"
fi
if [[ "${INPAINT_BACKEND}" == "propainter" ]]; then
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

    echo "[Step 1/2] Generating stabilized camera trajectory..."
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
fi

echo "============================================================"
echo "[ALL DONE] (backend=${INPAINT_BACKEND}, crop_ratio=${CROP_RATIO})"
echo "  Trajectory    : ${TRAJ_OUT_DIR}"
echo "  Blended (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen_blended.mp4"
echo "  Raw Inpaint   : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen.mp4"
echo "  Compare (HD)  : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/viz_blended.mp4"
if [[ -n "${VIDEO_PATH}" ]]; then
    echo "  With Audio    : ${VIDEO_OUT_ROOT}/video_${STAB_TYPE}/gen_blended_with_audio.mp4"
fi
echo "============================================================"
