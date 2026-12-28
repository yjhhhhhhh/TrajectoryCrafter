#!/usr/bin/env bash
# Reproduce 20261223_1152_walk using the original trajectory and SAM2 instances.
# Usage: bash traj_stabilizer/run_walk.sh v1|v2|v2.1|v2.2|v4 [gpu_id]
set -euo pipefail
extra=()
ckpt="Normal CFG 4-Step"
prompt_args=(--bg-prompt "a van parked on the side of a street, clean empty background, natural realistic texture, sharp focus, photorealistic, no people")
core=120
case "${1:-}" in
    v1) sampling=legacy ;;
    v2) sampling=premultiplied ;;
    v2.1|v2.2|v4) sampling=premultiplied
          # Limit cached 720p frames to 96 including context on the 24 GiB GPU.
          core=64
          extra=(--diffueraser-ff-chunking --diffueraser-strict-resolution) ;;
    *) echo "Expected v1, v2, v2.1, v2.2 or v4" >&2; exit 2 ;;
esac
if [[ "$1" == v2.2 ]]; then
    ckpt="4-Step"
    prompt_args=(--no-auto-bg-prompt --diffueraser-cfg 0)
elif [[ "$1" == v4 ]]; then
    extra+=(--visible-bg-only)
fi
echo "Walk $1 foreground sampling: $sampling"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root=/Data/yanjiahui/results/TrajectoryCrafter
traj="$root/20261222_1819_walk/trajectory"
video=/Data/yanjiahui/datasets/TrajectoryCrafter/vivo/walk.mp4
name="$(date +%Y%m%d_%H%M%S)_walk_$1"
for input in "$video" "$traj/trajectorycrafter_poses.pt" "$traj/fg_masks" "$traj/fg_instance_ids"; do
    [[ -e "$input" ]] || { echo "Missing walk input: $input" >&2; exit 1; }
done
mkdir "$root/$name"
exec bash "$script_dir/run_stabilize_server.sh" "$video" \
    --traj-pt "$traj/trajectorycrafter_poses.pt" --out-name "$name" --gpu "${2:-0}" \
    --fg-sampling "$sampling" \
    "${extra[@]}" \
    --stab-type 6dof --crop-ratio 0 --out-max-res 1280 --flying-pixel-thresh 0.08 \
    --fg-bg-dilate 3 --fg-shadow-px 0 --fg-min-area 0.005 --fg-max-depth-ratio 0.8 \
    --no-multiframe-bg-fill --inpaint-backend diffueraser \
    --diffueraser-ckpt "$ckpt" --diffueraser-max-img-size 1280 \
    --diffueraser-mask-dilation 0 --diffueraser-subvideo-length 32 \
    --diffueraser-chunk-core "$core" --diffueraser-chunk-context 16 \
    "${prompt_args[@]}"
