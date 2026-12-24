from demo import TrajCrafter
import os
from datetime import datetime
import argparse
import torch


def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"yes", "true", "t", "y", "1"}:
        return True
    if s in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


def get_parser():
    parser = argparse.ArgumentParser()

    ## general
    parser.add_argument('--video_path', type=str, help='Input path')
    parser.add_argument(
        '--out_dir', type=str, default='./experiments/', help='Output dir'
    )
    parser.add_argument(
        '--device', type=str, default='cuda:0', help='The device to use'
    )
    parser.add_argument(
        '--exp_name',
        type=str,
        default=None,
        help='Experiment name, use video file name by default',
    )
    parser.add_argument(
        '--seed', type=int, default=43, help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--video_length', type=int, default=49, help='Length of the video frames'
    )
    parser.add_argument('--fps', type=int, default=10, help='Fps for saved video')
    parser.add_argument(
        '--stride', type=int, default=1, help='Sampling stride for input video'
    )
    parser.add_argument('--server_name', type=str, help='Server IP address')

    ## render
    parser.add_argument(
        '--radius_scale',
        type=float,
        default=1.0,
        help='Scale factor for the spherical radius',
    )
    parser.add_argument('--camera', type=str, default='traj', help='traj or target')
    parser.add_argument(
        '--mode',
        type=str,
        default='gradual',
        help='gradual, bullet, direct, zoom, or stabilize',
    )
    parser.add_argument(
        '--mask', action='store_true', default=False, help='Clean the pcd if true'
    )
    parser.add_argument(
        '--traj_txt',
        type=str,
        help="Required for 'traj' camera, a txt file that specify camera trajectory",
    )
    parser.add_argument(
        '--target_pose',
        nargs=5,
        type=float,
        help="Required for 'target' mode, specify target camera pose, <theta phi r x y>",
    )
    parser.add_argument(
        '--near', type=float, default=0.0001, help='Near clipping plane distance'
    )
    parser.add_argument(
        '--far', type=float, default=10000.0, help='Far clipping plane distance'
    )
    parser.add_argument('--anchor_idx', type=int, default=0, help='One GT frame')

    ## diffusion
    parser.add_argument(
        '--low_gpu_memory_mode',
        type=str2bool,
        default=False,
        help='Enable low GPU memory mode',
    )
    # parser.add_argument('--model_name', type=str, default='checkpoints/CogVideoX-Fun-V1.1-5b-InP', help='Path to the model')
    parser.add_argument(
        '--model_name',
        type=str,
        default='alibaba-pai/CogVideoX-Fun-V1.1-5b-InP',
        help='Path to the model',
    )
    parser.add_argument(
        '--sampler_name',
        type=str,
        choices=["Euler", "Euler A", "DPM++", "PNDM", "DDIM_Cog", "DDIM_Origin"],
        default='DDIM_Origin',
        help='Choose the sampler',
    )
    # parser.add_argument('--transformer_path', type=str, default='checkpoints/TrajectoryCrafter/crosstransformer', help='Path to the pretrained transformer model')
    parser.add_argument(
        '--transformer_path',
        type=str,
        default="TrajectoryCrafter/TrajectoryCrafter",
        help='Path to the pretrained transformer model',
    )
    parser.add_argument(
        '--sample_size',
        type=int,
        nargs=2,
        default=None,
        help='Sample size as [height, width] (defaults to [384, 672], or portrait-aware in stabilize mode)',
    )
    parser.add_argument(
        '--diffusion_guidance_scale',
        type=float,
        default=None,
        help='Guidance scale for inference (defaults to 3.0 in stabilize mode, 6.0 otherwise)',
    )
    parser.add_argument(
        '--diffusion_inference_steps',
        type=int,
        default=50,
        help='Number of inference steps',
    )
    parser.add_argument(
        '--prompt', type=str, default=None, help='Prompt for video generation'
    )
    parser.add_argument(
        '--negative_prompt',
        type=str,
        default="The video is not of a high quality, it has a low resolution. Watermark present in each frame. The background is solid. Strange body and strange trajectory. Distortion.",
        help='Negative prompt for video generation',
    )
    parser.add_argument(
        '--refine_prompt',
        type=str,
        default=None,
        help='Prompt suffix (defaults to empty in stabilize mode to avoid brightening dark footage)',
    )
    parser.add_argument('--blip_path', type=str, default="Salesforce/blip2-opt-2.7b")

    ## depth
    # parser.add_argument('--unet_path', type=str, default='checkpoints/DepthCrafter', help='Path to the UNet model')
    parser.add_argument(
        '--unet_path',
        type=str,
        default="tencent/DepthCrafter",
        help='Path to the UNet model',
    )

    # parser.add_argument('--pre_train_path', type=str, default='checkpoints/stable-video-diffusion-img2vid-xt', help='Path to the pre-trained model')
    parser.add_argument(
        '--pre_train_path',
        type=str,
        default="stabilityai/stable-video-diffusion-img2vid-xt",
        help='Path to the pre-trained model',
    )
    parser.add_argument(
        '--cpu_offload', type=str, default='model', help='CPU offload strategy'
    )
    parser.add_argument(
        '--depth_inference_steps', type=int, default=5, help='Number of inference steps'
    )
    parser.add_argument(
        '--depth_guidance_scale',
        type=float,
        default=1.0,
        help='Guidance scale for inference',
    )
    parser.add_argument(
        '--window_size', type=int, default=110, help='Window size for processing'
    )
    parser.add_argument(
        '--overlap', type=int, default=25, help='Overlap size for processing'
    )
    parser.add_argument(
        '--max_res', type=int, default=1024, help='Maximum resolution for processing'
    )

    ## stabilize mode (full-video stabilization using StabiGS trajectory)
    parser.add_argument(
        '--traj_pt',
        type=str,
        default=None,
        help='Path to trajectorycrafter_poses.pt generated by traj_stabilizer/stabilize_trajectory.py',
    )
    parser.add_argument(
        '--stable_traj_json',
        type=str,
        default=None,
        help='Alternative to --traj_pt: path to stable_poses.json (requires --colmap_sparse if c2w_src absent)',
    )
    parser.add_argument(
        '--colmap_sparse',
        type=str,
        default=None,
        help='COLMAP sparse/0 directory (used with --stable_traj_json)',
    )
    parser.add_argument(
        '--image_dir',
        type=str,
        default=None,
        help='Directory of aligned/undistorted frames (optional if stored inside --traj_pt)',
    )
    parser.add_argument(
        '--source_video',
        type=str,
        default=None,
        help='Optional original video file for auto-detecting FPS and muxing original audio',
    )
    parser.add_argument(
        '--stab_type',
        type=str,
        default='6dof',
        choices=['6dof', 'rotation_only'],
        help="Stabilization mode: '6dof' (COLMAP-aligned depth warp + bicubic refine) or 'rotation_only' (depth-free Homography Bicubic warp)",
    )
    parser.add_argument(
        '--start_frame',
        type=int,
        default=0,
        help='Start frame index in stabilized trajectory (default: 0)',
    )
    parser.add_argument(
        '--num_frames',
        type=int,
        default=None,
        help='Number of frames to generate in stabilize mode (default: None = full video)',
    )
    parser.add_argument(
        '--chunk_overlap',
        type=int,
        default=9,
        help='Overlapping frames between 49-frame sliding windows (recommended 4m+1, e.g. 9 or 13)',
    )
    parser.add_argument(
        '--proc_width',
        type=int,
        default=None,
        help='Depth/warp processing width (multiple of 64; auto 1024 landscape / 576 portrait)',
    )
    parser.add_argument(
        '--proc_height',
        type=int,
        default=None,
        help='Depth/warp processing height (multiple of 64; auto 576 landscape / 1024 portrait)',
    )
    parser.add_argument(
        '--no_fill_missing_frames',
        action='store_true',
        default=False,
        help='Disable automatic SE(3) interpolation for frames missed by COLMAP',
    )
    parser.add_argument(
        '--render_only',
        action='store_true',
        default=False,
        help='Stop after depth estimation and point-cloud warping to preview input/render/mask.mp4',
    )
    parser.add_argument(
        '--no_resume',
        action='store_true',
        default=False,
        help='Recompute all chunks instead of resuming from saved chunks/chunk_*.pt cache',
    )
    parser.add_argument(
        '--per_chunk_prompt',
        action='store_true',
        default=False,
        help='Re-run BLIP-2 captioning independently on every 49-frame chunk (default: single global prompt for consistent exposure)',
    )
    parser.add_argument(
        '--no_color_match',
        action='store_true',
        default=False,
        help='Disable per-frame luminance/color calibration against valid projected pixels',
    )
    parser.add_argument(
        '--keep_chunks',
        action='store_true',
        default=False,
        help='Keep intermediate chunks/chunk_*.pt cache files after completion (deleted by default to save disk)',
    )
    parser.add_argument(
        '--blend_dilate_px',
        type=int,
        default=1,
        help='Background-only hole dilation radius (px) before mask-feathered blending into gen_blended.mp4 (default: 1)',
    )
    parser.add_argument(
        '--blend_feather_px',
        type=int,
        default=3,
        help='Outward Gaussian feather radius (px) into background side for seamless mask blending (default: 3)',
    )
    parser.add_argument(
        '--out_max_res',
        type=int,
        default=1280,
        help='Max output/warp long edge in stabilize mode (e.g. 1280=720p, 1920=1080p, 0=match proc_width/height)',
    )
    parser.add_argument(
        '--fg_depth_gap',
        type=float,
        default=0.18,
        help='Relative depth gap to protect closer foreground objects from hole dilation/feathering (default: 0.18)',
    )
    parser.add_argument(
        '--no_fg_protect',
        action='store_true',
        default=False,
        help='Disable depth-gated foreground contour protection during mask dilation and blending',
    )
    parser.add_argument(
        '--no_prefill_pinholes',
        action='store_true',
        default=False,
        help='Disable continuous-surface isolated micro-pinhole prefilling after 3D warping',
    )
    parser.add_argument(
        '--no_bicubic_refine',
        action='store_true',
        default=False,
        help='Disable depth-consistent backward bicubic refinement in 6dof warping',
    )
    parser.add_argument(
        '--flying_pixel_thresh',
        type=float,
        default=0.08,
        help='Relative log-depth slope threshold for filtering flying pixels before 6dof warping (0=disable, default: 0.08)',
    )
    parser.add_argument(
        '--depth_vae_chunk_size',
        type=int,
        default=0,
        help='Override DepthCrafter VAE encode/decode frame chunk size (0 = auto 2 in low VRAM else 4)',
    )
    parser.add_argument(
        '--no_blend',
        action='store_true',
        default=False,
        help='Skip generating high-resolution mask-feathered gen_blended.mp4 and viz_blended.mp4',
    )
    parser.add_argument(
        '--inpaint_backend',
        type=str,
        default='diffueraser',
        choices=['diffueraser', 'propainter', 'diffusion'],
        help="Hole-inpainting backend for stabilize mode: 'diffueraser' (default, diffusion video inpainting), 'propainter', or 'diffusion' (legacy 5B CogVideoX)",
    )
    parser.add_argument(
        '--diffueraser_root',
        type=str,
        default='/Data/yanjiahui/datasets/TrajectoryCrafter/DiffuEraser',
        help='Path to DiffuEraser repository root containing diffueraser/diffueraser.py and weights/',
    )
    parser.add_argument(
        '--diffueraser_python',
        type=str,
        default=None,
        help='Optional Python executable for DiffuEraser subprocess (defaults to current interpreter)',
    )
    parser.add_argument(
        '--diffueraser_weights_dir',
        type=str,
        default=None,
        help='Optional directory containing DiffuEraser weights subfolders (diffuEraser, stable-diffusion-v1-5, sd-vae-ft-mse, PCM_Weights, propainter)',
    )
    parser.add_argument(
        '--diffueraser_ckpt',
        type=str,
        default='2-Step',
        help="DiffuEraser PCM checkpoint preset (default: '2-Step' matching official run_diffueraser.py; e.g. '2-Step', '4-Step', 'Normal CFG 4-Step')",
    )
    parser.add_argument(
        '--diffueraser_max_img_size',
        type=int,
        default=960,
        help='DiffuEraser max_img_size long edge for attempt 1 (default: 960 matching official run_diffueraser.py; auto-falls back on OOM)',
    )
    parser.add_argument(
        '--diffueraser_mask_dilation',
        type=int,
        default=8,
        help='DiffuEraser mask_dilation_iter for person erasure (default: 8 matching official run_diffueraser.py to cleanly remove subject rim & foot shadows)',
    )
    parser.add_argument(
        '--diffueraser_border_mask_dilation',
        type=int,
        default=4,
        help='DiffuEraser mask_dilation_iter for Stage 2 outer-border-only fill after pre-warp person erasure (default: 4 matching upstream diffueraser.py)',
    )
    parser.add_argument(
        '--no_prewarp_fg_erase',
        action='store_true',
        default=False,
        help='Disable Stage 1 pre-warp official full-people erasure (fall back to legacy single-pass post-warp erasure)',
    )
    parser.add_argument(
        '--border_inpaint_backend',
        type=str,
        default='same',
        choices=['same', 'diffueraser', 'propainter'],
        help="Stage 2 outer-border-only inpainting backend after pre-warp person erasure: 'same' (default, matches --inpaint_backend), 'diffueraser', or 'propainter'",
    )
    parser.add_argument(
        '--diffueraser_subvideo_length',
        type=int,
        default=50,
        help='DiffuEraser ProPainter-prior subvideo_length for attempt 1 (default: 50 matching official run_diffueraser.py)',
    )
    parser.add_argument(
        '--diffueraser_neighbor_length',
        type=int,
        default=10,
        help='DiffuEraser ProPainter-prior neighbor_length for attempt 1 (default: 10)',
    )
    parser.add_argument(
        '--diffueraser_ref_stride',
        type=int,
        default=10,
        help='DiffuEraser ProPainter-prior ref_stride for attempt 1 (default: 10)',
    )
    parser.add_argument(
        '--diffueraser_chunk_core',
        type=int,
        default=150,
        help='Outer chunk core frame count for long-video DiffuEraser inference (default: 150)',
    )
    parser.add_argument(
        '--diffueraser_chunk_context',
        type=int,
        default=16,
        help='Symmetric context frames on each side of a DiffuEraser chunk for temporal continuity (default: 16)',
    )
    parser.add_argument(
        '--diffueraser_no_blend',
        action='store_true',
        default=False,
        help='Disable DiffuEraser internal 21x21 Gaussian mask blending (default: enabled matching official run_diffueraser.py)',
    )
    parser.add_argument(
        '--onion_peel_prior',
        action='store_true',
        default=False,
        help='Opt-in experimental 3x3 valid-edge onion-peel prior replacement on ProPainter dead-zones (default: off = official ProPainter)',
    )
    parser.add_argument(
        '--no_onion_peel_prior',
        action='store_true',
        default=False,
        help='Explicitly disable 3x3 onion-peel prior replacement (already off by default)',
    )
    parser.add_argument(
        '--flow_only_mask',
        action='store_true',
        default=False,
        help='Opt-in experimental ProPainter flow-only dead-zone handoff (default: off = official full mask)',
    )
    parser.add_argument(
        '--no_flow_only_mask',
        action='store_true',
        default=False,
        help='Explicitly disable ProPainter flow-only dead-zone handoff (already off by default)',
    )
    parser.add_argument(
        '--diffueraser_prompt',
        type=str,
        default=None,
        help='Optional manual background prompt for DiffuEraser (default: empty matching official run_diffueraser.py)',
    )
    parser.add_argument(
        '--diffueraser_negative_prompt',
        type=str,
        default='person, people, human, man, woman, pedestrian, silhouette, shadow, white fog, haze, blurry, out of focus, artifacts',
        help='Negative prompt for DiffuEraser when CFG > 1.0',
    )
    parser.add_argument(
        '--diffueraser_guidance_scale',
        type=float,
        default=None,
        help='Override DiffuEraser CFG guidance_scale (default: 0.0 matching official run_diffueraser.py)',
    )
    parser.add_argument(
        '--auto_bg_prompt',
        action='store_true',
        default=False,
        help='Opt-in automatic BLIP-2 pure-background prompt generation for DiffuEraser (default: off = official empty prompt)',
    )
    parser.add_argument(
        '--no_auto_bg_prompt',
        action='store_true',
        default=False,
        help='Explicitly disable automatic BLIP-2 pure-background prompt generation (already off by default)',
    )
    parser.add_argument(
        '--multiframe_bg_fill',
        action='store_true',
        default=False,
        help='Opt-in experimental multi-frame 3D depth backfill before inpainting (default: off to avoid depth-parallax seams)',
    )
    parser.add_argument(
        '--no_multiframe_bg_fill',
        action='store_true',
        default=False,
        help='Explicitly disable multi-frame 3D temporal static background backfill (already off by default)',
    )
    parser.add_argument(
        '--poisson_blend',
        action='store_true',
        default=False,
        help='Opt-in zero-expansion Harmonic/Poisson seamless blending for bg_clean.mp4 (default: off = official soft feather)',
    )
    parser.add_argument(
        '--no_poisson_blend',
        action='store_true',
        default=False,
        help='Explicitly disable Harmonic/Poisson seamless blending (already off by default)',
    )
    parser.add_argument(
        '--crop_ratio',
        type=float,
        default=0.0,
        help='Optional center-crop ratio in [0.0, 0.4] applied to warped frames/masks before inpainting (default: 0.0)',
    )
    parser.add_argument(
        '--propainter_root',
        type=str,
        default='/Data/yanjiahui/datasets/TrajectoryCrafter/ProPainter',
        help='Path to ProPainter repository root containing inference_propainter.py and weights/',
    )
    parser.add_argument(
        '--propainter_scale',
        type=float,
        default=1.0,
        help='Initial ProPainter processing resolution scale relative to inpaint base resolution (default: 1.0)',
    )
    parser.add_argument(
        '--propainter_mask_dilate',
        type=int,
        default=2,
        help='Depth-safe binary hole mask dilation radius (px) before sending to ProPainter (default: 2)',
    )
    parser.add_argument(
        '--propainter_subvideo_length',
        type=int,
        default=40,
        help='ProPainter --subvideo_length for first attempt (default: 40)',
    )
    parser.add_argument(
        '--propainter_neighbor_length',
        type=int,
        default=10,
        help='ProPainter --neighbor_length for first attempt (default: 10)',
    )
    parser.add_argument(
        '--propainter_ref_stride',
        type=int,
        default=10,
        help='ProPainter --ref_stride for first attempt (default: 10)',
    )
    parser.add_argument(
        '--propainter_chunk_core',
        type=int,
        default=100,
        help='Outer chunk core frame count for long-video ProPainter inference (default: 100)',
    )
    parser.add_argument(
        '--propainter_chunk_context',
        type=int,
        default=12,
        help='Symmetric context frames on each side of a ProPainter chunk for temporal flow continuity (default: 12)',
    )
    parser.add_argument(
        '--propainter_fp32',
        action='store_true',
        default=False,
        help='Disable --fp16 when calling ProPainter (default uses --fp16)',
    )
    parser.add_argument(
        '--keep_intermediate',
        action='store_true',
        default=False,
        help='Keep temporary ProPainter chunk directories and diffusion chunk caches after finish',
    )
    parser.add_argument(
        '--fg_mask_dir',
        type=str,
        default=None,
        help='Directory of aligned foreground binary masks (auto-loaded from --traj_pt if generated by Grounded-SAM-2)',
    )
    parser.add_argument(
        '--fg_instance_dir',
        type=str,
        default=None,
        help='Optional directory of aligned foreground continuous instance ID .npy masks (auto-loaded from --traj_pt)',
    )
    parser.add_argument(
        '--no_fg_decouple',
        action='store_true',
        default=False,
        help='Disable layered foreground-background decoupled stabilization even when foreground masks exist',
    )
    parser.add_argument(
        '--fg_bg_dilate_px',
        type=int,
        default=0,
        help='Dilation radius (px) around foreground mask removed from static background before warping (default: 0; DiffuEraser applies official mask_dilation_iter=8 internally)',
    )
    parser.add_argument(
        '--fg_shadow_px',
        type=int,
        default=0,
        help='Downward foot contact-shadow removal & soft transfer band height in px (0=disable for zero outward hole expansion, default: 0)',
    )
    parser.add_argument(
        '--fg_matte_radius',
        type=int,
        default=2,
        help='RGB Guided-Filter trimap matting radius (px) for foreground edge alpha refinement when MatAnyone is off (default: 2)',
    )
    parser.add_argument(
        '--fg_occl_depth_margin',
        type=float,
        default=0.25,
        help='Relative depth margin for closer static objects occluding dynamic foreground (0=disable, default: 0.25)',
    )
    parser.add_argument(
        '--fg_min_area_ratio',
        type=float,
        default=0.0,
        help='Minimum mean screen-area ratio for a SAM2 instance to be decoupled as foreground (default: 0.0 = keep ALL SAM2 people)',
    )
    parser.add_argument(
        '--fg_max_local_depth_ratio',
        type=float,
        default=0.0,
        help='Maximum depth ratio (instance / surrounding static background) to decouple as foreground (default: 0.0 = keep ALL SAM2 people including distant passersby)',
    )
    parser.add_argument(
        '--matanyone_min_area_ratio',
        type=float,
        default=0.005,
        help='Minimum screen-area ratio for running MatAnyone on an instance; smaller distant subjects automatically use fast tight 2px Guided Filter (default: 0.005)',
    )
    parser.add_argument(
        '--matanyone_root',
        type=str,
        default=None,
        help='Optional path to pq-yang/MatAnyone repository for hair-strand video alpha matting',
    )
    parser.add_argument(
        '--matanyone_python',
        type=str,
        default=None,
        help='Optional Python executable for MatAnyone subprocess (defaults to current interpreter)',
    )
    parser.add_argument(
        '--matanyone_ckpt',
        type=str,
        default=None,
        help='Optional explicit MatAnyone checkpoint path (matanyone.pth / matanyone2.pth)',
    )
    parser.add_argument(
        '--matanyone_max_size',
        type=int,
        default=1080,
        help='Max short-side resolution passed to MatAnyone --max_size (default: 1080)',
    )
    parser.add_argument(
        '--no_matanyone',
        action='store_true',
        default=False,
        help='Disable MatAnyone even if --matanyone_root is provided (use tightened 2px Guided Filter)',
    )

    return parser


if __name__ == "__main__":
    parser = get_parser()  # infer config.py
    opts = parser.parse_args()
    opts.weight_dtype = torch.bfloat16
    if opts.diffusion_guidance_scale is None:
        opts.diffusion_guidance_scale = 3.0 if opts.mode == 'stabilize' else 6.0
    if opts.refine_prompt is None:
        opts.refine_prompt = (
            ""
            if opts.mode == 'stabilize'
            else ". The video is of high quality, and the view is very clear. High quality, masterpiece, best quality, highres, ultra-detailed, fantastic."
        )
    if opts.mode != 'stabilize' and opts.sample_size is None:
        opts.sample_size = [384, 672]
    if opts.exp_name is None:
        prefix = datetime.now().strftime("%Y%m%d_%H%M")
        name_source = (
            opts.video_path
            or opts.source_video
            or opts.traj_pt
            or opts.stable_traj_json
            or 'run'
        )
        stem = os.path.splitext(os.path.basename(name_source))[0]
        opts.exp_name = f'{prefix}_{stem}'
    opts.save_dir = os.path.join(opts.out_dir, opts.exp_name)
    os.makedirs(opts.save_dir, exist_ok=True)
    pvd = TrajCrafter(opts)
    if opts.mode == 'gradual':
        pvd.infer_gradual(opts)
    elif opts.mode == 'direct':
        pvd.infer_direct(opts)
    elif opts.mode == 'bullet':
        pvd.infer_bullet(opts)
    elif opts.mode == 'zoom':
        pvd.infer_zoom(opts)
    elif opts.mode == 'stabilize':
        pvd.infer_stabilize(opts)
    else:
        raise ValueError(f"Unsupported --mode: {opts.mode!r}")