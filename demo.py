import gc
import json
import os
import shutil
from pathlib import Path
import torch
from models.infer import DepthCrafterDemo
import numpy as np
from transformers import T5EncoderModel
from omegaconf import OmegaConf
from PIL import Image
from models.crosstransformer3d import CrossTransformer3DModel
from models.autoencoder_magvit import AutoencoderKLCogVideoX
from models.pipeline_trajectorycrafter import TrajCrafter_Pipeline
from models.diffueraser_runner import DiffuEraserRunConfig, run_diffueraser_inpainting
from models.propainter_runner import ProPainterRunConfig, run_propainter_inpainting
from models.matanyone_runner import MatAnyoneError, MatAnyoneRunConfig, run_matanyone_alpha_matting
from models.stabilize_utils import (
    aggregate_multiframe_static_background,
    align_disparity_to_colmap,
    blend_warped_with_inpaint,
    build_background_only_caption_image,
    build_bg_exclusion_and_shadow_masks,
    build_hybrid_reference,
    center_crop_and_resize_video,
    compute_chunk_windows,
    compute_flying_pixel_mask,
    cosine_blend_weights,
    downsample_masked_video_and_mask,
    estimate_smoothed_foreground_depths,
    filter_foreground_instances,
    inpaint_background_depth_under_masks,
    load_aligned_frames,
    load_foreground_masks,
    load_stabilized_pose_data,
    match_color_and_luminance,
    mux_source_audio,
    pad_chunk_to_cogvideo_length,
    prefill_micro_pinholes,
    probe_video_fps,
    sanitize_background_prompt,
    scale_intrinsics,
    upsample_depth_edge_aware,
    warp_and_composite_foreground_layer,
    warp_frame_homography_bicubic,
)
from models.utils import *
from diffusers import (
    AutoencoderKL,
    CogVideoXDDIMScheduler,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    PNDMScheduler,
)
from transformers import AutoProcessor, Blip2ForConditionalGeneration


class TrajCrafter:
    def __init__(self, opts, gradio=False):
        self.funwarp = Warper(device=opts.device)
        if getattr(opts, "mode", None) == "stabilize" and not gradio:
            # Staged lazy loading in infer_stabilize keeps peak VRAM/RAM minimal on 24GB GPUs.
            self.depth_estimater = None
            self.caption_processor = None
            self.captioner = None
            self.pipeline = None
            return
        # self.depth_estimater = VDADemo(pre_train_path=opts.pre_train_path_vda,device=opts.device)
        self.depth_estimater = DepthCrafterDemo(
            unet_path=opts.unet_path,
            pre_train_path=opts.pre_train_path,
            cpu_offload=opts.cpu_offload,
            device=opts.device,
        )
        self.caption_processor = AutoProcessor.from_pretrained(opts.blip_path)
        self.captioner = Blip2ForConditionalGeneration.from_pretrained(
            opts.blip_path, torch_dtype=torch.float16
        ).to(opts.device)
        self.setup_diffusion(opts)
        if gradio:
            if opts.sample_size is None:
                opts.sample_size = [384, 672]
            if opts.diffusion_guidance_scale is None:
                opts.diffusion_guidance_scale = 6.0
            if opts.refine_prompt is None:
                opts.refine_prompt = ". The video is of high quality, and the view is very clear. High quality, masterpiece, best quality, highres, ultra-detailed, fantastic."
            self.opts = opts

    def infer_gradual(self, opts):
        frames = read_video_frames(
            opts.video_path, opts.video_length, opts.stride, opts.max_res
        )
        prompt = self.get_caption(opts, frames[opts.video_length // 2])
        # depths= self.depth_estimater.infer(frames, opts.near, opts.far).to(opts.device)
        depths = self.depth_estimater.infer(
            frames,
            opts.near,
            opts.far,
            opts.depth_inference_steps,
            opts.depth_guidance_scale,
            window_size=opts.window_size,
            overlap=opts.overlap,
        ).to(opts.device)
        frames = (
            torch.from_numpy(frames).permute(0, 3, 1, 2).to(opts.device) * 2.0 - 1.0
        )  # 49 576 1024 3 -> 49 3 576 1024, [-1,1]
        assert frames.shape[0] == opts.video_length
        pose_s, pose_t, K = self.get_poses(opts, depths, num_frames=opts.video_length)
        warped_images = []
        masks = []
        for i in tqdm(range(opts.video_length)):
            warped_frame2, mask2, warped_depth2, flow12 = self.funwarp.forward_warp(
                frames[i : i + 1],
                None,
                depths[i : i + 1],
                pose_s[i : i + 1],
                pose_t[i : i + 1],
                K[i : i + 1],
                None,
                opts.mask,
                twice=False,
            )
            warped_images.append(warped_frame2)
            masks.append(mask2)
        cond_video = (torch.cat(warped_images) + 1.0) / 2.0
        cond_masks = torch.cat(masks)

        frames = F.interpolate(
            frames, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_video = F.interpolate(
            cond_video, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_masks = F.interpolate(cond_masks, size=opts.sample_size, mode='nearest')
        save_video(
            (frames.permute(0, 2, 3, 1) + 1.0) / 2.0,
            os.path.join(opts.save_dir, 'input.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_video.permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'render.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_masks.repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'mask.mp4'),
            fps=opts.fps,
        )

        frames = (frames.permute(1, 0, 2, 3).unsqueeze(0) + 1.0) / 2.0
        frames_ref = frames[:, :, :10, :, :]
        cond_video = cond_video.permute(1, 0, 2, 3).unsqueeze(0)
        cond_masks = (1.0 - cond_masks.permute(1, 0, 2, 3).unsqueeze(0)) * 255.0
        generator = torch.Generator(device=opts.device).manual_seed(opts.seed)

        del self.depth_estimater
        del self.caption_processor
        del self.captioner
        gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            sample = self.pipeline(
                prompt,
                num_frames=opts.video_length,
                negative_prompt=opts.negative_prompt,
                height=opts.sample_size[0],
                width=opts.sample_size[1],
                generator=generator,
                guidance_scale=opts.diffusion_guidance_scale,
                num_inference_steps=opts.diffusion_inference_steps,
                video=cond_video,
                mask_video=cond_masks,
                reference=frames_ref,
            ).videos
        save_video(
            sample[0].permute(1, 2, 3, 0),
            os.path.join(opts.save_dir, 'gen.mp4'),
            fps=opts.fps,
        )

        viz = True
        if viz:
            tensor_left = frames[0].to(opts.device)
            tensor_right = sample[0].to(opts.device)
            interval = torch.ones(
                3, tensor_left.shape[1], tensor_left.shape[2], 30
            ).to(opts.device)
            result = torch.cat((tensor_left, interval, tensor_right), dim=3)
            result_reverse = torch.flip(result, dims=[1])
            final_result = torch.cat((result, result_reverse[:, 1:, :, :]), dim=1)
            save_video(
                final_result.permute(1, 2, 3, 0),
                os.path.join(opts.save_dir, 'viz.mp4'),
                fps=opts.fps * 2,
            )

    def infer_direct(self, opts):
        opts.cut = 20
        frames = read_video_frames(
            opts.video_path, opts.video_length, opts.stride, opts.max_res
        )
        prompt = self.get_caption(opts, frames[opts.video_length // 2])
        # depths= self.depth_estimater.infer(frames, opts.near, opts.far).to(opts.device)
        depths = self.depth_estimater.infer(
            frames,
            opts.near,
            opts.far,
            opts.depth_inference_steps,
            opts.depth_guidance_scale,
            window_size=opts.window_size,
            overlap=opts.overlap,
        ).to(opts.device)
        frames = (
            torch.from_numpy(frames).permute(0, 3, 1, 2).to(opts.device) * 2.0 - 1.0
        )  # 49 576 1024 3 -> 49 3 576 1024, [-1,1]
        assert frames.shape[0] == opts.video_length
        pose_s, pose_t, K = self.get_poses(opts, depths, num_frames=opts.cut)

        warped_images = []
        masks = []
        for i in tqdm(range(opts.video_length)):
            if i < opts.cut:
                warped_frame2, mask2, warped_depth2, flow12 = self.funwarp.forward_warp(
                    frames[0:1],
                    None,
                    depths[0:1],
                    pose_s[0:1],
                    pose_t[i : i + 1],
                    K[0:1],
                    None,
                    opts.mask,
                    twice=False,
                )
                warped_images.append(warped_frame2)
                masks.append(mask2)
            else:
                warped_frame2, mask2, warped_depth2, flow12 = self.funwarp.forward_warp(
                    frames[i - opts.cut : i - opts.cut + 1],
                    None,
                    depths[i - opts.cut : i - opts.cut + 1],
                    pose_s[0:1],
                    pose_t[-1:],
                    K[0:1],
                    None,
                    opts.mask,
                    twice=False,
                )
                warped_images.append(warped_frame2)
                masks.append(mask2)
        cond_video = (torch.cat(warped_images) + 1.0) / 2.0
        cond_masks = torch.cat(masks)
        frames = F.interpolate(
            frames, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_video = F.interpolate(
            cond_video, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_masks = F.interpolate(cond_masks, size=opts.sample_size, mode='nearest')
        save_video(
            (frames[: opts.video_length - opts.cut].permute(0, 2, 3, 1) + 1.0) / 2.0,
            os.path.join(opts.save_dir, 'input.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_video[opts.cut :].permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'render.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_masks[opts.cut :].repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'mask.mp4'),
            fps=opts.fps,
        )
        frames = (frames.permute(1, 0, 2, 3).unsqueeze(0) + 1.0) / 2.0
        frames_ref = frames[:, :, :10, :, :]
        cond_video = cond_video.permute(1, 0, 2, 3).unsqueeze(0)
        cond_masks = (1.0 - cond_masks.permute(1, 0, 2, 3).unsqueeze(0)) * 255.0
        generator = torch.Generator(device=opts.device).manual_seed(opts.seed)

        del self.depth_estimater
        del self.caption_processor
        del self.captioner
        gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            sample = self.pipeline(
                prompt,
                num_frames=opts.video_length,
                negative_prompt=opts.negative_prompt,
                height=opts.sample_size[0],
                width=opts.sample_size[1],
                generator=generator,
                guidance_scale=opts.diffusion_guidance_scale,
                num_inference_steps=opts.diffusion_inference_steps,
                video=cond_video,
                mask_video=cond_masks,
                reference=frames_ref,
            ).videos
        save_video(
            sample[0].permute(1, 2, 3, 0)[opts.cut :],
            os.path.join(opts.save_dir, 'gen.mp4'),
            fps=opts.fps,
        )

        viz = True
        if viz:
            tensor_left = frames[0][:, : opts.video_length - opts.cut, ...].to(
                opts.device
            )
            tensor_right = sample[0][:, opts.cut :, ...].to(opts.device)
            interval = torch.ones(
                3, tensor_left.shape[1], tensor_left.shape[2], 30
            ).to(opts.device)
            result = torch.cat((tensor_left, interval, tensor_right), dim=3)
            result_reverse = torch.flip(result, dims=[1])
            final_result = torch.cat((result, result_reverse[:, 1:, :, :]), dim=1)
            save_video(
                final_result.permute(1, 2, 3, 0),
                os.path.join(opts.save_dir, 'viz.mp4'),
                fps=opts.fps * 2,
            )

    def infer_bullet(self, opts):
        frames = read_video_frames(
            opts.video_path, opts.video_length, opts.stride, opts.max_res
        )
        prompt = self.get_caption(opts, frames[opts.video_length // 2])
        # depths= self.depth_estimater.infer(frames, opts.near, opts.far).to(opts.device)
        depths = self.depth_estimater.infer(
            frames,
            opts.near,
            opts.far,
            opts.depth_inference_steps,
            opts.depth_guidance_scale,
            window_size=opts.window_size,
            overlap=opts.overlap,
        ).to(opts.device)

        frames = (
            torch.from_numpy(frames).permute(0, 3, 1, 2).to(opts.device) * 2.0 - 1.0
        )  # 49 576 1024 3 -> 49 3 576 1024, [-1,1]
        assert frames.shape[0] == opts.video_length
        pose_s, pose_t, K = self.get_poses(opts, depths, num_frames=opts.video_length)

        warped_images = []
        masks = []
        for i in tqdm(range(opts.video_length)):
            warped_frame2, mask2, warped_depth2, flow12 = self.funwarp.forward_warp(
                frames[-1:],
                None,
                depths[-1:],
                pose_s[0:1],
                pose_t[i : i + 1],
                K[0:1],
                None,
                opts.mask,
                twice=False,
            )
            warped_images.append(warped_frame2)
            masks.append(mask2)
        cond_video = (torch.cat(warped_images) + 1.0) / 2.0
        cond_masks = torch.cat(masks)
        frames = F.interpolate(
            frames, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_video = F.interpolate(
            cond_video, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_masks = F.interpolate(cond_masks, size=opts.sample_size, mode='nearest')
        save_video(
            (frames.permute(0, 2, 3, 1) + 1.0) / 2.0,
            os.path.join(opts.save_dir, 'input.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_video.permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'render.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_masks.repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'mask.mp4'),
            fps=opts.fps,
        )
        frames = (frames.permute(1, 0, 2, 3).unsqueeze(0) + 1.0) / 2.0
        frames_ref = frames[:, :, -10:, :, :]
        cond_video = cond_video.permute(1, 0, 2, 3).unsqueeze(0)
        cond_masks = (1.0 - cond_masks.permute(1, 0, 2, 3).unsqueeze(0)) * 255.0
        generator = torch.Generator(device=opts.device).manual_seed(opts.seed)

        del self.depth_estimater
        del self.caption_processor
        del self.captioner
        gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            sample = self.pipeline(
                prompt,
                num_frames=opts.video_length,
                negative_prompt=opts.negative_prompt,
                height=opts.sample_size[0],
                width=opts.sample_size[1],
                generator=generator,
                guidance_scale=opts.diffusion_guidance_scale,
                num_inference_steps=opts.diffusion_inference_steps,
                video=cond_video,
                mask_video=cond_masks,
                reference=frames_ref,
            ).videos
        save_video(
            sample[0].permute(1, 2, 3, 0),
            os.path.join(opts.save_dir, 'gen.mp4'),
            fps=opts.fps,
        )

        viz = True
        if viz:
            tensor_left = frames[0].to(opts.device)
            tensor_left_full = torch.cat(
                [tensor_left, tensor_left[:, -1:, :, :].repeat(1, 48, 1, 1)], dim=1
            )
            tensor_right = sample[0].to(opts.device)
            tensor_right_full = torch.cat(
                [tensor_left, tensor_right[:, 1:, :, :]], dim=1
            )
            interval = torch.ones(3, 49 * 2 - 1, 384, 30).to(opts.device)
            result = torch.cat((tensor_left_full, interval, tensor_right_full), dim=3)
            result_reverse = torch.flip(result, dims=[1])
            final_result = torch.cat((result, result_reverse[:, 1:, :, :]), dim=1)
            save_video(
                final_result.permute(1, 2, 3, 0),
                os.path.join(opts.save_dir, 'viz.mp4'),
                fps=opts.fps * 4,
            )

    def infer_zoom(self, opts):
        frames = read_video_frames(
            opts.video_path, opts.video_length, opts.stride, opts.max_res
        )
        prompt = self.get_caption(opts, frames[opts.video_length // 2])
        # depths= self.depth_estimater.infer(frames, opts.near, opts.far).to(opts.device)
        depths = self.depth_estimater.infer(
            frames,
            opts.near,
            opts.far,
            opts.depth_inference_steps,
            opts.depth_guidance_scale,
            window_size=opts.window_size,
            overlap=opts.overlap,
        ).to(opts.device)
        frames = (
            torch.from_numpy(frames).permute(0, 3, 1, 2).to(opts.device) * 2.0 - 1.0
        )  # 49 576 1024 3 -> 49 3 576 1024, [-1,1]
        assert frames.shape[0] == opts.video_length
        pose_s, pose_t, K = self.get_poses_f(opts, depths, num_frames=opts.video_length, f_new=250)

        warped_images = []
        masks = []
        for i in tqdm(range(opts.video_length)):
            warped_frame2, mask2, warped_depth2, flow12 = self.funwarp.forward_warp(
                frames[i : i + 1],
                None,
                depths[i : i + 1],
                pose_s[i : i + 1],
                pose_t[i : i + 1],
                K[0 : 1],
                K[i : i + 1],
                opts.mask,
                twice=False,
            )
            warped_images.append(warped_frame2)
            masks.append(mask2)
        cond_video = (torch.cat(warped_images) + 1.0) / 2.0
        cond_masks = torch.cat(masks)

        frames = F.interpolate(
            frames, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_video = F.interpolate(
            cond_video, size=opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_masks = F.interpolate(cond_masks, size=opts.sample_size, mode='nearest')
        save_video(
            (frames.permute(0, 2, 3, 1) + 1.0) / 2.0,
            os.path.join(opts.save_dir, 'input.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_video.permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'render.mp4'),
            fps=opts.fps,
        )
        save_video(
            cond_masks.repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, 'mask.mp4'),
            fps=opts.fps,
        )

        frames = (frames.permute(1, 0, 2, 3).unsqueeze(0) + 1.0) / 2.0
        frames_ref = frames[:, :, :10, :, :]
        cond_video = cond_video.permute(1, 0, 2, 3).unsqueeze(0)
        cond_masks = (1.0 - cond_masks.permute(1, 0, 2, 3).unsqueeze(0)) * 255.0
        generator = torch.Generator(device=opts.device).manual_seed(opts.seed)

        del self.depth_estimater
        del self.caption_processor
        del self.captioner
        gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            sample = self.pipeline(
                prompt,
                num_frames=opts.video_length,
                negative_prompt=opts.negative_prompt,
                height=opts.sample_size[0],
                width=opts.sample_size[1],
                generator=generator,
                guidance_scale=opts.diffusion_guidance_scale,
                num_inference_steps=opts.diffusion_inference_steps,
                video=cond_video,
                mask_video=cond_masks,
                reference=frames_ref,
            ).videos
        save_video(
            sample[0].permute(1, 2, 3, 0),
            os.path.join(opts.save_dir, 'gen.mp4'),
            fps=opts.fps,
        )

        viz = True
        if viz:
            tensor_left = frames[0].to(opts.device)
            tensor_right = sample[0].to(opts.device)
            interval = torch.ones(
                3, tensor_left.shape[1], tensor_left.shape[2], 30
            ).to(opts.device)
            result = torch.cat((tensor_left, interval, tensor_right), dim=3)
            result_reverse = torch.flip(result, dims=[1])
            final_result = torch.cat((result, result_reverse[:, 1:, :, :]), dim=1)
            save_video(
                final_result.permute(1, 2, 3, 0),
                os.path.join(opts.save_dir, 'viz.mp4'),
                fps=opts.fps * 2,
            )

    def get_caption(self, opts, image):
        image_array = (image * 255).astype(np.uint8)
        pil_image = Image.fromarray(image_array)
        inputs = self.caption_processor(images=pil_image, return_tensors="pt").to(
            opts.device, torch.float16
        )
        generated_ids = self.captioner.generate(**inputs)
        generated_text = self.caption_processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        return generated_text + opts.refine_prompt

    def get_poses(self, opts, depths, num_frames):
        radius = (
            depths[0, 0, depths.shape[-2] // 2, depths.shape[-1] // 2].cpu()
            * opts.radius_scale
        )
        radius = min(radius, 5)
        cx = 512.0  # depths.shape[-1]//2
        cy = 288.0  # depths.shape[-2]//2
        f = 500  # 500.
        K = (
            torch.tensor([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
            .repeat(num_frames, 1, 1)
            .to(opts.device)
        )
        c2w_init = (
            torch.tensor(
                [
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            .to(opts.device)
            .unsqueeze(0)
        )
        if opts.camera == 'target':
            dtheta, dphi, dr, dx, dy = opts.target_pose
            poses = generate_traj_specified(
                c2w_init, dtheta, dphi, dr * radius, dx, dy, num_frames, opts.device
            )
        elif opts.camera == 'traj':
            with open(opts.traj_txt, 'r') as file:
                lines = file.readlines()
                theta = [float(i) for i in lines[0].split()]
                phi = [float(i) for i in lines[1].split()]
                r = [float(i) * radius for i in lines[2].split()]
            poses = generate_traj_txt(c2w_init, phi, theta, r, num_frames, opts.device)
        poses[:, 2, 3] = poses[:, 2, 3] + radius
        pose_s = poses[opts.anchor_idx : opts.anchor_idx + 1].repeat(num_frames, 1, 1)
        pose_t = poses
        return pose_s, pose_t, K

    def get_poses_f(self, opts, depths, num_frames, f_new):
        radius = (
            depths[0, 0, depths.shape[-2] // 2, depths.shape[-1] // 2].cpu()
            * opts.radius_scale
        )
        radius = min(radius, 5)
        cx = 512.0  
        cy = 288.0  
        f = 500
        # f_new,d_r: 250,0.5; 1000,-0.9
        f_values = torch.linspace(f, f_new, num_frames, device=opts.device)
        K = torch.zeros((num_frames, 3, 3), device=opts.device)
        K[:, 0, 0] = f_values
        K[:, 1, 1] = f_values
        K[:, 0, 2] = cx
        K[:, 1, 2] = cy
        K[:, 2, 2] = 1.0
        c2w_init = (
            torch.tensor(
                [
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            .to(opts.device)
            .unsqueeze(0)
        )
        if opts.camera == 'target':
            dtheta, dphi, dr, dx, dy = opts.target_pose
            poses = generate_traj_specified(
                c2w_init, dtheta, dphi, dr * radius, dx, dy, num_frames, opts.device
            )
        elif opts.camera == 'traj':
            with open(opts.traj_txt, 'r') as file:
                lines = file.readlines()
                theta = [float(i) for i in lines[0].split()]
                phi = [float(i) for i in lines[1].split()]
                r = [float(i) * radius for i in lines[2].split()]
            poses = generate_traj_txt(c2w_init, phi, theta, r, num_frames, opts.device)
        poses[:, 2, 3] = poses[:, 2, 3] + radius
        pose_s = poses[opts.anchor_idx : opts.anchor_idx + 1].repeat(num_frames, 1, 1)
        pose_t = poses
        return pose_s, pose_t, K

    def setup_diffusion(self, opts):
        # transformer = CrossTransformer3DModel.from_pretrained_cus(opts.transformer_path).to(opts.weight_dtype)
        transformer = CrossTransformer3DModel.from_pretrained(opts.transformer_path).to(
            opts.weight_dtype
        )
        # transformer = transformer.to(opts.weight_dtype)
        vae = AutoencoderKLCogVideoX.from_pretrained(
            opts.model_name, subfolder="vae"
        ).to(opts.weight_dtype)
        text_encoder = T5EncoderModel.from_pretrained(
            opts.model_name, subfolder="text_encoder", torch_dtype=opts.weight_dtype
        )
        # Get Scheduler
        Choosen_Scheduler = {
            "Euler": EulerDiscreteScheduler,
            "Euler A": EulerAncestralDiscreteScheduler,
            "DPM++": DPMSolverMultistepScheduler,
            "PNDM": PNDMScheduler,
            "DDIM_Cog": CogVideoXDDIMScheduler,
            "DDIM_Origin": DDIMScheduler,
        }[opts.sampler_name]
        scheduler = Choosen_Scheduler.from_pretrained(
            opts.model_name, subfolder="scheduler"
        )

        self.pipeline = TrajCrafter_Pipeline.from_pretrained(
            opts.model_name,
            vae=vae,
            text_encoder=text_encoder,
            transformer=transformer,
            scheduler=scheduler,
            torch_dtype=opts.weight_dtype,
        )

        if hasattr(self.pipeline.vae, "enable_slicing"):
            self.pipeline.vae.enable_slicing()
        if hasattr(self.pipeline.vae, "enable_tiling"):
            self.pipeline.vae.enable_tiling()

        if opts.low_gpu_memory_mode:
            self.pipeline.enable_sequential_cpu_offload()
        else:
            self.pipeline.enable_model_cpu_offload()

    def infer_stabilize(self, opts):
        """Generate a complete stabilized video using external stabilized camera poses.

        Supports:
          - Full-length videos (>49 frames) via overlapping 49-frame sliding windows
            with hybrid reference anchoring, smooth cosine blending, and chunk caching.
          - Per-chunk (every 49-frame window) BLIP-2 captioning before diffusion so
            captions adapt to scene transitions while keeping VRAM freed before diffusion.
          - Automatic COLMAP missing-frame SE(3) interpolation & sparse depth alignment.
          - Automatic portrait/landscape resolution preservation and optional source audio mux.
        """
        pose_data = load_stabilized_pose_data(
            traj_pt=opts.traj_pt,
            stable_traj_json=opts.stable_traj_json,
            colmap_sparse=opts.colmap_sparse,
            image_dir=opts.image_dir,
            stab_type=opts.stab_type,
            fill_missing_frames=not opts.no_fill_missing_frames,
        )

        total_avail = len(pose_data.image_names)
        start = max(0, int(opts.start_frame))
        end = (
            total_avail
            if opts.num_frames is None
            else min(total_avail, start + int(opts.num_frames))
        )
        if end <= start:
            raise ValueError(
                f"Invalid frame range [{start}, {end}) for total frames {total_avail}."
            )

        names = pose_data.image_names[start:end]
        n_frames = len(names)
        orig_w, orig_h = pose_data.width, pose_data.height
        is_portrait = orig_h > orig_w

        proc_w = int(opts.proc_width or (576 if is_portrait else 1024))
        proc_h = int(opts.proc_height or (1024 if is_portrait else 576))
        out_max_res = int(getattr(opts, "out_max_res", 1280) or 0)
        if out_max_res > 0 and max(orig_w, orig_h) > max(proc_w, proc_h):
            target_long = min(out_max_res, max(orig_w, orig_h))
            hd_scale = float(target_long) / float(max(orig_w, orig_h))
            warp_w = max(64, int(round(orig_w * hd_scale / 8.0)) * 8)
            warp_h = max(64, int(round(orig_h * hd_scale / 8.0)) * 8)
        else:
            warp_w, warp_h = proc_w, proc_h
        if opts.sample_size is not None:
            sample_h, sample_w = int(opts.sample_size[0]), int(opts.sample_size[1])
        else:
            sample_h, sample_w = (672, 384) if is_portrait else (384, 672)

        # Resolve output FPS (auto-detect from source_video if not explicitly forced)
        out_fps = float(opts.fps)
        if opts.source_video is not None:
            src_fps = probe_video_fps(opts.source_video)
            if src_fps is not None:
                out_fps = src_fps
                print(f"==> Detected source video FPS: {out_fps:.3f}")

        inpaint_backend = str(getattr(opts, "inpaint_backend", "diffueraser")).lower()
        if inpaint_backend not in {"diffueraser", "propainter", "diffusion"}:
            raise ValueError(
                f"Unsupported --inpaint_backend: {inpaint_backend!r}. Use 'diffueraser', 'propainter', or 'diffusion'."
            )
        crop_ratio = float(getattr(opts, "crop_ratio", 0.0))
        fg_protect = not bool(getattr(opts, "no_fg_protect", False))
        fg_depth_gap = float(getattr(opts, "fg_depth_gap", 0.18))
        do_prefill = not bool(getattr(opts, "no_prefill_pinholes", False))
        do_bicubic_refine = not bool(getattr(opts, "no_bicubic_refine", False))
        flying_thresh = float(getattr(opts, "flying_pixel_thresh", 0.08))
        is_rot_only = str(opts.stab_type).lower() == "rotation_only"

        no_fg_decouple = bool(getattr(opts, "no_fg_decouple", False))
        fg_mask_dir_opt = getattr(opts, "fg_mask_dir", None)
        fg_inst_dir_opt = getattr(opts, "fg_instance_dir", None)
        resolved_fg_mask_dir = (
            Path(fg_mask_dir_opt).resolve() if fg_mask_dir_opt else pose_data.fg_mask_dir
        )
        resolved_fg_inst_dir = (
            Path(fg_inst_dir_opt).resolve() if fg_inst_dir_opt else pose_data.fg_instance_dir
        )
        fg_bg_dilate_px = max(0, int(getattr(opts, "fg_bg_dilate_px", 0)))
        fg_shadow_px = max(0, int(getattr(opts, "fg_shadow_px", 0)))
        do_multiframe_bg_fill = bool(getattr(opts, "multiframe_bg_fill", False)) and (
            not bool(getattr(opts, "no_multiframe_bg_fill", False))
        )
        do_poisson_blend = bool(getattr(opts, "poisson_blend", False)) and (
            not bool(getattr(opts, "no_poisson_blend", False))
        )
        fg_matte_radius = max(1, int(getattr(opts, "fg_matte_radius", 2)))
        fg_occl_depth_margin = max(0.0, float(getattr(opts, "fg_occl_depth_margin", 0.25)))
        fg_min_area_ratio = max(0.0, float(getattr(opts, "fg_min_area_ratio", 0.0)))
        fg_max_local_depth_ratio = max(0.0, float(getattr(opts, "fg_max_local_depth_ratio", 0.0)))
        matanyone_min_area_ratio = max(0.0, float(getattr(opts, "matanyone_min_area_ratio", 0.005)))
        no_prewarp_fg_erase = bool(getattr(opts, "no_prewarp_fg_erase", False))
        border_inpaint_backend = str(getattr(opts, "border_inpaint_backend", "same")).lower()
        if border_inpaint_backend not in {"same", "diffueraser", "propainter"}:
            raise ValueError(
                f"Unsupported --border_inpaint_backend: {border_inpaint_backend!r}. "
                "Use 'same', 'diffueraser', or 'propainter'."
            )
        diffueraser_border_mask_dilation = max(
            0, int(getattr(opts, "diffueraser_border_mask_dilation", 4))
        )
        matanyone_root_opt = getattr(opts, "matanyone_root", None)
        no_matanyone = bool(getattr(opts, "no_matanyone", False))
        resolved_matanyone_root = (
            Path(matanyone_root_opt).expanduser().resolve()
            if (matanyone_root_opt and not no_matanyone and Path(matanyone_root_opt).expanduser().is_dir())
            else None
        )

        use_fg_decouple = (
            (not no_fg_decouple)
            and (resolved_fg_mask_dir is not None)
            and resolved_fg_mask_dir.is_dir()
        )
        fg_mask_n1hw: torch.Tensor | None = None
        fg_inst_nhw: np.ndarray | None = None
        if use_fg_decouple:
            assert resolved_fg_mask_dir is not None
            fg_mask_n1hw, fg_inst_nhw = load_foreground_masks(
                resolved_fg_mask_dir,
                names,
                warp_w,
                warp_h,
                fg_instance_dir=resolved_fg_inst_dir,
            )
            if not bool(fg_mask_n1hw.any()):
                print(
                    "==> [Stabilize] Foreground masks are empty across all frames; "
                    "continuing with standard static stabilization."
                )
                use_fg_decouple = False
                fg_mask_n1hw = None
                fg_inst_nhw = None

        print(
            f"==> [Stabilize] backend={inpaint_backend}, frames={n_frames} [{start}..{end - 1}] "
            f"(filled_missing={len(pose_data.filled_missing_indices)}), "
            f"stab_type={opts.stab_type}, depth_res={proc_w}x{proc_h}, warp_res={warp_w}x{warp_h}, "
            f"sample={sample_w}x{sample_h}, crop_ratio={crop_ratio:.3f}, "
            f"fg_decouple={use_fg_decouple} (bg_dilate={fg_bg_dilate_px}px, shadow={fg_shadow_px}px), "
            f"fg_protect={fg_protect and not is_rot_only} (gap={fg_depth_gap:.2f}), "
            f"prefill_pinholes={do_prefill and not is_rot_only}, "
            f"bicubic_refine={do_bicubic_refine}, flying_thresh={flying_thresh:.3f}"
        )

        # 1. Prepare frame list & diffusion windows
        #    In rotation_only mode, DepthCrafter is skipped completely, so we avoid loading a
        #    separate proc_w x proc_h copy of the entire video into RAM.
        windows = compute_chunk_windows(
            n_frames, chunk_len=49, overlap=int(opts.chunk_overlap)
        )
        frames_np: np.ndarray | None = None
        if not is_rot_only:
            frames_np = load_aligned_frames(pose_data.image_dir, names, proc_w, proc_h)

        def _load_caption_frame(idx: int) -> np.ndarray:
            if frames_np is not None:
                return frames_np[idx]
            with Image.open(pose_data.image_dir / names[idx]) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.size != (proc_w, proc_h):
                    im_rgb = im_rgb.resize((proc_w, proc_h), Image.Resampling.BILINEAR)
                return np.asarray(im_rgb, dtype=np.float32) / 255.0

        # 2. BLIP-2 captions (diffusion backend + pure-background prompt for DiffuEraser)
        chunk_prompts: list[str] = []
        diffueraser_prompt: str | None = None
        diffueraser_neg_prompt: str = str(
            getattr(
                opts,
                "diffueraser_negative_prompt",
                "person, people, human, man, woman, pedestrian, silhouette, shadow, white fog, haze, blurry, out of focus, artifacts",
            )
        )
        if inpaint_backend == "diffusion":
            print(f"==> [Stabilize] Sliding windows ({len(windows)} chunks): {windows}")
            if opts.prompt is not None:
                fixed_prompt = opts.prompt + opts.refine_prompt
                chunk_prompts = [fixed_prompt for _ in windows]
            elif not opts.render_only:
                self.caption_processor = AutoProcessor.from_pretrained(opts.blip_path)
                self.captioner = Blip2ForConditionalGeneration.from_pretrained(
                    opts.blip_path, torch_dtype=torch.float16
                ).to(opts.device)
                if getattr(opts, "per_chunk_prompt", False):
                    print("==> [Stabilize] Running BLIP-2 captioning per 49-frame chunk...")
                    for c_idx, (s, e) in enumerate(windows):
                        mid_idx = (s + e - 1) // 2
                        cap = self.get_caption(opts, _load_caption_frame(mid_idx))
                        chunk_prompts.append(cap)
                        print(
                            f"    chunk {c_idx + 1}/{len(windows)} [{s}..{e - 1}] (mid={mid_idx}): {cap}"
                        )
                else:
                    mid_global = n_frames // 2
                    cap = self.get_caption(opts, _load_caption_frame(mid_global))
                    chunk_prompts = [cap for _ in windows]
                    print(
                        f"==> [Stabilize] Using single global BLIP-2 prompt (frame {mid_global}): {cap}"
                    )
                del self.caption_processor
                del self.captioner
                self.caption_processor = None
                self.captioner = None
                gc.collect()
                torch.cuda.empty_cache()

            (Path(opts.save_dir) / "chunk_prompts.json").write_text(
                json.dumps(
                    [
                        {"chunk": i, "start": s, "end": e, "prompt": p}
                        for i, ((s, e), p) in enumerate(zip(windows, chunk_prompts))
                    ],
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        elif inpaint_backend == "diffueraser" and not opts.render_only:
            manual_de_prompt = getattr(opts, "diffueraser_prompt", None)
            want_auto_bg_prompt = bool(getattr(opts, "auto_bg_prompt", False)) and (
                not bool(getattr(opts, "no_auto_bg_prompt", False))
            )
            raw_blip_cap = ""
            prompt_source = "official_default_empty"
            if manual_de_prompt is not None and str(manual_de_prompt).strip():
                diffueraser_prompt = str(manual_de_prompt).strip()
                prompt_source = "manual"
                print(f"==> [Stabilize] Using manual DiffuEraser background prompt: {diffueraser_prompt}")
            elif want_auto_bg_prompt:
                mid_global = n_frames // 2
                fg_mid_np = (
                    fg_mask_n1hw[mid_global, 0].cpu().numpy()
                    if (use_fg_decouple and fg_mask_n1hw is not None)
                    else None
                )
                bg_only_img = build_background_only_caption_image(
                    _load_caption_frame(mid_global), fg_mid_np
                )
                try:
                    print(
                        f"==> [Stabilize] Running BLIP-2 on person-free surrounding scenery "
                        f"(frame {mid_global}) for DiffuEraser background prompt..."
                    )
                    self.caption_processor = AutoProcessor.from_pretrained(opts.blip_path)
                    self.captioner = Blip2ForConditionalGeneration.from_pretrained(
                        opts.blip_path, torch_dtype=torch.float16
                    ).to(opts.device)
                    raw_blip_cap = self.get_caption(opts, bg_only_img)
                    diffueraser_prompt = sanitize_background_prompt(
                        raw_blip_cap,
                        fg_prompt=str(getattr(opts, "fg_prompt", "person")),
                    )
                    prompt_source = "blip2_bg_only"
                    print(f"    BLIP-2 raw scenery caption : {raw_blip_cap}")
                    print(f"    DiffuEraser clean prompt   : {diffueraser_prompt}")
                except Exception as exc:
                    diffueraser_prompt = sanitize_background_prompt(None)
                    prompt_source = f"fallback ({type(exc).__name__})"
                    print(
                        f"==> [Stabilize] [WARN] BLIP-2 background captioning unavailable ({exc}); "
                        f"using neutral background prompt: {diffueraser_prompt}"
                    )
                finally:
                    if getattr(self, "caption_processor", None) is not None:
                        del self.caption_processor
                        self.caption_processor = None
                    if getattr(self, "captioner", None) is not None:
                        del self.captioner
                        self.captioner = None
                    gc.collect()
                    torch.cuda.empty_cache()

            (Path(opts.save_dir) / "diffueraser_prompt.json").write_text(
                json.dumps(
                    {
                        "source": prompt_source,
                        "raw_blip2_caption": raw_blip_cap,
                        "prompt": diffueraser_prompt,
                        "negative_prompt": diffueraser_neg_prompt,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        else:
            print(f"==> [Stabilize] {inpaint_backend} backend selected: skipping BLIP-2 and 5B diffusion models.")

        # 3 & 4. Depth estimation & alignment (6dof only; rotation_only uses exact depth-free homography)
        depths_cpu: torch.Tensor | None = None
        if is_rot_only:
            print(
                "==> [Stabilize] rotation_only mode: using exact depth-free Homography Bicubic "
                "warping (skipping DepthCrafter completely)."
            )
            align_stats = {
                "aligned": False,
                "mode": "rotation_only_homography",
                "depth_skipped": True,
            }
            (Path(opts.save_dir) / "depth_alignment.json").write_text(
                json.dumps(align_stats, indent=2), encoding="utf-8"
            )
        else:
            assert frames_np is not None
            depth_win = (
                min(int(opts.window_size), 48)
                if opts.low_gpu_memory_mode
                else int(opts.window_size)
            )
            depth_ov = min(int(opts.overlap), max(4, depth_win // 4))
            vae_chunk = int(getattr(opts, "depth_vae_chunk_size", 0) or 0)
            if vae_chunk <= 0:
                vae_chunk = 2 if opts.low_gpu_memory_mode else 4
            print(
                f"==> [Stabilize] Running DepthCrafter on {n_frames} frames "
                f"(window_size={depth_win}, overlap={depth_ov}, vae_chunk={vae_chunk})..."
            )
            self.depth_estimater = DepthCrafterDemo(
                unet_path=opts.unet_path,
                pre_train_path=opts.pre_train_path,
                cpu_offload=opts.cpu_offload,
                device=opts.device,
                vae_chunk_size=vae_chunk,
            )
            raw_disp = self.depth_estimater.infer(
                frames_np,
                opts.near,
                opts.far,
                opts.depth_inference_steps,
                opts.depth_guidance_scale,
                window_size=depth_win,
                overlap=depth_ov,
                return_raw_disp=True,
                decode_chunk_size=vae_chunk,
            ).cpu()
            del self.depth_estimater
            self.depth_estimater = None
            gc.collect()
            torch.cuda.empty_cache()

            # Align DepthCrafter disparity to COLMAP sparse 3D scale (per-frame smooth IRLS)
            sparse_slice = (
                pose_data.sparse_obs[start:end] if pose_data.sparse_obs is not None else None
            )
            depths_cpu, align_stats = align_disparity_to_colmap(
                raw_disp,
                sparse_slice,
                orig_w=orig_w,
                orig_h=orig_h,
                min_depth=max(float(opts.near), 0.05),
                max_depth=min(float(opts.far), 500.0),
            )
            print(
                f"==> [Stabilize] Depth alignment: per_frame={align_stats.get('per_frame_aligned', False)}, "
                f"median_rel_err={align_stats.get('median_rel_depth_error', -1):.3f} "
                f"(global={align_stats.get('global_median_rel_depth_error', -1):.3f})"
            )
            (Path(opts.save_dir) / "depth_alignment.json").write_text(
                json.dumps(align_stats, indent=2), encoding="utf-8"
            )
            del raw_disp

        # 4b. Filter foreground instances (default min_area=0, max_depth_ratio=0 keeps ALL
        #     SAM2-segmented people so every person is cleanly erased & composited back)
        #     and estimate temporally-smoothed per-instance anchor depths (6dof layered mode).
        fg_inst_depths: dict[int, np.ndarray] | None = None
        fg_depth_stats: dict = {}
        fg_filter_stats: dict = {}
        if use_fg_decouple and fg_mask_n1hw is not None:
            fg_min_vis_frames = (
                1 if (fg_min_area_ratio <= 0.0 and fg_max_local_depth_ratio <= 0.0) else 8
            )
            fg_mask_n1hw, fg_inst_nhw, fg_filter_stats = filter_foreground_instances(
                fg_mask_n1hw,
                instance_ids_nhw=fg_inst_nhw,
                depths_n1hw=depths_cpu,
                min_area_ratio=fg_min_area_ratio,
                min_visible_frames=fg_min_vis_frames,
                max_local_depth_ratio=fg_max_local_depth_ratio,
            )
            print(
                f"==> [Stabilize] Foreground instance filter: kept {len(fg_filter_stats.get('kept_ids', []))}/"
                f"{fg_filter_stats.get('input_instances', 0)} instance(s) "
                f"(kept={fg_filter_stats.get('kept_ids', [])}, dropped={list(fg_filter_stats.get('dropped', {}).keys())})"
            )
            if not bool(fg_mask_n1hw.any()):
                print(
                    "==> [Stabilize] No close foreground subjects remained after filtering; "
                    "continuing with standard static stabilization."
                )
                use_fg_decouple = False
                fg_mask_n1hw = None
                fg_inst_nhw = None
            elif depths_cpu is not None:
                fg_inst_depths, fg_depth_stats = estimate_smoothed_foreground_depths(
                    depths_cpu,
                    fg_mask_n1hw,
                    instance_ids_nhw=fg_inst_nhw,
                    erode_px=3,
                    smooth_window=15,
                )
                print(
                    f"==> [Stabilize] Layered foreground depth anchoring: "
                    f"instances={fg_depth_stats.get('num_instances', 0)}, "
                    f"details={fg_depth_stats.get('instances', {})}"
                )
            else:
                fg_depth_stats = {"mode": "rotation_only_planar"}

        do_blend = not getattr(opts, "no_blend", False)
        do_color_match = not getattr(opts, "no_color_match", False)
        keep_intermediate = bool(
            getattr(opts, "keep_intermediate", False)
            or getattr(opts, "keep_chunks", False)
        )
        use_prewarp_fg_erase = (
            use_fg_decouple
            and (fg_mask_n1hw is not None)
            and (not no_prewarp_fg_erase)
            and (not opts.render_only)
            and (inpaint_backend in {"diffueraser", "propainter"})
        )

        de_pre_dilate = int(getattr(opts, "diffueraser_pre_dilate", 0))
        de_iter_dilate = max(0, int(getattr(opts, "diffueraser_mask_dilation", 8)))
        de_internal_blend = not bool(getattr(opts, "diffueraser_no_blend", False))
        de_onion_peel = bool(getattr(opts, "onion_peel_prior", False)) and (
            not bool(getattr(opts, "no_onion_peel_prior", False))
        )
        de_flow_only = bool(getattr(opts, "flow_only_mask", False)) and (
            not bool(getattr(opts, "no_flow_only_mask", False))
        )
        de_weights_opt = getattr(opts, "diffueraser_weights_dir", None)
        pp_fallback_opt = getattr(opts, "propainter_root", None)

        def _make_diffueraser_cfg(mask_dil_iter: int, prefill_holes: bool) -> DiffuEraserRunConfig:
            return DiffuEraserRunConfig(
                diffueraser_root=Path(opts.diffueraser_root),
                python_exe=getattr(opts, "diffueraser_python", None),
                weights_dir=Path(de_weights_opt) if de_weights_opt else None,
                propainter_weights_fallback=Path(pp_fallback_opt) if pp_fallback_opt else None,
                ckpt=str(getattr(opts, "diffueraser_ckpt", "2-Step")),
                max_img_size=int(getattr(opts, "diffueraser_max_img_size", 960)),
                mask_dilate=de_pre_dilate,
                diffueraser_mask_dilation=max(0, int(mask_dil_iter)),
                fg_depth_gap=fg_depth_gap,
                subvideo_length=int(getattr(opts, "diffueraser_subvideo_length", 50)),
                neighbor_length=int(getattr(opts, "diffueraser_neighbor_length", 10)),
                ref_stride=int(getattr(opts, "diffueraser_ref_stride", 10)),
                chunk_core_frames=int(getattr(opts, "diffueraser_chunk_core", 150)),
                chunk_context_frames=int(getattr(opts, "diffueraser_chunk_context", 16)),
                fps=out_fps,
                seed=int(getattr(opts, "seed", 43)),
                blended=de_internal_blend,
                prefill_holes=bool(prefill_holes),
                onion_peel_prior=de_onion_peel,
                flow_only_prior_mask=de_flow_only,
                prompt=diffueraser_prompt,
                negative_prompt=(diffueraser_neg_prompt if diffueraser_prompt else None),
                guidance_scale=getattr(opts, "diffueraser_guidance_scale", None),
                keep_attempts=keep_intermediate,
            )

        def _make_propainter_cfg(pp_dil: int) -> ProPainterRunConfig:
            return ProPainterRunConfig(
                propainter_root=Path(opts.propainter_root),
                scale=float(opts.propainter_scale),
                max_inpaint_res=max(proc_w, proc_h),
                mask_dilate=max(0, int(pp_dil)),
                fg_depth_gap=fg_depth_gap,
                subvideo_length=int(opts.propainter_subvideo_length),
                neighbor_length=int(opts.propainter_neighbor_length),
                ref_stride=int(opts.propainter_ref_stride),
                chunk_core_frames=int(opts.propainter_chunk_core),
                chunk_context_frames=int(opts.propainter_chunk_context),
                fps=out_fps,
                fp16=not bool(getattr(opts, "propainter_fp32", False)),
                keep_attempts=keep_intermediate,
            )

        # 4c. Load HD undistorted source frames once up front (reused by Stage 1 pre-warp erasure,
        #     Stage 2 background warping, and Stage 3 rigid foreground compositing).
        pose_s_cpu = pose_data.pose_s[start:end].float()
        pose_t_cpu = pose_data.pose_t[start:end].float()
        K_warp_cpu = torch.from_numpy(
            scale_intrinsics(
                pose_data.K_orig[start:end], orig_w, orig_h, warp_w, warp_h
            )
        )

        need_hd_reload = is_rot_only or ((warp_w, warp_h) != (proc_w, proc_h))
        if need_hd_reload and frames_np is not None:
            del frames_np
            frames_np = None
            gc.collect()

        frames_u8 = torch.empty((n_frames, 3, warp_h, warp_w), dtype=torch.uint8)
        for i in range(n_frames):
            if need_hd_reload:
                im_path = pose_data.image_dir / names[i]
                with Image.open(im_path) as im:
                    im_rgb = im.convert("RGB")
                    if im_rgb.size != (warp_w, warp_h):
                        im_rgb = im_rgb.resize((warp_w, warp_h), Image.Resampling.LANCZOS)
                    arr_u8 = np.asarray(im_rgb, dtype=np.uint8)
                frames_u8[i] = torch.from_numpy(arr_u8.copy()).permute(2, 0, 1)
            else:
                assert frames_np is not None
                arr_f = frames_np[i]
                frames_u8[i] = torch.from_numpy(
                    np.clip(arr_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                ).permute(2, 0, 1)
        if frames_np is not None:
            del frames_np
            frames_np = None
            gc.collect()

        # 4d. Option B (Pre-Warp Official Full-People Erasure):
        #     Run official DiffuEraser / ProPainter directly on the unwarped raw source frames
        #     with ALL kept SAM2 foreground masks (zero warp black borders, zero flying-pixel
        #     specks, zero prefill distortion -> bit-exact official DiffuEraser visual quality!).
        #     Then smoothly replace erased foreground depth bumps with harmonic background depth
        #     so Stage 2 warps a pure, spotless people-free static background.
        warp_src_u8 = frames_u8
        fg_erase_meta: dict | None = None
        if use_prewarp_fg_erase and fg_mask_n1hw is not None:
            print(
                f"==> [Stabilize] Stage 1/3 (Pre-warp full-people erasure): running {inpaint_backend} "
                f"directly on unwarped {warp_w}x{warp_h} frames with all "
                f"{len(fg_filter_stats.get('kept_ids', []))} SAM2 instance(s)..."
            )
            if fg_bg_dilate_px > 0 or fg_shadow_px > 0:
                src_fg_erase_n1hw, _ = build_bg_exclusion_and_shadow_masks(
                    fg_mask_n1hw,
                    bg_dilate_px=fg_bg_dilate_px,
                    shadow_extend_px=fg_shadow_px,
                )
            else:
                src_fg_erase_n1hw = fg_mask_n1hw.bool()

            src_hi = frames_u8.permute(1, 0, 2, 3).contiguous()
            src_bg_valid_hi = (~src_fg_erase_n1hw).permute(1, 0, 2, 3).to(torch.float16).contiguous()
            fg_erase_work_dir = Path(opts.save_dir) / f"_{inpaint_backend}_fg_erase_tmp"

            if inpaint_backend == "diffueraser":
                de_erase_cfg = _make_diffueraser_cfg(
                    mask_dil_iter=de_iter_dilate,
                    prefill_holes=False,
                )
                src_erased, fg_erase_meta = run_diffueraser_inpainting(
                    src_hi,
                    src_bg_valid_hi,
                    work_dir=fg_erase_work_dir,
                    cfg=de_erase_cfg,
                    warped_depth_highres=None,
                )
                (Path(opts.save_dir) / "diffueraser_fg_erase_meta.json").write_text(
                    json.dumps(fg_erase_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                de_scale_to_hi = float(max(warp_w, warp_h)) / float(
                    max(1, int(fg_erase_meta.get("max_img_size", 960)))
                )
                erase_dilate_px = max(
                    int(getattr(opts, "blend_dilate_px", 1)),
                    int(round(de_iter_dilate * max(1.0, de_scale_to_hi))),
                )
                erase_feather_px = 0 if do_poisson_blend else max(int(getattr(opts, "blend_feather_px", 3)), 10)
            else:
                pp_erase_cfg = _make_propainter_cfg(min(int(opts.propainter_mask_dilate), 1))
                src_erased, fg_erase_meta = run_propainter_inpainting(
                    src_hi,
                    src_bg_valid_hi,
                    work_dir=fg_erase_work_dir,
                    cfg=pp_erase_cfg,
                    warped_depth_highres=None,
                )
                (Path(opts.save_dir) / "propainter_fg_erase_meta.json").write_text(
                    json.dumps(fg_erase_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                erase_dilate_px = 0
                erase_feather_px = 0 if do_poisson_blend else min(int(getattr(opts, "blend_feather_px", 3)), 2)

            if do_blend:
                src_bg_clean_hi = blend_warped_with_inpaint(
                    src_hi,
                    src_bg_valid_hi,
                    src_erased,
                    warped_depth_highres=None,
                    dilate_px=erase_dilate_px,
                    feather_px=erase_feather_px,
                    fg_depth_gap=fg_depth_gap,
                    match_color=False,
                    seamless_poisson=bool(do_poisson_blend),
                    device=opts.device,
                    out_dtype=torch.uint8,
                )
            else:
                src_erased_up = src_erased
                if src_erased_up.shape[-2:] != (warp_h, warp_w):
                    src_erased_up = F.interpolate(
                        src_erased_up.permute(1, 0, 2, 3),
                        size=(warp_h, warp_w),
                        mode="bicubic",
                        align_corners=False,
                    ).clamp(0.0, 1.0).permute(1, 0, 2, 3)
                src_bg_clean_hi = (src_erased_up.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)

            src_bg_clean_path = os.path.join(opts.save_dir, "src_bg_clean.mp4")
            save_video(src_bg_clean_hi.permute(1, 2, 3, 0), src_bg_clean_path, fps=out_fps)
            print(f"==> [Stabilize] Saved pre-warp clean people-free video -> {src_bg_clean_path}")

            warp_src_u8 = src_bg_clean_hi.permute(1, 0, 2, 3).contiguous()
            del src_hi, src_bg_valid_hi, src_erased, src_bg_clean_hi, src_fg_erase_n1hw
            if not keep_intermediate and fg_erase_work_dir.is_dir():
                shutil.rmtree(fg_erase_work_dir, ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()

            if depths_cpu is not None:
                print(
                    "==> [Stabilize] Inpainting harmonic static background depth under erased subjects..."
                )
                depths_cpu = inpaint_background_depth_under_masks(
                    depths_cpu,
                    fg_mask_n1hw,
                    dilate_px=2,
                    device=opts.device,
                )

        # 5. Stabilized warping at HD warp resolution
        #    - rotation_only: exact depth-free Homography Bicubic Backward Warping (0% interior holes)
        #    - 6dof: edge-aware depth upsampling + backward bicubic refinement
        #    - When use_prewarp_fg_erase=True (default): warps spotless people-free `src_bg_clean`
        #      with zero interior person holes and zero flying-pixel specks -> only clean outer warp borders!
        #    - When use_prewarp_fg_erase=False & fg_decouple=True: excludes FG pixels before warping.
        cond_u8 = torch.empty((n_frames, 3, warp_h, warp_w), dtype=torch.uint8)
        mask_f16 = torch.empty((n_frames, 1, warp_h, warp_w), dtype=torch.float16)
        wdepth_f16: torch.Tensor | None = (
            None
            if is_rot_only
            else torch.empty((n_frames, 1, warp_h, warp_w), dtype=torch.float16)
        )

        # Blind 5x5 clean_points destroys fine foreground faces/glass; skip it whenever
        # depth-aware foreground protection or micro-pinhole prefilling is enabled.
        use_blind_clean = bool(opts.mask) and (not fg_protect) and (not do_prefill)
        flying_removed_px = 0
        warp_desc = (
            f"Homography bicubic warping ({warp_w}x{warp_h})"
            if is_rot_only
            else f"6DoF warping ({warp_w}x{warp_h}, bicubic={do_bicubic_refine})"
        )

        for i in tqdm(range(n_frames), desc=warp_desc):
            src_chw_u8 = warp_src_u8[i]

            ps_i = pose_s_cpu[i : i + 1].to(opts.device)
            pt_i = pose_t_cpu[i : i + 1].to(opts.device)
            k_i = K_warp_cpu[i : i + 1].to(opts.device)

            if is_rot_only:
                f_01 = src_chw_u8.unsqueeze(0).to(opts.device, dtype=torch.float32) / 255.0
                w_frame_01, w_mask = warp_frame_homography_bicubic(
                    f_01, ps_i, pt_i, k_i, value_range=(0.0, 1.0)
                )
                if use_fg_decouple and (not use_prewarp_fg_erase) and fg_mask_n1hw is not None:
                    bg_excl_i, _ = build_bg_exclusion_and_shadow_masks(
                        fg_mask_n1hw[i : i + 1].to(opts.device),
                        bg_dilate_px=fg_bg_dilate_px,
                        shadow_extend_px=fg_shadow_px,
                    )
                    if bool(bg_excl_i.any()):
                        excl_w, _ = warp_frame_homography_bicubic(
                            bg_excl_i.float(), ps_i, pt_i, k_i, value_range=(0.0, 1.0)
                        )
                        is_excl_w = excl_w > 0.1
                        w_mask = torch.where(is_excl_w, torch.zeros_like(w_mask), w_mask)
                        w_frame_01 = torch.where(
                            is_excl_w.expand_as(w_frame_01),
                            torch.zeros_like(w_frame_01),
                            w_frame_01,
                        )
                cond_u8[i] = (
                    (w_frame_01[0] * 255.0 + 0.5).clamp(0.0, 255.0).to(torch.uint8).cpu()
                )
                mask_f16[i] = w_mask[0].detach().cpu().to(torch.float16)
            else:
                assert depths_cpu is not None and wdepth_f16 is not None
                f_i = src_chw_u8.unsqueeze(0).to(opts.device, dtype=torch.float32) / 127.5 - 1.0
                if (warp_h, warp_w) != (int(depths_cpu.shape[-2]), int(depths_cpu.shape[-1])):
                    d_i = upsample_depth_edge_aware(
                        depths_cpu[i : i + 1].to(opts.device, dtype=torch.float32),
                        (warp_h, warp_w),
                    )
                else:
                    d_i = depths_cpu[i : i + 1].to(opts.device, dtype=torch.float32)

                # Disable interior flying-pixel carving under prewarp_fg_erase or DiffuEraser
                # FG decoupling so DiffuEraser dilation never expands 1px static cracks into blotches.
                if use_prewarp_fg_erase or (use_fg_decouple and inpaint_backend == "diffueraser"):
                    eff_flying_thresh = 0.0
                elif use_fg_decouple and flying_thresh > 0.0:
                    eff_flying_thresh = max(flying_thresh, 0.35)
                else:
                    eff_flying_thresh = flying_thresh

                keep_src: torch.Tensor | None = None
                if eff_flying_thresh > 0.0:
                    fly = compute_flying_pixel_mask(d_i, rel_grad_thresh=eff_flying_thresh)
                    flying_removed_px += int(fly.sum().item())
                    keep_src = ~fly
                if use_fg_decouple and (not use_prewarp_fg_erase) and fg_mask_n1hw is not None:
                    bg_excl_i, _ = build_bg_exclusion_and_shadow_masks(
                        fg_mask_n1hw[i : i + 1].to(opts.device),
                        bg_dilate_px=fg_bg_dilate_px,
                        shadow_extend_px=fg_shadow_px,
                    )
                    keep_src = (~bg_excl_i) if keep_src is None else (keep_src & (~bg_excl_i))
                src_mask1: torch.Tensor | None = (
                    keep_src.to(d_i.dtype) if keep_src is not None else None
                )

                w_frame, w_mask, w_depth, _ = self.funwarp.forward_warp(
                    f_i,
                    src_mask1,
                    d_i,
                    ps_i,
                    pt_i,
                    k_i,
                    None,
                    mask=use_blind_clean,
                    twice=False,
                    return_depth=True,
                    bicubic_refine=do_bicubic_refine,
                )
                cond_u8[i] = (
                    ((w_frame[0] + 1.0) * 127.5 + 0.5).clamp(0.0, 255.0).to(torch.uint8).cpu()
                )
                mask_f16[i] = w_mask[0].detach().cpu().to(torch.float16)
                assert w_depth is not None
                wdepth_f16[i] = w_depth[0].detach().cpu().to(torch.float16)

        # 5a. Multi-frame 3D temporal static background backfill (opt-in)
        if do_multiframe_bg_fill:
            print("==> [Stabilize] Running multi-frame 3D static background backfill...")
            cond_u8, mask_f16, wdepth_f16, mf_stats = aggregate_multiframe_static_background(
                cond_u8,
                mask_f16,
                wdepth_f16,
                src_frames_u8=warp_src_u8,
                depths_cpu=depths_cpu,
                pose_s_n44=pose_s_cpu,
                pose_t_n44=pose_t_cpu,
                K_n33=K_warp_cpu,
                fg_mask_n1hw=(
                    None if use_prewarp_fg_erase else (fg_mask_n1hw if use_fg_decouple else None)
                ),
                warper=(self.funwarp if not is_rot_only else None),
                device=opts.device,
            )
            print(
                f"==> [Stabilize] Multi-frame 3D backfill filled {mf_stats['pixels_filled']:,} px "
                f"(hole ratio {mf_stats['hole_ratio_before']*100:.2f}% -> "
                f"{mf_stats['hole_ratio_after']*100:.2f}%, "
                f"donors accepted={mf_stats['donors_accepted']}, "
                f"rejected_align={mf_stats['donors_rejected_align']})"
            )
            (Path(opts.save_dir) / "multiframe_bg_stats.json").write_text(
                json.dumps(mf_stats, indent=2), encoding="utf-8"
            )

        if warp_src_u8 is not frames_u8:
            del warp_src_u8
        if depths_cpu is not None:
            del depths_cpu
        if not use_fg_decouple:
            del pose_s_cpu, pose_t_cpu, K_warp_cpu
        gc.collect()
        torch.cuda.empty_cache()

        warp_stats = {
            "stab_type": opts.stab_type,
            "warp_method": "homography_bicubic" if is_rot_only else "6dof_forward_warp",
            "warp_resolution": [warp_w, warp_h],
            "prewarp_fg_erase": bool(use_prewarp_fg_erase),
            "bicubic_refine": bool(True if is_rot_only else do_bicubic_refine),
            "edge_aware_depth_upsample": bool(not is_rot_only and (warp_w, warp_h) != (proc_w, proc_h)),
            "flying_pixel_thresh": (
                0.0
                if (
                    is_rot_only
                    or use_prewarp_fg_erase
                    or (use_fg_decouple and inpaint_backend == "diffueraser")
                )
                else flying_thresh
            ),
            "flying_pixels_filtered_ratio": (
                0.0
                if is_rot_only
                else float(flying_removed_px) / float(max(1, n_frames * warp_h * warp_w))
            ),
            "raw_hole_ratio": float((mask_f16.float() < 0.5).float().mean().item()),
        }
        (Path(opts.save_dir) / "warp_stats.json").write_text(
            json.dumps(warp_stats, indent=2), encoding="utf-8"
        )
        if not is_rot_only and flying_thresh > 0.0:
            print(
                f"==> [Stabilize] 6DoF warp complete: filtered "
                f"{warp_stats['flying_pixels_filtered_ratio']*100:.3f}% flying pixels, "
                f"raw_hole={warp_stats['raw_hole_ratio']*100:.2f}%"
            )

        # 5b. Pre-fill isolated continuous-surface splatting micro-pinholes (6dof only)
        if do_prefill and wdepth_f16 is not None:
            cond_u8, mask_f16, wdepth_f16, prefill_stats = prefill_micro_pinholes(
                cond_u8,
                mask_f16,
                wdepth_f16,
                max_radius=2,
                max_rel_depth_gap=0.12,
                border_margin=4,
                passes=2,
            )
            print(
                f"==> [Stabilize] Prefilled {prefill_stats['pinholes_filled_pixels']:,} isolated "
                f"micro-pinhole px (hole ratio {prefill_stats['hole_ratio_before']*100:.2f}% -> "
                f"{prefill_stats['hole_ratio_after']*100:.2f}%)"
            )
            (Path(opts.save_dir) / "prefill_stats.json").write_text(
                json.dumps(prefill_stats, indent=2), encoding="utf-8"
            )

        # 5c. Optional mild center crop & rescale to shrink extreme border holes before inpainting
        if wdepth_f16 is not None:
            cond_u8, mask_f16, wdepth_f16, crop_stats = center_crop_and_resize_video(
                cond_u8, mask_f16, crop_ratio=crop_ratio, warped_depth=wdepth_f16
            )
        else:
            cond_u8, mask_f16, crop_stats = center_crop_and_resize_video(
                cond_u8, mask_f16, crop_ratio=crop_ratio
            )
        if crop_ratio > 0.0:
            print(
                f"==> [Stabilize] Applied center crop_ratio={crop_ratio:.3f}: "
                f"hole ratio {crop_stats['hole_ratio_before']*100:.2f}% -> "
                f"{crop_stats['hole_ratio_after']*100:.2f}%"
            )
            (Path(opts.save_dir) / "crop_stats.json").write_text(
                json.dumps(crop_stats, indent=2), encoding="utf-8"
            )

        # ==================== DiffuEraser / ProPainter Inpainting Backend ====================
        if inpaint_backend in {"diffueraser", "propainter"}:
            save_video(
                frames_u8.permute(0, 2, 3, 1),
                os.path.join(opts.save_dir, "input.mp4"),
                fps=out_fps,
            )
            save_video(
                cond_u8.permute(0, 2, 3, 1),
                os.path.join(opts.save_dir, "render.mp4"),
                fps=out_fps,
            )
            mask_u8_viz = (mask_f16.float().clamp(0.0, 1.0) * 255.0).to(torch.uint8)
            save_video(
                mask_u8_viz.repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
                os.path.join(opts.save_dir, "mask.mp4"),
                fps=out_fps,
            )
            del mask_u8_viz
            hole_pct = float((1.0 - mask_f16.float()).mean().item()) * 100.0
            print(
                f"==> [Stabilize] Saved HD input/render/mask.mp4 ({warp_w}x{warp_h}, "
                f"avg hole ratio = {hole_pct:.2f}%)"
            )

            if opts.render_only:
                print(f"==> [Stabilize] --render_only enabled; stopping before {inpaint_backend}.")
                return

            frames_hi = frames_u8.permute(1, 0, 2, 3).contiguous()  # [3, N, H, W] uint8
            cond_hi = cond_u8.permute(1, 0, 2, 3).contiguous()      # [3, N, H, W] uint8
            mask_hi = mask_f16.permute(1, 0, 2, 3).contiguous()     # [1, N, H, W] float16
            wdepth_hi = (
                wdepth_f16.permute(1, 0, 2, 3).contiguous()
                if (fg_protect and wdepth_f16 is not None)
                else None
            )
            del frames_u8, cond_u8, mask_f16
            if wdepth_f16 is not None:
                del wdepth_f16
            gc.collect()
            torch.cuda.empty_cache()

            eff_stage2_backend = (
                inpaint_backend
                if (not use_prewarp_fg_erase or border_inpaint_backend == "same")
                else border_inpaint_backend
            )
            has_stage2_holes = bool((mask_hi < 0.5).any())
            inpaint_work_dir: Path | None = None

            if not has_stage2_holes:
                print(
                    "==> [Stabilize] Stage 2/3: 0.00% warp border holes remaining; "
                    "skipping post-warp border inpainting completely!"
                )
                pp_inpainted = cond_hi.float() / 255.0
                inpaint_meta: dict = {
                    "backend": eff_stage2_backend,
                    "stage": "border_only" if use_prewarp_fg_erase else "full",
                    "prewarp_fg_erase": bool(use_prewarp_fg_erase),
                    "skipped_zero_holes": True,
                    "raw_hole_ratio": 0.0,
                    "crop_stats": crop_stats,
                }
                if fg_erase_meta is not None:
                    inpaint_meta["fg_erase_meta"] = fg_erase_meta
                meta_name = (
                    "diffueraser_meta.json"
                    if inpaint_backend == "diffueraser"
                    else "propainter_meta.json"
                )
                (Path(opts.save_dir) / meta_name).write_text(
                    json.dumps(inpaint_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            elif eff_stage2_backend == "diffueraser":
                stage2_dilate = (
                    diffueraser_border_mask_dilation if use_prewarp_fg_erase else de_iter_dilate
                )
                if use_prewarp_fg_erase:
                    print(
                        f"==> [Stabilize] Stage 2/3 (Outer-border-only fill): running DiffuEraser "
                        f"on warped people-free background (hole={hole_pct:.2f}%, dilate={stage2_dilate})..."
                    )
                inpaint_work_dir = Path(opts.save_dir) / (
                    "_diffueraser_border_tmp" if use_prewarp_fg_erase else "_diffueraser_tmp"
                )
                de_cfg = _make_diffueraser_cfg(
                    mask_dil_iter=stage2_dilate,
                    prefill_holes=True,
                )
                pp_inpainted, inpaint_meta = run_diffueraser_inpainting(
                    cond_hi,
                    mask_hi,
                    work_dir=inpaint_work_dir,
                    cfg=de_cfg,
                    warped_depth_highres=(None if use_prewarp_fg_erase else wdepth_hi),
                )
                inpaint_meta["stage"] = "border_only" if use_prewarp_fg_erase else "full"
                inpaint_meta["prewarp_fg_erase"] = bool(use_prewarp_fg_erase)
                inpaint_meta["border_inpaint_backend"] = eff_stage2_backend
                if fg_erase_meta is not None:
                    inpaint_meta["fg_erase_meta"] = fg_erase_meta
                inpaint_meta["crop_stats"] = crop_stats
                (Path(opts.save_dir) / "diffueraser_meta.json").write_text(
                    json.dumps(inpaint_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            else:
                pp_mask_dilate = int(opts.propainter_mask_dilate)
                if use_fg_decouple and not use_prewarp_fg_erase:
                    pp_mask_dilate = min(pp_mask_dilate, 1)
                if use_prewarp_fg_erase:
                    print(
                        f"==> [Stabilize] Stage 2/3 (Outer-border-only fill): running ProPainter "
                        f"on warped people-free background (hole={hole_pct:.2f}%, dilate={pp_mask_dilate})..."
                    )
                inpaint_work_dir = Path(opts.save_dir) / (
                    "_propainter_border_tmp" if use_prewarp_fg_erase else "_propainter_tmp"
                )
                pp_cfg = _make_propainter_cfg(pp_mask_dilate)

                pp_inpainted, inpaint_meta = run_propainter_inpainting(
                    cond_hi,
                    mask_hi,
                    work_dir=inpaint_work_dir,
                    cfg=pp_cfg,
                    warped_depth_highres=(None if use_prewarp_fg_erase else wdepth_hi),
                )
                inpaint_meta["stage"] = "border_only" if use_prewarp_fg_erase else "full"
                inpaint_meta["prewarp_fg_erase"] = bool(use_prewarp_fg_erase)
                inpaint_meta["border_inpaint_backend"] = eff_stage2_backend
                if fg_erase_meta is not None:
                    inpaint_meta["fg_erase_meta"] = fg_erase_meta
                inpaint_meta["crop_stats"] = crop_stats
                meta_name = (
                    "diffueraser_meta.json"
                    if inpaint_backend == "diffueraser"
                    else "propainter_meta.json"
                )
                (Path(opts.save_dir) / meta_name).write_text(
                    json.dumps(inpaint_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )

            # Save raw inpainting output (gen.mp4 + optional audio)
            gen_path = os.path.join(opts.save_dir, "gen.mp4")
            save_video(pp_inpainted.permute(1, 2, 3, 0), gen_path, fps=out_fps)
            if opts.source_video is not None:
                audio_out = os.path.join(opts.save_dir, "gen_with_audio.mp4")
                if mux_source_audio(gen_path, opts.source_video, audio_out):
                    print(f"==> [Stabilize] Muxed original audio -> {audio_out}")

            # High-res paste-back: keep native HD sharpness across valid warped regions
            # while smoothly feathering outer borders (or post-warp holes in legacy Option A).
            if do_blend and has_stage2_holes:
                dilate_px = int(getattr(opts, "blend_dilate_px", 1))
                feather_px = int(getattr(opts, "blend_feather_px", 3))
                use_poisson = bool(do_poisson_blend)
                blend_depth_ref = None if use_prewarp_fg_erase else wdepth_hi
                if eff_stage2_backend == "diffueraser":
                    de_dil_eff = (
                        diffueraser_border_mask_dilation
                        if use_prewarp_fg_erase
                        else max(0, int(getattr(opts, "diffueraser_mask_dilation", 8)))
                    )
                    de_scale_to_hi = float(max(warp_w, warp_h)) / float(
                        max(1, int(inpaint_meta.get("max_img_size", 960)))
                    )
                    dilate_px = max(dilate_px, int(round(de_dil_eff * max(1.0, de_scale_to_hi))))
                    feather_px = (
                        0
                        if use_poisson
                        else max(feather_px, 8 if use_prewarp_fg_erase else 10)
                    )
                    if use_fg_decouple:
                        blend_depth_ref = None
                elif use_fg_decouple and not use_prewarp_fg_erase:
                    dilate_px = 0
                    feather_px = 0 if use_poisson else min(feather_px, 2)
                print(
                    f"==> [Stabilize] Compositing HD background output "
                    f"({warp_w}x{warp_h}, dilate={dilate_px}px, feather={feather_px}px, "
                    f"poisson={use_poisson}, fg_protect={blend_depth_ref is not None})..."
                )
                blended_hi = blend_warped_with_inpaint(
                    cond_hi,
                    mask_hi,
                    pp_inpainted,
                    warped_depth_highres=blend_depth_ref,
                    dilate_px=dilate_px,
                    feather_px=feather_px,
                    fg_depth_gap=fg_depth_gap,
                    match_color=False,
                    seamless_poisson=use_poisson,
                    device=opts.device,
                    out_dtype=torch.uint8,
                )
            elif not has_stage2_holes:
                blended_hi = cond_hi.clone()
            else:
                blended_hi = (pp_inpainted.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
                if blended_hi.shape[-2:] != (warp_h, warp_w):
                    blended_hi = F.interpolate(
                        pp_inpainted.permute(1, 0, 2, 3),
                        size=(warp_h, warp_w),
                        mode="bicubic",
                        align_corners=False,
                    ).clamp(0.0, 1.0)
                    blended_hi = (blended_hi.permute(1, 0, 2, 3) * 255.0 + 0.5).to(torch.uint8)

            # Layered Foreground-Background Compositing (when Grounded-SAM-2 masks are active)
            if use_fg_decouple and fg_mask_n1hw is not None:
                bg_clean_path = os.path.join(opts.save_dir, "bg_clean.mp4")
                save_video(blended_hi.permute(1, 2, 3, 0), bg_clean_path, fps=out_fps)

                inst_alphas: dict[int, torch.Tensor] | None = None
                matanyone_meta: dict = {"enabled": False}
                if resolved_matanyone_root is not None:
                    mat_work = Path(opts.save_dir) / "_matanyone_tmp"
                    mat_cfg = MatAnyoneRunConfig(
                        matanyone_root=resolved_matanyone_root,
                        python_exe=getattr(opts, "matanyone_python", None),
                        checkpoint_path=(
                            Path(opts.matanyone_ckpt)
                            if getattr(opts, "matanyone_ckpt", None)
                            else None
                        ),
                        max_size=int(getattr(opts, "matanyone_max_size", 1080)),
                        min_area_ratio=matanyone_min_area_ratio,
                        keep_tmp=keep_intermediate,
                    )
                    try:
                        inst_alphas, matanyone_meta = run_matanyone_alpha_matting(
                            frames_hi.permute(1, 0, 2, 3),
                            fg_mask_n1hw,
                            work_dir=mat_work,
                            cfg=mat_cfg,
                            instance_ids_nhw=fg_inst_nhw,
                        )
                    except MatAnyoneError as exc:
                        print(
                            f"==> [WARN] MatAnyone failed ({exc}); "
                            "falling back cleanly to tightened 2px Guided-Filter matting."
                        )
                        matanyone_meta = {"enabled": False, "fallback_error": str(exc)}
                        inst_alphas = None

                print(
                    f"==> [Stabilize] Stage 3/3: Saved pure static background video -> {bg_clean_path}; "
                    f"compositing all {len(fg_filter_stats.get('kept_ids', []))} rigidly-stabilized "
                    f"foreground instance(s) "
                    f"(matanyone_instances={len(inst_alphas) if inst_alphas else 0})..."
                )
                blended_hi, fg_comp_stats, fg_only_u8 = warp_and_composite_foreground_layer(
                    bg_clean_hi=blended_hi,
                    src_frames_u8=frames_hi.permute(1, 0, 2, 3),
                    fg_mask_n1hw=fg_mask_n1hw,
                    pose_s_n44=pose_s_cpu,
                    pose_t_n44=pose_t_cpu,
                    K_n33=K_warp_cpu,
                    inst_depths=fg_inst_depths,
                    instance_ids_nhw=fg_inst_nhw,
                    inst_alphas=inst_alphas,
                    bg_valid_raw_n1hw=mask_hi.permute(1, 0, 2, 3),
                    bg_wdepth_n1hw=(
                        wdepth_hi.permute(1, 0, 2, 3) if wdepth_hi is not None else None
                    ),
                    crop_box_xyxy=crop_stats.get("crop_box_xyxy"),
                    shadow_extend_px=fg_shadow_px,
                    matte_radius=fg_matte_radius,
                    occl_depth_margin=fg_occl_depth_margin,
                    device=opts.device,
                    return_fg_only=True,
                )
                fg_only_path = os.path.join(opts.save_dir, "fg_only.mp4")
                save_video(fg_only_u8.permute(1, 2, 3, 0), fg_only_path, fps=out_fps)
                del fg_only_u8
                print(f"==> [Stabilize] Saved foreground-only video -> {fg_only_path}")
                fg_report = {
                    "prewarp_fg_erase": bool(use_prewarp_fg_erase),
                    "border_inpaint_backend": eff_stage2_backend,
                    "fg_mask_dir": str(resolved_fg_mask_dir),
                    "fg_instance_dir": (
                        str(resolved_fg_inst_dir) if resolved_fg_inst_dir is not None else None
                    ),
                    "bg_dilate_px": fg_bg_dilate_px,
                    "instance_filter": fg_filter_stats,
                    "matanyone": matanyone_meta,
                    "depth_anchoring": fg_depth_stats,
                    "compositing": fg_comp_stats,
                }
                (Path(opts.save_dir) / "fg_decouple_stats.json").write_text(
                    json.dumps(fg_report, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"==> [Stabilize] Foreground layer composited: "
                    f"frames={fg_comp_stats['frames_with_foreground']}/{n_frames}, "
                    f"avg_fg={fg_comp_stats['mean_composited_fg_ratio']*100:.2f}%, "
                    f"matting={fg_comp_stats['matting_method']}, "
                    f"occl_gated_px={fg_comp_stats['static_occluder_gated_pixels']}"
                )
                if inst_alphas is not None:
                    del inst_alphas

            blended_path = os.path.join(opts.save_dir, "gen_blended.mp4")
            save_video(blended_hi.permute(1, 2, 3, 0), blended_path, fps=out_fps)
            if opts.source_video is not None:
                blended_audio = os.path.join(opts.save_dir, "gen_blended_with_audio.mp4")
                if mux_source_audio(blended_path, opts.source_video, blended_audio):
                    print(f"==> [Stabilize] Muxed original audio -> {blended_audio}")

            # HD side-by-side comparison video (uint8 to keep RAM low at 720p/1080p)
            interval_hi = torch.full((3, n_frames, warp_h, 24), 255, dtype=torch.uint8)
            viz_hi = torch.cat((frames_hi, interval_hi, blended_hi), dim=3)
            save_video(
                viz_hi.permute(1, 2, 3, 0),
                os.path.join(opts.save_dir, "viz_blended.mp4"),
                fps=out_fps,
            )
            del frames_hi, cond_hi, mask_hi, wdepth_hi, pp_inpainted, blended_hi, viz_hi
            if use_fg_decouple:
                del pose_s_cpu, pose_t_cpu, K_warp_cpu, fg_mask_n1hw
                fg_inst_nhw = None

            if not keep_intermediate and inpaint_work_dir is not None and inpaint_work_dir.is_dir():
                shutil.rmtree(inpaint_work_dir, ignore_errors=True)
                print(f"==> [Stabilize] Cleaned temporary {eff_stage2_backend} workspace: {inpaint_work_dir}")

            print(
                f"==> [Stabilize] {inpaint_backend} completed! HD blended video: {blended_path}"
            )
            return

        # ==================== Legacy 5B Diffusion Backend (100% compatible) ====================
        if do_blend and not opts.render_only:
            frames_hi_u8 = frames_u8.permute(1, 0, 2, 3).contiguous()
            cond_hi_u8 = cond_u8.permute(1, 0, 2, 3).contiguous()
            mask_hi_f16 = mask_f16.permute(1, 0, 2, 3).contiguous()
            wdepth_hi_f16 = (
                wdepth_f16.permute(1, 0, 2, 3).contiguous()
                if (fg_protect and wdepth_f16 is not None)
                else None
            )
        else:
            frames_hi_u8 = cond_hi_u8 = mask_hi_f16 = wdepth_hi_f16 = None

        # Resize to diffusion resolution in mini-batches (conservative mask + zero black bleed)
        frames_rs = torch.empty((n_frames, 3, sample_h, sample_w), dtype=torch.float32)
        cond_rs = torch.empty((n_frames, 3, sample_h, sample_w), dtype=torch.float32)
        mask_rs = torch.empty((n_frames, 1, sample_h, sample_w), dtype=torch.float32)
        for s in range(0, n_frames, 32):
            e = min(s + 32, n_frames)
            frames_rs[s:e] = F.interpolate(
                frames_u8[s:e].float() / 255.0,
                size=(sample_h, sample_w),
                mode="bilinear",
                align_corners=False,
            )
            c_rs, m_rs, _ = downsample_masked_video_and_mask(
                cond_u8[s:e].float() / 255.0,
                mask_f16[s:e].float(),
                (sample_h, sample_w),
            )
            cond_rs[s:e] = c_rs * m_rs
            mask_rs[s:e] = m_rs
        del frames_u8, cond_u8, mask_f16
        if wdepth_f16 is not None:
            del wdepth_f16

        save_video(
            frames_rs.permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, "input.mp4"),
            fps=out_fps,
        )
        save_video(
            cond_rs.permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, "render.mp4"),
            fps=out_fps,
        )
        save_video(
            mask_rs.repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
            os.path.join(opts.save_dir, "mask.mp4"),
            fps=out_fps,
        )
        hole_pct = float((1.0 - mask_rs).mean().item()) * 100.0
        print(f"==> [Stabilize] Saved input/render/mask.mp4 (avg hole ratio = {hole_pct:.2f}%)")

        if opts.render_only:
            print("==> [Stabilize] --render_only enabled; stopping before diffusion.")
            return

        # 6. Load diffusion pipeline (only after BLIP-2 and DepthCrafter are completely freed)
        print("==> [Stabilize] Loading TrajectoryCrafter diffusion pipeline...")
        self.setup_diffusion(opts)

        frames_01 = frames_rs.permute(1, 0, 2, 3).unsqueeze(0)  # [1, 3, N, H, W]
        cond_all = cond_rs.permute(1, 0, 2, 3).unsqueeze(0)
        valid_mask_all = mask_rs.permute(1, 0, 2, 3).unsqueeze(0)  # [1, 1, N, H, W], 1=valid
        mask_all = (1.0 - valid_mask_all) * 255.0

        # 7. Sliding-window diffusion with color calibration, hybrid reference & resume cache
        chunk_dir = Path(opts.save_dir) / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        accum = torch.zeros((3, n_frames, sample_h, sample_w), dtype=torch.float32)
        weight_sum = torch.zeros((1, n_frames, 1, 1), dtype=torch.float32)
        prev_chunk_info: tuple[int, int, torch.Tensor] | None = None

        for c_idx, (s, e) in enumerate(windows):
            cache_file = chunk_dir / f"chunk_{c_idx:03d}_{s}_{e}.pt"
            valid_len = e - s

            if (not opts.no_resume) and cache_file.is_file():
                gen_chunk = torch.load(cache_file, map_location="cpu", weights_only=True).float()
                if gen_chunk.shape == (3, valid_len, sample_h, sample_w):
                    print(
                        f"==> [Stabilize] Resumed cached chunk {c_idx + 1}/{len(windows)} "
                        f"[{s}..{e - 1}] from {cache_file.name}"
                    )
                else:
                    gen_chunk = None
            else:
                gen_chunk = None

            if gen_chunk is None:
                print(
                    f"==> [Stabilize] Running diffusion chunk {c_idx + 1}/{len(windows)}: "
                    f"frames [{s}..{e - 1}] (len={valid_len}, cfg={opts.diffusion_guidance_scale})"
                )
                c_video = cond_all[:, :, s:e].clone()
                c_mask = mask_all[:, :, s:e].clone()
                prev_ov_slice: torch.Tensor | None = None

                if prev_chunk_info is not None:
                    prev_s, prev_e, prev_vid = prev_chunk_info
                    ov_start = max(s, prev_s)
                    ov_end = min(e, prev_e)
                    if ov_end > ov_start:
                        prev_ov_slice = prev_vid[
                            :, ov_start - prev_s : ov_end - prev_s
                        ].unsqueeze(0)
                        # Only carry previous chunk's inpainted pixels into hole regions so
                        # valid projected pixels stay geometrically sharp (prevents chunk-tail drift).
                        sl = slice(ov_start - s, ov_end - s)
                        hole_ov = c_mask[:, :, sl] > 127.5
                        hole_ov_rgb = hole_ov.expand_as(prev_ov_slice)
                        c_video[:, :, sl] = torch.where(
                            hole_ov_rgb, prev_ov_slice, c_video[:, :, sl]
                        )
                        c_mask[:, :, sl] = 0.0

                c_ref = build_hybrid_reference(
                    frames_01[:, :, s:e], prev_ov_slice, max_ref=10
                )
                c_video_pad, c_mask_pad, _ = pad_chunk_to_cogvideo_length(
                    c_video, c_mask
                )
                gen_length = int(c_video_pad.shape[2])
                generator = torch.Generator(device=opts.device).manual_seed(
                    int(opts.seed) + c_idx
                )

                with torch.no_grad():
                    sample = self.pipeline(
                        chunk_prompts[c_idx],
                        num_frames=gen_length,
                        negative_prompt=opts.negative_prompt,
                        height=sample_h,
                        width=sample_w,
                        generator=generator,
                        guidance_scale=opts.diffusion_guidance_scale,
                        num_inference_steps=opts.diffusion_inference_steps,
                        video=c_video_pad,
                        mask_video=c_mask_pad,
                        reference=c_ref,
                    ).videos

                gen_chunk = sample[0][:, :valid_len].detach().cpu().float()
                if do_color_match:
                    gen_chunk = match_color_and_luminance(
                        gen_chunk,
                        cond_all[0, :, s:e],
                        valid_mask_all[0, :, s:e],
                        ref_smooth_window=7,
                    )
                torch.save(gen_chunk.to(torch.float16), cache_file)
                torch.cuda.empty_cache()

            prev_chunk_info = (s, e, gen_chunk)
            left_ov = (windows[c_idx - 1][1] - s) if c_idx > 0 else 0
            right_ov = (e - windows[c_idx + 1][0]) if c_idx < len(windows) - 1 else 0
            w_chunk = cosine_blend_weights(
                valid_len=valid_len,
                left_overlap=left_ov,
                right_overlap=right_ov,
            )
            accum[:, s:e] += gen_chunk * w_chunk
            weight_sum[:, s:e] += w_chunk

        final_gen = (accum / weight_sum.clamp_min(1e-6)).clamp(0.0, 1.0)
        if do_color_match:
            final_gen = match_color_and_luminance(
                final_gen,
                cond_all[0],
                valid_mask_all[0],
                ref_smooth_window=9,
            )
        gen_path = os.path.join(opts.save_dir, "gen.mp4")
        save_video(final_gen.permute(1, 2, 3, 0), gen_path, fps=out_fps)

        if opts.source_video is not None:
            audio_out = os.path.join(opts.save_dir, "gen_with_audio.mp4")
            if mux_source_audio(gen_path, opts.source_video, audio_out):
                print(f"==> [Stabilize] Muxed original audio -> {audio_out}")

        # Side-by-side comparison video (pure diffusion)
        left = frames_01[0].cpu().float()
        interval = torch.ones((3, n_frames, sample_h, 24), dtype=torch.float32)
        viz = torch.cat((left, interval, final_gen), dim=3)
        save_video(
            viz.permute(1, 2, 3, 0),
            os.path.join(opts.save_dir, "viz.mp4"),
            fps=out_fps,
        )

        # High-resolution foreground-protected composite (keeps sharp HD pixels, fills only holes)
        if do_blend and cond_hi_u8 is not None and mask_hi_f16 is not None and frames_hi_u8 is not None:
            dilate_px = int(getattr(opts, "blend_dilate_px", 1))
            feather_px = int(getattr(opts, "blend_feather_px", 3))
            print(
                f"==> [Stabilize] Compositing HD foreground-protected output "
                f"({warp_w}x{warp_h}, dilate={dilate_px}px, feather={feather_px}px, "
                f"fg_protect={fg_protect})..."
            )
            blended_hi = blend_warped_with_inpaint(
                cond_hi_u8,
                mask_hi_f16,
                final_gen,
                warped_depth_highres=wdepth_hi_f16,
                dilate_px=dilate_px,
                feather_px=feather_px,
                fg_depth_gap=fg_depth_gap,
                match_color=do_color_match,
                out_dtype=torch.uint8,
            )
            if use_fg_decouple and fg_mask_n1hw is not None:
                bg_clean_path = os.path.join(opts.save_dir, "bg_clean.mp4")
                save_video(blended_hi.permute(1, 2, 3, 0), bg_clean_path, fps=out_fps)
                blended_hi, fg_comp_stats, fg_only_u8 = warp_and_composite_foreground_layer(
                    bg_clean_hi=blended_hi,
                    src_frames_u8=frames_hi_u8.permute(1, 0, 2, 3),
                    fg_mask_n1hw=fg_mask_n1hw,
                    pose_s_n44=pose_s_cpu,
                    pose_t_n44=pose_t_cpu,
                    K_n33=K_warp_cpu,
                    inst_depths=fg_inst_depths,
                    instance_ids_nhw=fg_inst_nhw,
                    bg_valid_raw_n1hw=mask_hi_f16.permute(1, 0, 2, 3),
                    bg_wdepth_n1hw=(
                        wdepth_hi_f16.permute(1, 0, 2, 3) if wdepth_hi_f16 is not None else None
                    ),
                    crop_box_xyxy=crop_stats.get("crop_box_xyxy"),
                    shadow_extend_px=fg_shadow_px,
                    matte_radius=fg_matte_radius,
                    occl_depth_margin=fg_occl_depth_margin,
                    device=opts.device,
                    return_fg_only=True,
                )
                fg_only_path = os.path.join(opts.save_dir, "fg_only.mp4")
                save_video(fg_only_u8.permute(1, 2, 3, 0), fg_only_path, fps=out_fps)
                del fg_only_u8
                print(f"==> [Stabilize] Saved foreground-only video -> {fg_only_path}")
                (Path(opts.save_dir) / "fg_decouple_stats.json").write_text(
                    json.dumps(
                        {"depth_anchoring": fg_depth_stats, "compositing": fg_comp_stats},
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            blended_path = os.path.join(opts.save_dir, "gen_blended.mp4")
            save_video(blended_hi.permute(1, 2, 3, 0), blended_path, fps=out_fps)

            if opts.source_video is not None:
                blended_audio = os.path.join(opts.save_dir, "gen_blended_with_audio.mp4")
                if mux_source_audio(blended_path, opts.source_video, blended_audio):
                    print(f"==> [Stabilize] Muxed original audio -> {blended_audio}")

            # HD side-by-side comparison video
            interval_hi = torch.full((3, n_frames, warp_h, 24), 255, dtype=torch.uint8)
            viz_hi = torch.cat((frames_hi_u8, interval_hi, blended_hi), dim=3)
            save_video(
                viz_hi.permute(1, 2, 3, 0),
                os.path.join(opts.save_dir, "viz_blended.mp4"),
                fps=out_fps,
            )
            del blended_hi, viz_hi, frames_hi_u8, cond_hi_u8, mask_hi_f16, wdepth_hi_f16
            print(f"==> [Stabilize] HD blended output saved to: {blended_path}")

        # Clean up large temporary chunk tensor caches after final video is safely written
        if not keep_intermediate and chunk_dir.is_dir():
            shutil.rmtree(chunk_dir, ignore_errors=True)
            print(f"==> [Stabilize] Cleaned temporary chunk cache: {chunk_dir}")

        print(f"==> [Stabilize] Completed! Pure diffusion saved to: {gen_path}")

    def run_gradio(self, input_video, stride, radius_scale, pose, steps, seed):
        frames = read_video_frames(
            input_video, self.opts.video_length, stride, self.opts.max_res
        )
        prompt = self.get_caption(self.opts, frames[self.opts.video_length // 2])
        # depths= self.depth_estimater.infer(frames, opts.near, opts.far).to(opts.device)
        depths = self.depth_estimater.infer(
            frames,
            self.opts.near,
            self.opts.far,
            self.opts.depth_inference_steps,
            self.opts.depth_guidance_scale,
            window_size=self.opts.window_size,
            overlap=self.opts.overlap,
        ).to(self.opts.device)
        frames = (
            torch.from_numpy(frames).permute(0, 3, 1, 2).to(self.opts.device) * 2.0
            - 1.0
        )  # 49 576 1024 3 -> 49 3 576 1024, [-1,1]
        num_frames = frames.shape[0]
        assert num_frames == self.opts.video_length
        radius_scale = float(radius_scale)
        radius = (
            depths[0, 0, depths.shape[-2] // 2, depths.shape[-1] // 2].cpu()
            * radius_scale
        )
        radius = min(radius, 5)
        cx = 512.0  # depths.shape[-1]//2
        cy = 288.0  # depths.shape[-2]//2
        f = 500  # 500.
        K = (
            torch.tensor([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
            .repeat(num_frames, 1, 1)
            .to(self.opts.device)
        )
        c2w_init = (
            torch.tensor(
                [
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            .to(self.opts.device)
            .unsqueeze(0)
        )

        # import pdb
        # pdb.set_trace()
        theta, phi, r, x, y = [float(i) for i in pose.split(';')]
        # theta,phi,r,x,y = [float(i) for i in theta.split()],[float(i)
        # for i in phi.split()],[float(i)
        # for i in r.split()],[float(i) for i in x.split()],[float(i) for i in y.split()]
        # target mode
        poses = generate_traj_specified(
            c2w_init, theta, phi, r * radius, x, y, num_frames, self.opts.device
        )
        poses[:, 2, 3] = poses[:, 2, 3] + radius
        pose_s = poses[self.opts.anchor_idx : self.opts.anchor_idx + 1].repeat(
            num_frames, 1, 1
        )
        pose_t = poses

        warped_images = []
        masks = []
        for i in tqdm(range(self.opts.video_length)):
            warped_frame2, mask2, warped_depth2, flow12 = self.funwarp.forward_warp(
                frames[i : i + 1],
                None,
                depths[i : i + 1],
                pose_s[i : i + 1],
                pose_t[i : i + 1],
                K[i : i + 1],
                None,
                self.opts.mask,
                twice=False,
            )
            warped_images.append(warped_frame2)
            masks.append(mask2)
        cond_video = (torch.cat(warped_images) + 1.0) / 2.0
        cond_masks = torch.cat(masks)

        frames = F.interpolate(
            frames, size=self.opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_video = F.interpolate(
            cond_video, size=self.opts.sample_size, mode='bilinear', align_corners=False
        )
        cond_masks = F.interpolate(
            cond_masks, size=self.opts.sample_size, mode='nearest'
        )
        save_video(
            (frames.permute(0, 2, 3, 1) + 1.0) / 2.0,
            os.path.join(self.opts.save_dir, 'input.mp4'),
            fps=self.opts.fps,
        )
        save_video(
            cond_video.permute(0, 2, 3, 1),
            os.path.join(self.opts.save_dir, 'render.mp4'),
            fps=self.opts.fps,
        )
        save_video(
            cond_masks.repeat(1, 3, 1, 1).permute(0, 2, 3, 1),
            os.path.join(self.opts.save_dir, 'mask.mp4'),
            fps=self.opts.fps,
        )

        frames = (frames.permute(1, 0, 2, 3).unsqueeze(0) + 1.0) / 2.0
        frames_ref = frames[:, :, :10, :, :]
        cond_video = cond_video.permute(1, 0, 2, 3).unsqueeze(0)
        cond_masks = (1.0 - cond_masks.permute(1, 0, 2, 3).unsqueeze(0)) * 255.0
        generator = torch.Generator(device=self.opts.device).manual_seed(seed)

        # del self.depth_estimater
        # del self.caption_processor
        # del self.captioner
        # gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            sample = self.pipeline(
                prompt,
                num_frames=self.opts.video_length,
                negative_prompt=self.opts.negative_prompt,
                height=self.opts.sample_size[0],
                width=self.opts.sample_size[1],
                generator=generator,
                guidance_scale=self.opts.diffusion_guidance_scale,
                num_inference_steps=steps,
                video=cond_video,
                mask_video=cond_masks,
                reference=frames_ref,
            ).videos
        save_video(
            sample[0].permute(1, 2, 3, 0),
            os.path.join(self.opts.save_dir, 'gen.mp4'),
            fps=self.opts.fps,
        )

        viz = True
        if viz:
            tensor_left = frames[0].to(self.opts.device)
            tensor_right = sample[0].to(self.opts.device)
            interval = torch.ones(3, 49, 384, 30).to(self.opts.device)
            result = torch.cat((tensor_left, interval, tensor_right), dim=3)
            result_reverse = torch.flip(result, dims=[1])
            final_result = torch.cat((result, result_reverse[:, 1:, :, :]), dim=1)
            save_video(
                final_result.permute(1, 2, 3, 0),
                os.path.join(self.opts.save_dir, 'viz.mp4'),
                fps=self.opts.fps * 2,
            )
        return os.path.join(self.opts.save_dir, 'viz.mp4')
