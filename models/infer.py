import gc
import inspect
import os
import numpy as np
import torch

from diffusers.training_utils import set_seed
# from models.depth_crafter_ppl import DepthCrafterPipeline
# from models.unet import DiffusersUNetSpatioTemporalConditionModelDepthCrafter
from DepthCrafter.depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
from DepthCrafter.depthcrafter.unet import DiffusersUNetSpatioTemporalConditionModelDepthCrafter

class DepthCrafterDemo:
    def __init__(
        self,
        unet_path: str,
        pre_train_path: str,
        cpu_offload: str = "model",
        device: str = "cuda:0",
        vae_chunk_size: int = 4,
    ):
        self.vae_chunk_size = max(1, int(vae_chunk_size))
        unet = DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
            unet_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
        )
        # load weights of other components from the provided checkpoint
        self.pipe = DepthCrafterPipeline.from_pretrained(
            pre_train_path,
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
        )

        # for saving memory, we can offload the model to CPU, or even run the model sequentially to save more memory
        if cpu_offload is not None and str(cpu_offload).lower() != "none":
            if cpu_offload == "sequential":
                # This will slow, but save more memory
                self.pipe.enable_sequential_cpu_offload()
            elif cpu_offload == "model":
                self.pipe.enable_model_cpu_offload()
            else:
                raise ValueError(f"Unknown cpu offload option: {cpu_offload}")
        else:
            self.pipe.to(device)
        # enable attention slicing, VAE slicing/tiling (when available), and xformers memory efficient attention
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
        except Exception as e:
            print(e)
            print("Xformers is not enabled")
        self.pipe.enable_attention_slicing()
        if hasattr(self.pipe, "vae"):
            if hasattr(self.pipe.vae, "enable_slicing"):
                self.pipe.vae.enable_slicing()
            if hasattr(self.pipe.vae, "enable_tiling"):
                self.pipe.vae.enable_tiling()

        # Clamp DepthCrafter's 2D frame-by-frame VAE encoder chunk_size to prevent multi-GiB
        # activation spikes on long high-res videos (mathematically identical output).
        if hasattr(self.pipe, "encode_vae_video"):
            orig_encode_vae_video = self.pipe.encode_vae_video
            max_chunk = self.vae_chunk_size

            def _clamped_encode_vae_video(video, chunk_size=14, *args, **kwargs):
                eff_chunk = max(1, min(int(chunk_size), max_chunk))
                return orig_encode_vae_video(video, eff_chunk, *args, **kwargs)

            self.pipe.encode_vae_video = _clamped_encode_vae_video

    def infer(
        self,
        frames,
        near,
        far,
        num_denoising_steps: int,
        guidance_scale: float,
        window_size: int = 110,
        overlap: int = 25,
        seed: int = 42,
        track_time: bool = True,
        return_raw_disp: bool = False,
        decode_chunk_size: int | None = None,
    ):
        set_seed(seed)

        pipe_kwargs = {
            "height": frames.shape[1],
            "width": frames.shape[2],
            "output_type": "np",
            "guidance_scale": guidance_scale,
            "num_inference_steps": num_denoising_steps,
            "window_size": window_size,
            "overlap": overlap,
            "track_time": track_time,
        }
        eff_decode = self.vae_chunk_size if decode_chunk_size is None else max(1, int(decode_chunk_size))
        try:
            sig_params = inspect.signature(self.pipe.__call__).parameters
            if "decode_chunk_size" in sig_params:
                pipe_kwargs["decode_chunk_size"] = eff_decode
        except Exception:
            pass

        # inference the depth map using the DepthCrafter pipeline
        with torch.inference_mode():
            res = self.pipe(frames, **pipe_kwargs).frames[0]
        # convert the three-channel output to a single channel depth map
        res = res.sum(-1) / res.shape[-1]
        # normalize the depth map to [0, 1] across the whole video
        denom = max(float(res.max() - res.min()), 1e-8)
        depths = (res - res.min()) / denom
        depths = torch.from_numpy(depths.astype(np.float32)).unsqueeze(1)
        if return_raw_disp:
            return depths
        depths *= 3900  # compatible with da output
        depths[depths < 1e-5] = 1e-5
        depths = 10000.0 / depths
        depths = depths.clip(near, far)

        return depths
