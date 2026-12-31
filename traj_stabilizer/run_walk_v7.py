"""Render walk V7.1--7.4 from the cached V4 input and camera bundle.

python traj_stabilizer/run_walk_v7.py /path/to/walk_v4/video_6dof /new/output
"""
import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from run_walk_v3 import encoder, ground_maps
from run_walk_v5 import (H, W, COARSE, GRID, actor_depths, inside, inverse_depth,
                         prepare_actors, sample)
from run_walk_v6 import camera_maps
from walk_geometry_v7 import camera_plane, contour_offsets, global_map, scene_residual, RigidGrid
from walk_shoe_repair import find_repairs

MODES = ['independent', 'actor_offset', 'scene_residual', 'arap']
NEIGHBORS = [-2, 2, -5, 5, -10, 10, -18, 18, -30, 30]


def projections(bundle, ks, rel, ground, sx, sy):
    depths, nodes, supports = [], [], []
    for i, obs in enumerate(bundle['sparse_obs']):
        k = ks[i]
        invz = inverse_depth(obs, rel[i], k, ground[i], sx, sy)
        rays = COARSE @ np.linalg.inv(k)[:, :2].T + np.linalg.inv(k)[:, 2]
        uv = (rays-invz[..., None]*rel[i, :3, 3]) @ rel[i, :3, :3] @ k.T
        nodes.append((uv[..., :2]/uv[..., 2:]).astype('f'))
        xy = (np.asarray(obs)[:, :2]*[sx/8, sy/8]).astype(int)
        hist = np.zeros_like(invz)
        x, y = xy.T
        valid = (x >= 0) & (y >= 0) & (x < hist.shape[1]) & (y < hist.shape[0])
        np.add.at(hist, (y[valid], x[valid]), 1)
        density = cv.GaussianBlur(hist, (0, 0), 4)
        supports.append(np.clip(density/.24, 0, 1))
        depths.append(invz)
    return depths, nodes, supports


def fill_exposed(i, holes, image, clean, sources, exclude, invz, src_pose, dst_pose, ks, blend):
    """Reproject only revealed pixels. Require agreement from two unmasked donors."""
    y, x = np.nonzero(holes)
    if not len(y):
        return 0
    ref = clean[y, x].astype('f')
    original = image[y, x].astype('f')
    p = np.stack([x, y, np.ones(len(x))], 1)
    rho = sample(invz, ((p[:, None, :2]-3.5)/8).astype('f'))
    world = (p @ np.linalg.inv(ks[i]).T-rho*dst_pose[i, :3, 3]) @ dst_pose[i, :3, :3]
    samples, valid = [], []
    for step in NEIGHBORS:
        j = i+step
        if not 0 <= j < len(ks):
            continue
        camera = world @ src_pose[j, :3, :3].T + rho*src_pose[j, :3, 3]
        q = camera @ ks[j].T
        uv = (q[:, :2]/np.maximum(q[:, 2:], 1e-5)).astype('f')[:, None, :]
        ok = inside(uv)[:, 0] & (camera[:, 2] > 0)
        ok &= sample(exclude[j], uv, cv.INTER_NEAREST)[:, 0] == 0
        rgb = sample(sources[j], uv)[:, 0].astype('f')
        # Avoid pulling in unrelated objects and replacing contact shadows.
        ok &= np.max(np.abs(rgb-ref), axis=1) < 46
        samples.append(rgb)
        valid.append(ok)
    if len(samples) < 2:
        image[y, x] = ref
        return 0
    colors = np.stack(samples)
    good = np.stack(valid)
    result = ref.copy()
    recovered = np.zeros(len(y), bool)
    for idx in range(len(colors)-1):
        match = np.max(abs(colors[idx+1:]-colors[idx]), axis=2) < 14
        use = good[idx] & ~recovered & np.any(match & good[idx+1:], axis=0)
        result[use] = colors[idx, use]
        recovered |= use
    # Taper the donor at uncertain pixels and feather into the observed
    # sidewalk outside the old silhouette. Do not reintroduce the old actor.
    confidence = np.zeros_like(holes, dtype='f')
    confidence[y, x] = recovered
    support = cv.GaussianBlur(confidence, (5, 5), .85)[y, x, None]
    result = ref + (result-ref)*support
    image[y, x] = np.rint(original+(result-original)*blend[y, x, None]).astype('uint8')
    return int(recovered.sum())


def render_scene(src, clean, uv, bg_uv):
    frame = sample(src, uv)
    outside = ~inside(uv)
    if outside.any():
        frame[outside] = sample(clean, GRID+uv-bg_uv)[outside]
    return frame


def matte(mask, uv):
    # Retain a one-pixel source collar to protect hair and motion blur.
    alpha = cv.GaussianBlur(cv.dilate(mask, np.ones((3, 3), np.uint8)).astype('f'), (5, 5), .78)
    return cv.remap(alpha, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)


def composite(image, src, uv, alpha):
    use = alpha > .001
    weight = alpha[use, None]
    out = image.copy()
    out[use] = np.rint((1-weight)*image[use] + weight*sample(src, uv)[use]).astype('uint8')
    return out


def read_sources(path, frames, n):
    needed = {i+j for i in frames for j in [0]+NEIGHBORS if 0 <= i+j < n}
    cap = cv.VideoCapture(str(path))
    sources = {}
    try:
        if abs(cap.get(cv.CAP_PROP_FPS)-30) > .05:
            raise ValueError('Expected a 30 FPS walk input')
        for i in range(max(needed)+1):
            if not cap.grab():
                raise RuntimeError(f'Cannot decode frame {i}')
            if i in needed:
                ok, src = cap.retrieve()
                if not ok or src.shape != (H, W, 3):
                    raise ValueError(f'Invalid input frame {i}')
                sources[i] = src
    finally:
        cap.release()
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frames', type=int, nargs='+', help='Diagnostic frames (zero based)')
    args = parser.parse_args()
    cv.setNumThreads(2)
    directory = Path(json.loads((args.baseline/'fg_decouple_stats.json').read_text())['fg_instance_dir'])
    bundle = torch.load(directory.parent/'trajectorycrafter_poses.pt', map_location='cpu', weights_only=False)
    n = len(bundle['pose_s'])
    frames = args.frames or list(range(n))
    if frames != sorted(set(frames)) or frames[0] < 0 or frames[-1] >= n:
        parser.error('Expected increasing valid frame indices')
    sx, sy = W/bundle['width'], H/bundle['height']
    ks = np.diag([sx, sy, 1]) @ bundle['K_orig'].double().numpy()
    s, t = [bundle['pose_'+name].double().numpy() for name in ('s', 't')]
    rel = t @ np.linalg.inv(s)
    ground = ground_maps(bundle, W, H)
    masks, _, feet, touches = prepare_actors(bundle, directory)
    torso, _ = actor_depths(ground, rel, ks, feet)
    planes = [camera_plane(r[:3, :3], r[:3, 3], k, z) for r, k, z in zip(rel, ks, torso)]
    depth, bg_nodes, support = projections(bundle, ks, rel, ground, sx, sy)
    offsets = contour_offsets(masks, feet, planes, bg_nodes)
    print('Actor offset norm (median, max)', np.percentile(np.linalg.norm(offsets, axis=1), [50, 100]))
    patches, refs = find_repairs(args.baseline/'input.mp4', masks, touches)
    print('Shoe donors', {i: patch.donor for i, patch in patches.items()})
    sources = read_sources(args.baseline/'input.mp4', frames, n)
    exclude = [cv.dilate(m, np.ones((7, 7), np.uint8)) for m in masks]
    rigid = RigidGrid()
    last = -1
    rows = []
    folders = [args.output/f'walk_v7.{j}'/'video_6dof' for j in range(1, 5)]
    gap = np.zeros((H, 24, 3), np.uint8)
    with ExitStack() as stack:
        bg = cv.VideoCapture(str(args.baseline/'bg_clean.mp4'))
        stack.callback(bg.release)
        writers = []
        for folder in folders:
            folder.mkdir(parents=True)
            writers.append([stack.enter_context(encoder(folder/(name+'.mp4'), width, H, 30))
                            for name, width in [('gen_blended', W), ('viz_blended', W*2+24)]])
        for count, i in enumerate(frames):
            if i != last+1:
                rigid.last = None
                bg.set(cv.CAP_PROP_POS_FRAMES, i)
            last = i
            ok, clean = bg.read()
            if not ok or clean.shape != (H, W, 3):
                raise RuntimeError(f'Bad cached background at {i}')
            src = sources[i]
            bg_uv, fg_uv = camera_maps(rel[i, :3, :3], rel[i, :3, 3], ks[i], torso[i],
                                       depth[i], np.s_[:, :])
            moved = planes[i].copy()
            moved[:2] += offsets[i, :, None]*moved[2]
            adjusted = cv.perspectiveTransform(GRID, np.linalg.inv(moved))
            # Both layer experiments share exactly the same de-occluded background.
            fixed = sample(src, bg_uv)
            outside = ~inside(bg_uv)
            fixed[outside] = clean[outside]
            old_alpha = sample(cv.GaussianBlur(exclude[i].astype('f'), (7, 7), 1.), bg_uv)
            old = (old_alpha > .01) & ~outside
            alphas = [matte(masks[i], uv) for uv in (fg_uv, adjusted)]
            exposed = [old & (alpha < .999) for alpha in alphas]
            holes = exposed[0] | exposed[1]
            recovered = fill_exposed(i, holes, fixed, clean, sources, exclude, depth[i], s, t, ks, old_alpha)
            hom = global_map(bg_uv)
            scene = scene_residual(hom, bg_uv, depth[i], support[i])
            mesh = rigid.warp(hom, bg_uv, fg_uv, masks[i], cv.cvtColor(src, cv.COLOR_BGR2GRAY))
            # Reject folded cells before encoding.
            dx = mesh[:-1, 1:]-mesh[:-1, :-1]
            dy = mesh[1:, :-1]-mesh[:-1, :-1]
            minimum = float((dx[..., 0]*dy[..., 1]-dx[..., 1]*dy[..., 0]).min())
            if not minimum > 0:
                raise ValueError(f'Folded mesh at frame {i}')
            rows.append([i, *offsets[i], exposed[0].sum(), exposed[1].sum(),
                         holes.sum(), recovered, minimum])
            for j, uv in enumerate((fg_uv, adjusted, scene, mesh)):
                if j < 2:
                    frame = composite(fixed, src, uv, alphas[j])
                else:
                    frame = render_scene(src, clean, uv, bg_uv)
                if i in patches:
                    patch = patches[i]
                    patch.composite(frame, uv, refs[patch.donor], masks[patch.donor])
                output, side = writers[j]
                output.write(frame.tobytes())
                side.write(np.hstack((src, gap, frame)).tobytes())
            if count % 25 == 0:
                print('Rendered', count+1, '/', len(frames), flush=True)
    for folder, mode in zip(folders, MODES):
        (folder/'info.json').write_text(json.dumps(dict(mode=mode, frames=len(frames), fps=30,
            width=W, height=H, base=str(args.baseline)), indent=2))
    np.savetxt(args.output/'geometry.csv', rows, delimiter=',', fmt='%.6f',
               header='frame,dx,dy,exposed_v71,exposed_v72,union,from_donors,min_jacobian_v74')
    (args.output/'repairs.json').write_text(json.dumps({i: asdict(p) for i, p in patches.items()
                                                       if i in frames}, indent=2))
    print('Done', len(frames), flush=True)


if __name__ == '__main__':
    main()
