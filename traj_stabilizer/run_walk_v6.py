"""Four walk experiments on the V5.3 full-translation camera path.

python traj_stabilizer/run_walk_v6.py /path/to/walk_v4/video_6dof /new/output
"""
import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from run_walk_v3 import encoder, ground_maps
from run_walk_v5 import (COARSE, GRID, H, W, actor_depths, inside, inverse_depth,
                         prepare_actors, sample, smooth)
from walk_shoe_repair import find_repairs

MODES = ('structure', 'adaptive_context', 'structure_context_temporal', 'temporal_shoes')
STEP = 4


def camera_maps(rotation, translation, k, depth, invz, roi):
    """Use the same background and subject inverse projections as walk V5.3."""
    invk = np.linalg.inv(k)
    backwards = k @ rotation.T @ invk
    rays = COARSE @ invk[:, :2].T + invk[:, 2]
    q = (rays - invz[..., None]*translation) @ rotation @ k.T
    residual = q[..., :2]/q[..., 2:] - cv.perspectiveTransform(COARSE, backwards)
    bmap = cv.perspectiveTransform(GRID, backwards)
    bmap += cv.resize(residual.astype('f'), (W, H), interpolation=cv.INTER_LINEAR)
    plane = rotation.copy()
    plane[:, 2] += translation/depth
    fmap = cv.perspectiveTransform(GRID[roi], np.linalg.inv(k @ plane @ invk))
    return bmap, fmap


def protect_context(mask, distance, box, feet, x0):
    """Keep original pixels near hair, sleeves, the leg gap and contact shadows."""
    _, top, height = box
    y, x = np.indices(mask.shape, dtype='f')
    rel = (y-top)/height
    radius = 10 + 3*(1-smooth((rel-.16)/.08))
    radius += 10*smooth((rel-.78)/.16)
    weight = 1-smooth((distance-radius)/44)
    # Anisotropic region follows the ground below each shoe, including its shadow.
    for fx, fy in feet.astype('f'):
        d = np.hypot((x+x0-fx)/28, (y-fy-6)/20)
        weight = np.maximum(weight, 1-smooth((d-1)/1.4))
    # Preserve the original gaps between the two trouser legs for narrow strides.
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((1, 29), np.uint8))
    gap = cv.distanceTransform(1-closed, cv.DIST_L2, 5)
    weight = np.maximum(weight, smooth((rel-.52)/.15)*(1-smooth((gap-5)/36)))
    return weight.astype('f')


def line_constraints(gray, distance, detector):
    """Tie nearby mesh nodes along long background segments to one displacement weight."""
    segments = detector.detect(gray)[0]
    height, width = gray.shape
    pins = np.zeros_like(gray, dtype='f')
    count = 0
    if segments is not None:
        for x, y, u, v in segments.reshape(-1, 4):
            length = np.hypot(u-x, v-y)
            if length < 36:
                continue
            xx = np.linspace(x, u, int(length/3)+1).round().astype(int).clip(0, width-1)
            yy = np.linspace(y, v, len(xx)).round().astype(int).clip(0, height-1)
            d = distance[yy, xx]
            if d.min() > 68 or np.mean(d < 2) > .15:
                continue
            # Use the closest approach, so a thin lamp post cannot fold into
            # the silhouette when parallax is larger than the visible gap.
            value = float(1-smooth((d.min()-13)/55))
            if value < .015:
                continue
            cv.line(pins, (xx[0], yy[0]), (xx[-1], yy[-1]), value, 5)
            count += 1
    # Couple both edges of thin features. Expand constraints gradually away
    # from lines to avoid a narrow visible stretch next to the protected area.
    pins = cv.dilate(pins, np.ones((11, 11), np.uint8))
    return cv.resize(pins, (width//STEP, height//STEP), interpolation=cv.INTER_AREA), count


def solve_mesh(target, pins, history=None):
    """Screened Laplacian on a regular grid, with subject, line and temporal anchors."""
    shape = pins.shape[::-1]
    goal = cv.resize(target, shape, interpolation=cv.INTER_AREA)
    # Spread displacement across adjacent geometry. A narrow pin on a pole
    # alone can straighten the pole but kink the facade behind it.
    spread = np.zeros_like(pins)
    for level in np.linspace(.1, 1, 10, dtype='f'):
        d = cv.distanceTransform((pins < level-.04).astype('uint8'), cv.DIST_L2, 5)
        spread = np.maximum(spread, level*(1-smooth(d*STEP/112)))
    guide = cv.GaussianBlur(np.maximum(goal, spread), (0, 0), 2.5)
    lock = smooth((goal-.88)/.12)
    line = smooth((pins-.6)/.4)
    strength = 1 + 60*lock + 20*line
    rhs = guide + 60*lock*goal + 20*line*np.maximum(guide, pins)
    if history is not None:
        previous, confidence = history
        coeff = 4*confidence*(1-lock)
        strength += coeff
        rhs += coeff*previous
    # Relax a four-neighbour mesh, keeping the high confidence pins in place.
    field = np.maximum(guide, pins)
    kernel = np.float32([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    for _ in range(32):
        field = (rhs + 13*cv.filter2D(field, -1, kernel))/(strength+52)
    field = cv.GaussianBlur(field, (0, 0), 1.6)
    full = cv.resize(field, target.shape[::-1], interpolation=cv.INTER_CUBIC)
    full = np.maximum(np.clip(full, 0, 1), target)
    return full, field


def advect(previous, gray):
    """Transport the last frame's weights, rejecting inconsistent optical flow."""
    small = cv.resize(gray, (gray.shape[1]//STEP, gray.shape[0]//STEP), interpolation=cv.INTER_AREA)
    if previous is None:
        return small, None
    old, field = previous
    def flow(a, b):
        return cv.calcOpticalFlowFarneback(a, b, None, .5, 3, 11, 3, 5, 1.2, 0)
    backward = flow(small, old)
    uv = GRID[:small.shape[0], :small.shape[1]] + backward
    cycle = backward + sample(flow(old, small), uv)
    err = cv.absdiff(small, sample(old, uv))
    confidence = np.exp(-np.sum(cycle**2, axis=2)/1.5 - (err.astype('f')/20)**2)
    return small, (sample(field, uv), confidence)


def warp(image, src, bmap, fmap, weights, x0):
    # Evaluate the scalar mesh in source coordinates. Iterating the inverse
    # map keeps the entire silhouette (and protected lines) on one transform.
    delta = fmap-bmap
    origin = np.float32([x0, 0])
    coords = fmap
    for _ in range(4):
        strength = sample(weights, coords-origin)
        coords = bmap+delta*strength[..., None]
    valid = inside(coords)
    out = sample(src, coords)
    out[~valid] = image[~valid]
    return out


def fallback_offsets(n, missing, masks, ks, relative, torso):
    """Only reframe for rejected donors. Smooth a speed-limited envelope."""
    need = np.zeros(n)
    for i in missing:
        x = np.nonzero(masks[i][-3:])[1]
        p = np.float32([[[x.min(), H-2], [x.max(), H-2]]])
        plane = relative[i, :3, :3].copy()
        plane[:, 2] += relative[i, :3, 3]/torso[i]
        h = ks[i] @ plane @ np.linalg.inv(ks[i])
        need[i] = max(0, H+2-cv.perspectiveTransform(p, h)[0, :, 1].min())
    if not need.any():
        return need
    # A Gaussian with sigma=6 smooths velocity changes. A 6px margin
    # covers the reduction at a peak of the 1px/frame envelope.
    envelope = np.zeros(n)
    for i in np.flatnonzero(need):
        envelope = np.maximum(envelope, need[i]+6-np.abs(np.arange(n)-i))
    return gaussian_filter1d(envelope, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frames', type=int, nargs='+', help='sorted zero-based diagnostic frames')
    args = parser.parse_args()
    cv.setNumThreads(2)
    meta = json.loads((args.baseline/'fg_decouple_stats.json').read_text())
    directory = Path(meta['fg_instance_dir'])
    bundle = torch.load(directory.parent/'trajectorycrafter_poses.pt', map_location='cpu',
                        weights_only=False)
    n = len(bundle['pose_s'])
    frames = list(range(n)) if args.frames is None else args.frames
    if frames != sorted(set(frames)) or frames[0] < 0 or frames[-1] >= n:
        parser.error('Frame indices must be increasing, unique and within the input')
    sx, sy = W/bundle['width'], H/bundle['height']
    ks = np.diag([sx, sy, 1]) @ bundle['K_orig'].double().numpy()
    relative = (bundle['pose_t'].double() @ torch.linalg.inv(bundle['pose_s'].double())).numpy()
    ground = ground_maps(bundle, W, H)
    masks, boxes, feet, touches = prepare_actors(bundle, directory)
    torso, _ = actor_depths(ground, relative, ks, feet)
    patches, refs = find_repairs(args.baseline/'input.mp4', masks, touches)
    missing = set(np.flatnonzero(touches))-patches.keys()
    dy = fallback_offsets(n, missing, masks, ks, relative, torso)
    print('Shoe donors', {i: p.donor for i, p in patches.items()}, 'fallback', sorted(missing))
    # Fixed, padded source window so the temporal grid has a stable origin.
    x0 = max(0, (int(boxes[:, 0].min())-256)//STEP*STEP)
    x1 = min(W, (int(boxes[:, 0].max())+256+STEP-1)//STEP*STEP)
    roi = np.s_[:, x0:x1]
    edge = np.minimum(np.arange(x1-x0), np.arange(x1-x0)[::-1])
    fade = smooth((edge.astype('f')-48)/62)[None, :]
    detector = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
    folders = [args.output/f'walk_v6.{j}'/'video_6dof' for j in range(1, 5)]
    gap = np.zeros((H, 24, 3), np.uint8)
    previous = None
    last = -1
    rows = []
    with ExitStack() as stack:
        captures = [cv.VideoCapture(str(args.baseline/(f+'.mp4'))) for f in ('input', 'bg_clean')]
        for cap in captures:
            stack.callback(cap.release)
            if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-30) > .05:
                raise ValueError('Expected the 30 fps walk input and V4 background')
        writers = []
        for folder in folders:
            folder.mkdir(parents=True)
            writers.append([stack.enter_context(encoder(folder/(name+'.mp4'), width, H, 30))
                            for name, width in [('gen_blended', W), ('viz_blended', W*2+24)]])
        for count, i in enumerate(frames):
            if i != last+1:
                previous = None
                for cap in captures:
                    cap.set(cv.CAP_PROP_POS_FRAMES, i)
            last = i
            src, bg = [cap.read()[1] for cap in captures]
            if any(f is None or f.shape != (H, W, 3) for f in (src, bg)):
                raise ValueError(f'Missing or invalid source or background at {i}')
            invz = inverse_depth(bundle['sparse_obs'][i], relative[i], ks[i], ground[i], sx, sy)
            bmap, fmap = camera_maps(relative[i, :3, :3], relative[i, :3, 3],
                                     ks[i], torso[i], invz, roi)
            image = sample(src, bmap)
            invalid = ~inside(bmap)
            image[invalid] = bg[invalid]
            mask = masks[i][roi]
            gray = cv.cvtColor(src[roi], cv.COLOR_BGR2GRAY)
            distance = cv.distanceTransform(1-mask, cv.DIST_L2, 5)
            basic = 1-smooth((distance-4)/36)
            context = protect_context(mask, distance, boxes[i], feet[i], x0)
            pins, segments = line_constraints(gray, distance, detector)
            small, history = advect(previous, gray)
            structure, _ = solve_mesh(basic, pins)
            temporal, field = solve_mesh(context, pins, history)
            previous = small, field
            rows.append((i, segments, int(invalid.sum()), int(touches[i]), dy[i]))
            crops = [warp(image[roi], src, bmap[roi], fmap, w*fade, x0)
                     for w in (structure, context, temporal)]
            repaired = crops[-1].copy()
            if i in patches:
                patch = patches[i]
                patch.composite(repaired, fmap, refs[patch.donor], masks[patch.donor])
            crops.append(repaired)
            for j, (crop, (output, comparison)) in enumerate(zip(crops, writers)):
                image[roi] = crop
                frame = image
                if j == 3 and dy[i] > .01:
                    frame = cv.warpAffine(image, np.float32([[1, 0, 0], [0, 1, dy[i]]]),
                                          (W, H), borderMode=cv.BORDER_REPLICATE)
                output.write(frame.tobytes())
                comparison.write(np.hstack((src, gap, frame)).tobytes())
            if count % 25 == 0:
                print('Rendered', count+1, '/', len(frames), flush=True)
    for folder, mode in zip(folders, MODES):
        (folder/'info.json').write_text(json.dumps(dict(mode=mode, frames=len(frames), fps=30,
            width=W, height=H, base=str(args.baseline)), indent=2))
    np.savetxt(args.output/'geometry.csv', rows, delimiter=',', fmt=['%d']*4+['%.4f'],
               header='frame,line_segments,border_pixels,shoe_at_edge,v6.4_vertical_offset')
    (args.output/'repairs.json').write_text(json.dumps({i: asdict(p) for i, p in patches.items()
                                                       if i in frames}, indent=2))
    print('Done', len(frames), flush=True)


if __name__ == '__main__':
    main()
