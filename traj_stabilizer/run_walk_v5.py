"""Render walk geometry experiments from the original frames and calibrated V4 trajectory."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import lsq_linear

from run_walk_v3 import encoder, ground_maps

W, H = 1280, 720
Y, X = np.mgrid[:H, :W].astype('f')
GRID = np.stack((X, Y), axis=2)
COARSE = GRID[::8, ::8] + 3.5
NAMES = ['rotation', 'half_translation', 'continuous_warp', 'subject_path', 'body_mesh']


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sample(image, coords, interpolation=cv.INTER_LINEAR):
    return cv.remap(image, coords, None, interpolation, borderMode=cv.BORDER_REPLICATE)


def inside(coords):
    u, v = cv.split(coords)
    return (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)


def prepare_actors(bundle, folder):
    masks, boxes, feet, touching = [], [], [], []
    for name in bundle['image_names']:
        ids = np.load(folder / (Path(name).stem + '.npy'))
        mask = cv.resize((ids == 1).astype('uint8'), (W, H), interpolation=cv.INTER_NEAREST)
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        label = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
        mask = (labels == label).astype('uint8')
        x, y, w, h = stats[label, :4]
        mid = int(np.median(np.nonzero(mask[y+h//3:y+h//2])[1]))
        legs = []
        for lo, hi in [(0, mid), (mid, W)]:
            ys, xs = np.nonzero(mask[:, lo:hi])
            if len(ys) and ys.max() > y + .76*h:
                legs.append([lo + np.median(xs[ys > ys.max()-10]), ys.max()])
            else:
                legs.append([mid, y+h-1])
        feet.append(legs)
        boxes.append((mid, y, h))
        touching.append(y+h >= H-2)
        masks.append(mask)
    return masks, np.array(boxes), np.array(feet), np.array(touching)


def actor_depths(ground, relative, ks, feet):
    # A ground-plane contact gives metric depth in the COLMAP coordinate system.
    source_ground = np.linalg.inv(relative)[:, :3, :3] @ np.linalg.inv(ks) @ ground
    # Ground maps use homogeneous plane coordinates [s,t,1]. Undo camera translation.
    source_ground[:, :, 2] += np.linalg.inv(relative)[:, :3, 3]
    inverse_plane = np.linalg.inv(ks @ source_ground)[:, 2]
    z = 1 / np.maximum(np.einsum('nij,nj->ni', np.dstack((feet, np.ones(feet.shape[:2]))), inverse_plane), .1)
    z = np.clip(z, 1.65, 2.85)
    torso = gaussian_filter1d(z.mean(1), 6)
    legs = gaussian_filter1d(z, 2, axis=0)
    return torso, np.clip(legs, torso[:, None]-.23, torso[:, None]+.23)


def subject_path(t, ks, torso, touches, feet, rot):
    # Penalize relative parallax, translation deviation and temporal acceleration.
    n = len(t)
    flow = (ks[:, :2, :2] @ t[:, :2, None])[:, :, 0]
    mismatch = np.linalg.norm(flow, axis=1) * np.abs(1 / torso - 1 / 14.)
    eye = np.eye(n)
    accel = np.diff(eye, 2, axis=0)
    lhs = np.vstack((eye, np.diag(mismatch / 5), 16 * accel))
    beta = lsq_linear(lhs, np.r_[np.ones(n), np.zeros(2*n-2)], bounds=(.12, 1.)).x
    # If a shoe touches the input boundary, keep that boundary outside the output.
    shift = np.zeros(n)
    for i in np.flatnonzero(touches):
        mat = rot[i].copy()
        mat[:, 2] += beta[i]*t[i]/torso[i]
        hom = ks[i] @ mat @ np.linalg.inv(ks[i])
        xy = np.column_stack((feet[i, :, 0], [H-2, H-2], [1, 1])) @ hom.T
        shift[i] = max(0, H+2 - min(xy[:, 1]/xy[:, 2]))
    offset = gaussian_filter1d(maximum_filter1d(shift, 17), 5)
    return beta, np.maximum(offset, shift)


def inverse_depth(obs, relative, k, ground, sx, sy):
    x, y, z = np.asarray(obs).T
    rays = np.stack([sx*x, sy*y, np.ones_like(x)], 1) @ np.linalg.inv(k).T
    p = (rays*z[:, None]) @ relative[:3, :3].T + relative[:3, 3]
    uv = p @ k.T
    col, row = (uv[:, :2]/uv[:, 2:]/8).astype(int).T
    ok = (p[:, 2] > .4) & (col >= 0) & (row >= 0) & (col < W//8) & (row < H//8)
    index = row[ok]*(W//8)+col[ok]
    def spread(values):
        g = np.bincount(index, weights=values, minlength=H*W//64).reshape(H//8, W//8)
        return cv.GaussianBlur(g.astype(np.float64), (0, 0), 3)
    density = spread(None)
    sparse = (spread(1/p[ok, 2])+.0001/14)/(density+.0001)
    plane = np.linalg.inv(ground)[2]
    sidewalk = COARSE @ plane[:2] + plane[2]
    weight = smooth((COARSE[..., 1]-320)/90)*smooth((470-abs(COARSE[..., 0]-640))/180)
    return np.clip(sparse*(1-weight)+sidewalk*weight, .02, 1).astype('f')


def render(src, bg, mask, box, torso, legs, rotation, translation, k, invz, beta, offset):
    center, top, height = box
    invk = np.linalg.inv(k)
    backwards = k @ rotation.T @ invk
    rotated = cv.perspectiveTransform(GRID, backwards)
    # Exact inverse sampling for a source fronto-parallel plane at a given depth.
    def plane(z, factor, dy):
        r = rotation.copy()
        r[:, 2] += factor * translation / z
        h = k @ r @ invk
        h[1] += dy*h[2]
        return cv.perspectiveTransform(GRID, np.linalg.inv(h))

    def background(factor, dy):
        # Evaluate parallax at grid nodes and interpolate residual displacement.
        coords = COARSE.copy()
        coords[..., 1] -= dy
        xyz = coords @ invk[:, :2].T + invk[:, 2]
        q = (xyz - invz[..., None]*factor*translation) @ rotation @ k.T
        uv = q[..., :2] / q[..., 2:]
        residual = uv - cv.perspectiveTransform(COARSE, backwards)
        return rotated + cv.resize(residual.astype('f'), (W,H), interpolation=cv.INTER_LINEAR)

    base = background(1, 0)
    margin = cv.dilate(mask, np.ones((3,3), np.uint8))
    for j, factor in enumerate([0., .5, 1., beta, 1.]):
        dy = offset if j == 3 else 0
        bmap = rotated if j == 0 else base if factor == 1 and not dy else background(factor, dy)
        # Transfer V4's outpaint only into pixels outside the current source view.
        fallback = GRID + bmap - base
        invalid = ~inside(bmap)
        image = sample(src, bmap)
        if invalid.any():
            image[invalid] = sample(bg, fallback)[invalid]
        holes = np.zeros((H,W), bool)
        if j:
            fmap = plane(torso, factor, dy)
            if j == 4:
                # Soft skeletal weights: torso, left/right lower limbs, and feet.
                lower = smooth((fmap[..., 1]-top-.45*height)/(.46*height))
                right = smooth((fmap[..., 0]-center+10)/20)
                trunk = fmap.copy()
                for z, weight in zip(legs, [lower*(1-right), lower*right]):
                    fmap += (plane(z, factor, dy)-trunk)*weight[..., None]
            warped = sample(mask, fmap, cv.INTER_NEAREST)*inside(fmap).astype('uint8')
            distance = cv.distanceTransform(1-warped, cv.DIST_L2, 5)
            if j == 2:
                # Interpolate sampling coordinates before the single RGB resample.
                radius = np.maximum(40, 3*np.linalg.norm(fmap-bmap, axis=2)+8)
                blend = smooth((distance-4)/(radius-4))
                uv = fmap + (bmap-fmap)*blend[..., None]
                use = (blend < 1) & inside(uv)
                image[use] = sample(src, uv)[use]
            else:
                holes = (sample(margin, bmap, cv.INTER_NEAREST)>0) & (warped==0) & ~invalid
                if holes.any():
                    image[holes] = sample(bg, fallback)[holes]
                alpha = cv.GaussianBlur(warped.astype('f'), (5,5), .75)
                active = alpha > 0
                a = alpha[active,None]
                image[active] = np.rint(image[active]*(1-a)+sample(src,fmap)[active]*a).astype('uint8')
        yield image, (float(factor), float(dy), int(invalid.sum()), int(holes.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    meta = json.loads((args.baseline/'fg_decouple_stats.json').read_text())
    directory = Path(meta['fg_instance_dir'])
    bundle = torch.load(directory.parent/'trajectorycrafter_poses.pt', map_location='cpu', weights_only=False)
    n = len(bundle['pose_s'])
    sx, sy = W/bundle['width'], H/bundle['height']
    ks = np.diag([sx,sy,1]) @ bundle['K_orig'].double().numpy()
    relative = (bundle['pose_t'].double() @ torch.linalg.inv(bundle['pose_s'].double())).numpy()
    rot, t = relative[:, :3, :3], relative[:, :3, 3]
    ground = ground_maps(bundle,W,H)
    masks, boxes, feet, touches = prepare_actors(bundle, directory)
    torso, legs = actor_depths(ground, relative, ks, feet)
    beta, offsets = subject_path(t,ks,torso,touches,feet,rot)
    print('Depth, beta, offset ranges', [(v.min(),v.max()) for v in (torso,beta,offsets)], flush=True)
    captures = [cv.VideoCapture(str(args.baseline/(f+'.mp4'))) for f in ('input','bg_clean')]
    folders = [args.output/f'walk_v5.{j}'/'video_6dof' for j in range(1,6)]
    gap = np.zeros((H,24,3),np.uint8)
    records = [[] for _ in folders]
    with ExitStack() as stack:
        writers = []
        for folder in folders:
            folder.mkdir(parents=True)
            writers.append([stack.enter_context(encoder(folder/(name+'.mp4'),width,H,30))
                            for name,width in [('gen_blended',W),('viz_blended',W*2+24)]])
        for i in range(n):
            src, bg = [cap.read()[1] for cap in captures]
            if src is None or bg is None:
                raise RuntimeError(f'Missing frame {i}')
            invz = inverse_depth(bundle['sparse_obs'][i], relative[i], ks[i], ground[i], sx, sy)
            frames = render(src,bg,masks[i],boxes[i],torso[i],legs[i],rot[i],t[i],ks[i],invz,beta[i],offsets[i])
            for j,(frame,stats) in enumerate(frames):
                output, comparison = writers[j]
                output.write(frame.tobytes())
                comparison.write(np.hstack((src,gap,frame)).tobytes())
                records[j].append(stats)
            if i%25==0:
                print(i,flush=True)
    for folder, name, rows in zip(folders,NAMES,records):
        np.savetxt(folder/'geometry.csv',rows,delimiter=',',header='beta,dy,border_pixels,hole_pixels')
        (folder/'info.json').write_text(json.dumps(dict(mode=name,frames=n,base=str(args.baseline),
            means=np.mean(rows,axis=0).tolist()),indent=2))
    print('Done',n,flush=True)


if __name__ == '__main__':
    main()
