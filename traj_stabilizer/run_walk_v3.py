"""Cumulative walk V3 ablation using cached V2.1 layers and calibrated poses."""
import argparse
import json
import subprocess
from pathlib import Path
from contextlib import ExitStack, contextmanager

import cv2 as cv
import numpy as np
import torch

cv.setNumThreads(2)


def blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


def mix(a, b, weight):
    return a + (b - a) * weight[..., None]


def gray(a):
    return cv.cvtColor(a, cv.COLOR_BGR2GRAY)


def u8(a):
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


def ground_maps(bundle, w, h):
    # Backproject sparse observations from the lower sidewalk into world space.
    ks = bundle["K_orig"].double().numpy()
    source = bundle["pose_s"].double().numpy()
    points = []
    for obs, k, pose in zip(bundle["sparse_obs"], ks, source):
        if obs is None or not len(obs):
            continue
        x, y, z = np.asarray(obs).T
        keep = (y > bundle["height"] * .52) & (abs(x / bundle["width"] - .5) < .32) & (z > 0)
        rays = np.column_stack((x[keep], y[keep], np.ones(keep.sum())))
        camera = (rays @ np.linalg.inv(k).T) * z[keep, None]
        points.append((camera - pose[:3, 3]) @ pose[:3, :3])
    pts = np.concatenate(points)
    rng = np.random.default_rng(42)
    sample = pts[rng.choice(len(pts), min(8000, len(pts)), replace=False)]
    best = 0
    for _ in range(250):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-7:
            continue
        normal /= np.linalg.norm(normal)
        inside = np.abs((sample - a) @ normal) < .025
        if inside.sum() > best:
            best = inside.sum()
            plane = sample[inside]
    if best < 50:
        raise ValueError("Insufficient ground observations")
    origin = plane.mean(0)
    _, _, axes = np.linalg.svd(plane - origin, full_matrices=False)
    basis = np.column_stack((axes[:2].T, origin))
    target = bundle["pose_t"].double().numpy()
    proj = target[:, :3, :3] @ basis
    proj[:, :, 2] += target[:, :3, 3]
    scale = np.diag([w / bundle["width"], h / bundle["height"], 1])
    print("Ground plane inliers", best, "/", len(sample), flush=True)
    return scale @ ks @ proj


def recover(i, region, rendered, valid, maps, reference):
    # Reproject only visible holes. Reject foreground, off-screen and inconsistent samples.
    y, x = np.where(region)
    if not len(x):
        return reference, 0
    rays = np.linalg.inv(maps[i]) @ np.stack((x, y, np.ones_like(x)))
    colors = []
    for offset in (-12, 12, -32, 32, -64, 64, -110, 110, -170, 170):
        j = i + offset
        if not 0 <= j < len(maps):
            continue
        p = maps[j] @ rays
        uv = (p[:2] / np.maximum(p[2], 1e-6)).T.astype('f').reshape(-1, 1, 2)
        ok = cv.remap(valid[j], uv, None, cv.INTER_NEAREST).ravel() > 0
        ok &= (p[2] > 0) & (uv[:, 0, 1] > .43 * region.shape[0])
        rgb = cv.remap(rendered[j], uv, None, cv.INTER_LINEAR)[:, 0].astype('f')
        ok &= np.max(abs(rgb - reference[y, x]), axis=1) < 52
        rgb[~ok] = np.nan
        colors.append(rgb)
    samples = np.stack(colors)
    count = np.isfinite(samples[:, :, 0]).sum(0)
    out = reference.copy()
    good = count >= 2
    if good.any():
        subset = samples[:, good]
        center = np.nanmedian(subset, axis=0)
        close = np.max(abs(subset - center), axis=2) < 15
        support = close.sum(0)
        chosen = np.argmax(close, axis=0)
        value = subset[chosen, np.arange(len(chosen))]
        accepted = support >= 2
        out[y[good][accepted], x[good][accepted]] = value[accepted]
        return out, int(accepted.sum())
    return out, 0


def stages(i, rendered, valid, holes, maps, bg, fg, comp):
    # C = premultiplied foreground + visibility * background.
    visibility = np.clip(np.sum((comp - fg) * bg, 2) / np.maximum(np.sum(bg * bg, 2), 1), 0, 1)
    visibility[visibility > .96] = 1
    visibility[visibility < .04] = 0
    # The walk baseline keeps one actor. Dark background pixels make the
    # alpha equation ill-conditioned, so require foreground support as well.
    candidate = ((visibility < .5) & (gray(fg) > 4)).astype('uint8')
    _, labels, sizes, _ = cv.connectedComponentsWithStats(candidate)
    if len(sizes) < 2:
        raise ValueError(f"No actor in frame {i}")
    person = (labels == 1 + np.argmax(sizes[1:, cv.CC_STAT_AREA])).astype('uint8')
    person = cv.morphologyEx(person, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    x, y, w, h = cv.boundingRect(person)
    if h < 50:
        raise ValueError(f"Missing foreground in frame {i}")
    distance = cv.distanceTransform(1 - person, cv.DIST_L2, 5)
    visibility[distance > 6] = 1
    visible = holes & (distance < 45) & (visibility > 0)
    # V3.1: extend reliable nearby colors across the exposed rim, retain diffusion deeper inside.
    real = valid[i].astype('f')
    norm = blur(real, 4)
    local = blur(rendered[i].astype('f') * real[..., None], 4) / np.maximum(norm[..., None], .001)
    match = np.clip(1 - np.max(abs(local - bg), 2) / 55, 0, 1)
    rim = visible * np.clip(norm * 4, 0, 1) * match
    first = mix(bg, local, rim)
    yy, xx = np.ogrid[:bg.shape[0], :bg.shape[1]]
    ground = yy > max(.47 * bg.shape[0], y + .24 * h)
    # V3.2: calibrated multi-frame ground recovery.
    donor, recovered = recover(i, visible & ground, rendered, valid, maps, first)
    second = mix(first, donor, .85 * np.clip((45 - distance) / 10, 0, 1))
    # V3.3: match low frequencies and transfer actual local high frequencies.
    norm = blur(real, 8)
    mean = blur(rendered[i].astype('f') * real[..., None], 8) / np.maximum(norm[..., None], .001)
    band = visible * ground * np.clip((22 - distance) / 6, 0, 1) * np.clip(norm * 6, 0, 1)
    delta = np.clip(mean - blur(second, 4), -10, 10)
    detail = np.clip(donor - blur(donor, 1.3), -6, 6)
    third = second + band[..., None] * (.65 * delta + .45 * detail)
    # V3.4: clear dark residuals on the pavement and shade the lowest shoe contacts.
    foot = y + h - 1
    fourth = third.copy()
    if foot < bg.shape[0] - 4:
        zone = (abs(xx - x - w / 2) < .55 * w) & (abs(yy - foot) < .16 * h) & (distance < 38)
        lum = gray(third)
        floor = cv.morphologyEx(lum, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (37, 29)))
        lift = np.clip(floor - lum - 16, 0, 95) * zone * (visibility > 0)
        fourth += (.85 * blur(lift, 1.2))[..., None]
        contact = np.zeros_like(lum)
        for col in range(x, x + w):
            rows = np.flatnonzero(person[:, col])
            if len(rows) and rows[-1] >= foot - 16:
                contact[rows[-1]:rows[-1]+7, col] = np.exp((rows[-1] - foot) / 8)
        shade = cv.GaussianBlur(contact, (0, 0), 5, sigmaY=3)
        fourth *= 1 - .42 * shade[..., None]
    return (first, second, third, fourth), visibility, [int(visible.sum()), recovered]


@contextmanager
def encoder(path, width, height, fps):
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-threads", "2", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        yield proc.stdin
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Encoding failed: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.baseline
    meta = json.loads((base / "fg_decouple_stats.json").read_text())
    path = Path(meta["fg_mask_dir"]).parent / "trajectorycrafter_poses.pt"
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    n = len(bundle["pose_t"])
    def read(name):
        cap = cv.VideoCapture(str(base / (name + ".mp4")))
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{name} frame {i} missing")
            yield frame
        cap.release()
    rendered = list(read("render"))
    height, width = rendered[0].shape[:2]
    maps = ground_maps(bundle, width, height)
    holes = [gray(f) < 128 for f in read("mask")]
    kernel = np.ones((7, 7), np.uint8)
    valid = [cv.erode((~m).astype('uint8'), kernel) for m in holes]
    dirs = [args.output / f"walk_v3.{j}" / "video_6dof" for j in range(1, 5)]
    stats = []
    # Limit donor and target processing to the walk corridor.
    left, right = width // 4, 3 * width // 4
    roi = np.s_[:, left:right]
    maps[:, 0] -= left * maps[:, 2]
    rendered = [frame[roi] for frame in rendered]
    valid = [frame[roi] for frame in valid]
    with ExitStack() as stack:
        writers = []
        for folder in dirs:
            folder.mkdir(parents=True)
            writers.append([stack.enter_context(encoder(folder / (name + ".mp4"), w, height, 30))
                            for name, w in [("bg_clean", width), ("gen_blended", width), ("viz_blended", 2*width+24)]])
        gap = np.zeros((height, 24, 3), np.uint8)
        frames = zip(read("input"), read("bg_clean"), read("fg_only"), read("gen_blended"))
        for i, (src, bg, fg, comp) in enumerate(frames):
            back, front, original = (v[roi].astype('f') for v in (bg, fg, comp))
            layers, visibility, counts = stages(i, rendered, valid, holes[i][roi], maps, back, front, original)
            stats.append(counts)
            for layer, (clean, output, viz) in zip(layers, writers):
                comp[roi] = u8(original + visibility[..., None] * (layer - back))
                bg[roi] = u8(layer)
                clean.write(bg.tobytes())
                output.write(comp.tobytes())
                viz.write(np.hstack((src, gap, comp)).tobytes())
            if i % 25 == 0:
                print(i, counts, flush=True)
    for j, folder in enumerate(dirs, 1):
        info = dict(baseline=str(base), stage=j, frames=len(stats), visible_pixels=sum(s[0] for s in stats),
                    recovered_pixels=sum(s[1] for s in stats) if j >= 2 else 0)
        (folder / "v3.json").write_text(json.dumps(info, indent=2))
    print("Done", len(stats), flush=True)


if __name__ == "__main__":
    main()
