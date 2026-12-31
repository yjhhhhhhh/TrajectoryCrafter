"""Recover a shoe cut by the lower input boundary from a nearby complete observation."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from run_walk_v5 import H, W, sample, smooth


@dataclass
class ShoePatch:
    donor: int
    center: int
    dx: float
    dy: float
    extension: float
    overlap: float
    error: float
    tracks: int

    def composite(self, image, uv, rgb, mask):
        # Keep all visible source detail above a narrow seam. Include the real
        # contact area immediately below the donor, then taper into V4 outpaint.
        band = (np.abs(uv[..., 0]-self.center) < 52) & (uv[..., 1] >= H-4)
        y, x = np.nonzero(band)
        if not len(x):
            return
        region = np.s_[y.min():y.max()+1, x.min():x.max()+1]
        xy = uv[region]
        mapped = xy + np.float32([self.dx, self.dy])
        shoe = sample(mask, mapped, cv.INTER_NEAREST)
        distance = cv.distanceTransform(1-shoe, cv.DIST_L2, 5)
        a = smooth((xy[..., 1]-H+4)/3) * smooth((8-distance)/6)
        a *= smooth((52-np.abs(xy[..., 0]-self.center))/12)
        a *= smooth((H-1-mapped[..., 1])/3)
        dst = image[region]
        dst[:] = np.rint(dst+(sample(rgb, mapped).astype('f')-dst)*a[..., None]).astype('uint8')


def match_shoe(gray, other, mask, donor, center, bottom, j):
    """Register the visible cuff and toe, including their silhouettes."""
    half, height, search = 34, 38, 14
    cx = int(np.median(np.where(donor[bottom-6:bottom+1])[1]))
    if abs(cx-center) > 64 or min(cx, center, W-cx, W-center) < half+search:
        return None
    # Compare the last 38 visible rows against candidates extending 0..24 px.
    target = np.s_[H-height:H, center-half:center+half]
    region = np.s_[bottom+1-height-24:bottom+1, cx-half-search:cx+half+search]
    def features(g, m, r):
        return np.dstack((g[r], 80*m[r])).astype('f')
    cost = cv.matchTemplate(features(other, donor, region), features(gray, mask, target),
                            cv.TM_SQDIFF)
    _, _, (u, v), _ = cv.minMaxLoc(cost)
    shift = np.float32([cx-center+u-search, bottom+1-H-24+v])
    # Refine subpixel translation using forward/backward consistent local tracks.
    valid = np.zeros_like(mask)
    valid[target] = cv.dilate(mask[target], np.ones((3, 3), np.uint8))
    p = cv.goodFeaturesToTrack(gray, 36, .004, 3, mask=valid, blockSize=3)
    count = 0
    if p is not None:
        opts = dict(winSize=(11, 11), maxLevel=1, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
        q, good, _ = cv.calcOpticalFlowPyrLK(gray, other, p, p+shift, **opts)
        back, ok, _ = cv.calcOpticalFlowPyrLK(other, gray, q, p.copy(), **opts)
        flow = (q-p)[:, 0]
        use = (good[:, 0] & ok[:, 0]).astype(bool)
        use &= np.linalg.norm((back-p)[:, 0], axis=1) < 1.25
        use &= np.linalg.norm(flow-shift, axis=1) < 3
        count = int(use.sum())
        if count >= 3:
            shift += np.clip(np.median(flow[use], axis=0)-shift, -.75, .75)
    xy = np.indices((height, 2*half))[::-1].transpose(1, 2, 0).astype('f')
    xy += np.float32([center-half, H-height])+shift
    a = mask[target] > 0
    b = sample(donor, xy, cv.INTER_NEAREST) > 0
    overlap = np.sum(a & b)/max(1, np.sum(a | b))
    err = np.abs(gray[target].astype('f')-sample(other, xy))
    error = np.mean(np.minimum(err[a | b], 70))
    return ShoePatch(j, center, float(shift[0]), float(shift[1]),
                     float(bottom+1-H-shift[1]), float(overlap), float(error), count)


def find_repairs(path, masks, touches):
    """Read only short windows around each boundary event, never use another clipped donor."""
    affected = np.flatnonzero(touches)
    bottoms = [int(np.nonzero(m.any(1))[0][-1]) for m in masks]
    candidates = {int(i): [j for j in range(max(0, i-6), min(len(masks), i+7))
                           if not touches[j] and bottoms[j] <= H-8] for i in affected}
    wanted = sorted(set(candidates).union(*candidates.values()))
    rgb, gray, patches = {}, {}, {}
    cap = cv.VideoCapture(str(path))
    try:
        for i in wanted:
            if i-1 not in rgb:
                cap.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Cannot read shoe reference frame {i}')
            rgb[i] = frame
            gray[i] = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    finally:
        cap.release()
    for i, refs in candidates.items():
        center = int(np.median(np.where(masks[i][-7:])[1]))
        options = []
        for j in refs:
            patch = match_shoe(gray[i], gray[j], masks[i], masks[j], center, bottoms[j], j)
            if patch is None or patch.overlap < .77 or patch.error > 23:
                continue
            score = patch.error+45*(1-patch.overlap)+.65*abs(i-j)-.15*min(8, patch.tracks)
            options.append((score, patch))
        if options:
            patches[i] = min(options, key=lambda item: item[0])[1]
    return patches, rgb
