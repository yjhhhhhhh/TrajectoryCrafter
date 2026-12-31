"""Geometry for fixed-background, parallax and locally rigid walk experiments."""
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from run_walk_v5 import GRID, H, W, sample, smooth


def camera_plane(r, t, k, depth):
    p = r.copy()
    p[:, 2] += t/depth
    return k @ p @ np.linalg.inv(k)


def contour_offsets(masks, feet, planes, bg_nodes):
    """Fit a bounded rigid translation per actor, with stance and temporal penalties.

    At a projected contour position p, p + (source - bmap(p)) is the
    first-order estimate of that pixel's position under the background warp.
    """
    n = len(masks)
    eye = np.eye(2)
    lhs, rhs = [], []
    for mask, foot, plane, nodes in zip(masks, feet, planes, bg_nodes):
        outline = max(cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0],
                      key=cv.contourArea)[:, 0].astype('f')
        tangent = np.roll(outline, -6, axis=0)-np.roll(outline, 6, axis=0)
        normal = tangent[:, ::-1]*[1, -1]
        normal /= np.maximum(1, np.linalg.norm(normal, axis=1, keepdims=True))
        pts = np.vstack((outline, foot)).astype('f')[:, None, :]
        xy = cv.perspectiveTransform(pts, plane)
        # Background nodes at centers of 8x8 pixel blocks.
        delta = (pts-sample(nodes, (xy-3.5)/8))[:, 0]
        a = normal.T @ normal / len(normal)
        b = normal.T @ np.sum(normal*delta[:-2], axis=1)/len(normal)
        # Give greater influence to the lower (more likely planted) shoe.
        probs = np.exp((foot[:, 1]-foot[:, 1].max())/10)
        contact = np.average(delta[-2:], axis=0, weights=probs)
        weight = np.diag([.23, .52])
        lhs.append(a + weight + .12*eye)
        rhs.append(b + weight @ contact)
    accel = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    system = sparse.block_diag(lhs) + 12*sparse.kron(accel.T @ accel, eye)
    offset = sparse.linalg.spsolve(system.tocsc(), np.ravel(rhs)).reshape(n, 2)
    return offset/np.maximum(1, np.linalg.norm(offset, axis=1, keepdims=True)/5.)


def global_map(bmap):
    # Fit on the same fixed support as the single-homography benchmark.
    p = GRID[18::28, 18::28].reshape(-1, 2)
    p = p[(np.abs(p[:, 0]-630) > 122) | (p[:, 1] < 140)]
    x, y = p.astype(int).T
    matrix = cv.findHomography(p, bmap[y, x], 0)[0]
    return cv.perspectiveTransform(GRID, matrix)


def scene_residual(global_uv, bg_uv, invz, support):
    """Low-frequency 3D correction. There are no silhouette-dependent weights."""
    def blur(data, sigma):
        return cv.GaussianBlur(data, (0, 0), sigma)
    z = blur(invz, 2.0)
    variation = np.sqrt(np.maximum(0., blur(invz*invz, 2.)-z*z))
    reliable = 1/(1+(variation/(.03+.30*z))**2)
    # Local support comes from the calibrated sparse background, with the
    # fitted sidewalk supplying additional evidence in the lower center.
    near = smooth((z-.075)/.27)
    coverage = np.maximum(support, near*smooth((np.arange(z.shape[0])[:, None]-43)/12))
    alpha = blur((.10+.65*coverage)*reliable, 3.0).astype('f')
    residual = cv.resize(bg_uv-global_uv, invz.shape[::-1], interpolation=cv.INTER_AREA)
    field = blur(alpha[..., None]*residual, 3.4)
    return global_uv + cv.resize(field, (W, H), interpolation=cv.INTER_LINEAR)


class RigidGrid:
    """Local/global ARAP with a projective rest shape and a temporal displacement prior."""
    def __init__(self, step=16):
        self.size = (W//step, H//step)
        ny, nx = self.size[::-1]
        ids = np.arange(ny*nx).reshape(ny, nx)
        self.a = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
        self.b = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
        count = len(self.a)
        edges = sparse.coo_matrix((np.tile([-1., 1.], count),
                                   (np.repeat(np.arange(count), 2),
                                    np.column_stack([self.a, self.b]).ravel())),
                                  shape=(count, ny*nx)).tocsr()
        self.edges = edges
        self.incidence = abs(edges.T).tocsr()
        self.lap = (edges.T @ edges).tocsc()
        self.bending = self.lap.T @ self.lap
        self.last = None

    def nodes(self, image):
        return cv.resize(image, self.size, interpolation=cv.INTER_AREA).reshape(-1, 2).astype('d')

    def warp(self, global_uv, bg_uv, fg_uv, mask, gray):
        rest = self.nodes(global_uv)
        fg = self.nodes(fg_uv)
        bg = self.nodes(bg_uv)
        depth_edge = cv.distanceTransform(1-mask, cv.DIST_L2, 5)
        near = 1-smooth((sample(depth_edge, fg_uv)-3)/21)
        lock = cv.resize(near, self.size, interpolation=cv.INTER_AREA).ravel()
        target = bg-rest + lock[:, None]*(fg-bg)
        # Downweight absolute background anchors on high-gradient nodes.
        # Their relative motion is constrained instead by rigid edges.
        edge = cv.Canny(gray, 50, 105)
        structure = cv.resize(sample(edge, global_uv), self.size, interpolation=cv.INTER_AREA)
        data = .68/(1+structure.ravel()/44) + 8*lock**2
        temporal = .55*(1-lock) if self.last is not None else np.zeros_like(data)
        prior = data[:, None]*target
        if self.last is not None:
            prior += temporal[:, None]*self.last
        system = sparse.diags(data+temporal) + 9*self.lap + 2*self.bending
        factor = splu(system.tocsc())
        # Best rotations from the dot and cross products of incident edges.
        p = self.edges @ rest
        offset = target
        for _ in range(5):
            q = self.edges @ (rest+offset)
            c = self.incidence @ (p*q).sum(1)
            s = self.incidence @ (p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0])
            norm = np.maximum(np.hypot(c, s), 1e-9)
            c, s = c/norm, s/norm
            cosine = .5*(c[self.a]+c[self.b])
            sine = .5*(s[self.a]+s[self.b])
            rotated = p*cosine[:, None] + np.column_stack((-p[:, 1], p[:, 0]))*sine[:, None]
            offset = factor.solve(prior + 9*(self.edges.T @ (rotated-p)))
        # Bound the displacement gradient. Bilinear interpolation has its
        # largest directional edge derivatives at mesh cell corners.
        field = offset.reshape(*self.size[::-1], 2)
        max_jump = max(np.linalg.norm(np.diff(field, axis=d), axis=2).max() for d in (0, 1))
        field *= min(1., .28*(W/self.size[0])/max(1.e-8, max_jump))
        self.last = field.reshape(-1, 2)
        return global_uv+cv.resize(field.astype('f'), (W, H), interpolation=cv.INTER_LINEAR)
