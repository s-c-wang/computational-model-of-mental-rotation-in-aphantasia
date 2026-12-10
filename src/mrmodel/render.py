"""
render.py -- the renderer behind the visual route: a posed cube figure drawn as a gray image.

One directional light fixed in the world and a uniform ambient fill, an exact cast shadow (each shadow ray tested
against every cube, slab method), the cubes' outlines, and 2x supersampling. Each figure is framed by its own
bounding sphere, so every figure fills the frame alike. The camera and light come from the presets the figure
library names (stimuli.VIEWS, stimuli.LIGHTS).

The images feed f_visual (readouts.py). Rendering takes many floating-point steps whose last bits can differ across
platforms and library versions, so the release ships the readout banks built from these images (banks.py); every
result downstream of the banks is exact.
"""
import numpy as np

_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])   # the six face normals


def _unit_faces():
    """Each face direction -> the face's four corners around the cube's center."""
    out = {}
    for d in _DIRS:
        ax = int(np.argmax(np.abs(d))); o = [i for i in range(3) if i != ax]
        corners = []
        for s0, s1 in [(-0.5, -0.5), (-0.5, 0.5), (0.5, 0.5), (0.5, -0.5)]:
            c = np.zeros(3); c[ax] = 0.5 * d[ax]; c[o[0]] = s0; c[o[1]] = s1
            corners.append(c)
        out[tuple(d)] = np.array(corners)
    return out


_FACE_OFF = _unit_faces()


def faces_from_centers(centers):
    """Cube centers (N, 3) -> the figure's outer faces: (corners (F, 4, 3), normals (F, 3), each face's cube center
    (F, 3)), in the figure's own frame. Faces shared by two cubes are left out."""
    centers = np.asarray(centers, float)
    occ = set(map(tuple, np.rint(centers).astype(int)))
    V, N, C = [], [], []
    for c in centers:
        ci = np.rint(c).astype(int)
        for d in _DIRS:
            if tuple(ci + d) not in occ:
                V.append(c + _FACE_OFF[tuple(d)]); N.append(d.astype(float)); C.append(c)
    return np.array(V), np.array(N), np.array(C)


def _view_basis(elev, azim, roll=0):
    """The camera's right, up and backward unit vectors for an elevation and azimuth in degrees."""
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    w = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(abs(elev) - 90) < 1e-6:
        world_up = np.array([0.0, 1.0, 0.0])
    u = np.cross(world_up, w); u /= np.linalg.norm(u) + 1e-12
    v = np.cross(w, u)
    if roll:
        t = np.deg2rad(roll); c, s = np.cos(t), np.sin(t)
        u, v = c * u + s * v, -s * u + c * v
    return u, v, w


def _project(V, eye, u, v, w, focal):
    """Perspective projection of points V (n, 3): image-plane coordinates and depth."""
    rel = V - eye
    depth = np.maximum(-(rel @ w), 1e-6)
    xy = focal * np.stack([rel @ u, -(rel @ v)], -1) / depth[:, None]
    return xy, depth


def _in_shadow(P, D, centers, origins, eps=1e-3):
    """For surface points P (M, 3) and the direction D toward the light (figure frame): does the ray hit another cube
    before the light? Cubes are unit cubes at `centers`; each point's own cube (`origins`) is excluded."""
    P = np.asarray(P, float); centers = np.asarray(centers, float)
    D = np.asarray(D, float).copy(); D[np.abs(D) < 1e-9] = 1e-9
    invD = 1.0 / D
    M, K = len(P), len(centers)
    tenter = np.full((M, K), -np.inf); texit = np.full((M, K), np.inf)
    for a in range(3):
        lo = (centers[:, a][None, :] - 0.5 - P[:, a][:, None]) * invD[a]
        hi = (centers[:, a][None, :] + 0.5 - P[:, a][:, None]) * invD[a]
        t1 = np.minimum(lo, hi); t2 = np.maximum(lo, hi)
        tenter = np.maximum(tenter, t1); texit = np.minimum(texit, t2)
    hit = (tenter <= texit) & (texit > eps)
    own = np.all(np.abs(centers[None, :, :] - origins[:, None, :]) < 1e-6, axis=2)
    hit &= ~own
    return hit.any(axis=1)


def _bary(img, zb, p, d):
    """Rasterise triangle p (3 x (column, row)) with vertex depths d: barycentric weights, depth, and which pixels pass
    the depth test, with views into the image and depth buffer -- or None if the triangle is off the image."""
    minx = max(int(np.floor(p[:, 0].min())), 0); maxx = min(int(np.ceil(p[:, 0].max())), img.shape[1] - 1)
    miny = max(int(np.floor(p[:, 1].min())), 0); maxy = min(int(np.ceil(p[:, 1].max())), img.shape[0] - 1)
    if maxx < minx or maxy < miny:
        return None
    gx, gy = np.meshgrid(np.arange(minx, maxx + 1), np.arange(miny, maxy + 1))
    a, b, c = p[0], p[1], p[2]
    v0 = b - a; v1 = c - a; qx = gx - a[0]; qy = gy - a[1]
    d00 = v0 @ v0; d01 = v0 @ v1; d11 = v1 @ v1
    d20 = qx * v0[0] + qy * v0[1]; d21 = qx * v1[0] + qy * v1[1]
    den = d00 * d11 - d01 * d01 + 1e-12
    vv = (d11 * d20 - d01 * d21) / den; ww = (d00 * d21 - d01 * d20) / den; uu = 1 - vv - ww
    inside = (uu >= -1e-6) & (vv >= -1e-6) & (ww >= -1e-6)
    depth = uu * d[0] + vv * d[1] + ww * d[2]
    reg_z = zb[miny:maxy + 1, minx:maxx + 1]; reg_i = img[miny:maxy + 1, minx:maxx + 1]
    upd = inside & (depth < reg_z)
    return uu, vv, ww, depth, upd, reg_z, reg_i


def _fill_flat(img, zb, p, d, val):
    """Fill a triangle with one gray value."""
    r = _bary(img, zb, p, d)
    if r is None:
        return
    _, _, _, depth, upd, reg_z, reg_i = r
    if upd.any():
        reg_z[upd] = depth[upd]; reg_i[upd] = val


def _fill_shadow(img, zb, p, d, Pb, nb, nL, amb, dif, centers, origin, Lb, strength):
    """Fill a triangle with its face's Lambert shade, darkened per pixel where the cast shadow falls."""
    r = _bary(img, zb, p, d)
    if r is None:
        return
    uu, vv, ww, depth, upd, reg_z, reg_i = r
    if not upd.any():
        return
    Pp = (uu[upd][:, None] * Pb[0] + vv[upd][:, None] * Pb[1] + ww[upd][:, None] * Pb[2]) + 0.02 * nb
    sh = _in_shadow(Pp, Lb, centers, np.broadcast_to(origin, (len(Pp), 3)))
    vis = np.where(sh, 1.0 - strength, 1.0)
    reg_z[upd] = depth[upd]; reg_i[upd] = np.clip(amb + dif * nL * vis, 0, 1)


def _draw_line(img, zb, p0, p1, d0, d1, val):
    """Draw a depth-tested line (a cube edge), slightly in front of the faces it borders."""
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))) + 1
    t = np.linspace(0, 1, n)
    xs = np.rint(p0[0] + (p1[0] - p0[0]) * t).astype(int)
    ys = np.rint(p0[1] + (p1[1] - p0[1]) * t).astype(int)
    ds = (d0 + (d1 - d0) * t) * 0.997
    ok = (xs >= 0) & (xs < img.shape[1]) & (ys >= 0) & (ys < img.shape[0])
    for X, Y, D in zip(xs[ok], ys[ok], ds[ok]):
        if D < zb[Y, X]:
            zb[Y, X] = D; img[Y, X] = val


def _draw_line_aa(img, zb, p0, p1, d0, d1, val, hw):
    """A depth-tested anti-aliased line of half-width hw (supersampled pixels): each pixel blended toward `val` by its
    coverage, clip(hw + 0.5 - distance to the segment, 0, 1). For display images only (example_image)."""
    x0, y0 = float(p0[0]), float(p0[1]); x1, y1 = float(p1[0]), float(p1[1])
    pad = hw + 1.0
    minx = max(int(np.floor(min(x0, x1) - pad)), 0); maxx = min(int(np.ceil(max(x0, x1) + pad)), img.shape[1] - 1)
    miny = max(int(np.floor(min(y0, y1) - pad)), 0); maxy = min(int(np.ceil(max(y0, y1) + pad)), img.shape[0] - 1)
    if maxx < minx or maxy < miny:
        return
    ys, xs = np.mgrid[miny:maxy + 1, minx:maxx + 1]
    xs = xs.astype(float); ys = ys.astype(float)
    vx, vy = x1 - x0, y1 - y0; L2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((xs - x0) * vx + (ys - y0) * vy) / L2, 0.0, 1.0)
    dxp = xs - (x0 + t * vx); dyp = ys - (y0 + t * vy)
    dist = np.sqrt(dxp * dxp + dyp * dyp)
    cov = np.clip(hw + 0.5 - dist, 0.0, 1.0)
    depth = (d0 + t * (d1 - d0)) * 0.997
    zbox = zb[miny:maxy + 1, minx:maxx + 1]; ibox = img[miny:maxy + 1, minx:maxx + 1]
    m = (cov > 0) & (depth < zbox)
    ibox[m] = (1.0 - cov[m]) * ibox[m] + cov[m] * val
    zm = m & (cov > 0.5)
    zbox[zm] = depth[zm]


def render(centers, pose, size, *, elev, azim, light, ambient, diffuse, cast_shadow, shadow_strength, world_radius,
           roll=0, dist=8.0, focal_length=1.0, margin=0.0, bg=0.0, supersample=2, edges=True, edge_value=0.10,
           edge_width=None):
    """A cube figure (centers in its own frame, posed by the 3x3 `pose`) as a (size x size) image in [0, 1].

    The camera looks at the figure's centroid from `dist` bounding-sphere radii (`world_radius`); one light fixed in
    the world (`light`, a direction) gives each face ambient + diffuse * cos(angle to the light), dimmed by
    `shadow_strength` where another cube blocks the light. Cube edges are 1-px lines, or anti-aliased lines
    `edge_width` output pixels wide (display images)."""
    centers = np.asarray(centers, float)
    pose = np.asarray(pose, float)

    Vb, Nb, Cb = faces_from_centers(centers)
    V = Vb @ pose.T; Nw = Nb @ pose.T

    Cw = centers @ pose.T
    c = Cw.mean(0)
    u, v, w = _view_basis(elev, azim, roll)
    cam_r = float(world_radius)
    eye = c + dist * cam_r * w

    S = max(1, int(supersample)) * size
    xy, depth = _project(V.reshape(-1, 3), eye, u, v, w, focal_length)
    xy = xy.reshape(len(V), 4, 2); depth = depth.reshape(len(V), 4)
    cxy = _project(c[None, :], eye, u, v, w, focal_length)[0][0]
    scale = (0.5 - margin) * (S - 1) * dist / focal_length              # one scale: world_radius fills the frame
    px = 0.5 * (S - 1) + (xy - cxy) * scale

    L = np.asarray(light, float); L /= np.linalg.norm(L) + 1e-12         # the light, world frame
    Lb = pose.T @ L; Lb /= np.linalg.norm(Lb) + 1e-12                    # the same light, figure frame
    n = Nw / (np.linalg.norm(Nw, axis=1, keepdims=True) + 1e-12)
    face_nL = np.clip(n @ L, 0, None)

    img = np.full((S, S), float(bg)); zb = np.full((S, S), np.inf)
    for f in range(len(V)):
        origin = np.rint(Cb[f]).astype(int)
        for tri in ([0, 1, 2], [0, 2, 3]):
            if cast_shadow and face_nL[f] > 1e-6:
                _fill_shadow(img, zb, px[f, tri], depth[f, tri], Vb[f, tri], Nb[f], face_nL[f],
                             ambient, diffuse, centers, origin, Lb, shadow_strength)
            else:
                _fill_flat(img, zb, px[f, tri], depth[f, tri], float(np.clip(ambient + diffuse * face_nL[f], 0, 1)))
    if edges:
        hw = None if edge_width is None else edge_width * max(1, int(supersample)) / 2.0
        for f in range(len(V)):
            for i in range(4):
                j = (i + 1) % 4
                if hw is None:
                    _draw_line(img, zb, px[f, i], px[f, j], depth[f, i], depth[f, j], edge_value)
                else:
                    _draw_line_aa(img, zb, px[f, i], px[f, j], depth[f, i], depth[f, j], edge_value, hw)

    if S != size:
        ss = S // size; img = img.reshape(size, ss, size, ss).mean(axis=(1, 3))
    return img
