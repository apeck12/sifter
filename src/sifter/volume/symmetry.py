"""
Point-group tests for unsymmetrised maps (relax / RELION seeds, cluster maps,
C1 refinements).

Two tests are implemented, both evaluated in a candidate symmetry frame:

* Test A, operator group against a random-axis null: the per-element score
  s(g) = CC(x, g.x) for every non-identity element g of the group, averaged
  per class of elements and over the whole group. The null repeats the same
  scores in randomly oriented frames. It answers "is this map symmetric
  under this group's operators, about this frame?" but does not pick n for
  barrels or rings, which correlate with themselves under any rotation about
  their axis.

* Test B, same-axis harmonic shares: the axial profile
  P(theta) = CC(x, R_axis(theta) x) and the profile of 180-degree rotations
  about perpendicular axes, Q(phi). Their cosine coefficients c_m give the
  n-fold shares S_n = sum_{m in nZ} c_m+ / sum_m c_m+ (and Sp_n from Q). This
  is the statistic that picks n.

Frames
------
A frame is a rigid transform (R, t) in the convention of
sifter.volume.align (volumes are (z, y, x) arrays):

    W(x) = V(R^T (x - c) - t + c),   c = shape / 2.0,

where W is the map in its symmetry frame: the principal (n-fold) axis along
array axis 0 (Relion's z), a perpendicular 2-fold of Dn along array axis 2
(Relion's x), and the symmetry centre at c. Frames are therefore ordinary
sifter transforms: save_transform writes them, and `sifter register apply`
resamples a map (or rotates particles) into the symmetry frame.

Inside this module t is in voxels of the working grid (the map after the
Fourier crop to `target_apix`); scan_map converts to and from voxels of the
input map, which is what it returns.

Candidate frames come from relion_align_symmetry (see frame_from_relion).
Each one is then refined locally (rotation and/or translation) to maximise
the group score; for groups with operators that move points along the
principal axis (Dn, T, O, I) the translation search starts with a scan of the
shift along that axis, since the centre of mass relion_align_symmetry centres
on need not lie on the particle's equator.

Nulls
-----
Null frames are random rotations Q of the starting frame (equivalently, every
element conjugated by a random rotation), about the same centre. By default
("matched") each null frame gets the same local search as the observed one,
and null frames that converge onto the observed axis are flagged so that they
can be excluded; otherwise they inflate the null SD. The "unrefined" null
evaluates the null frames without any search. p = (k + 1) / (N + 1), with k
the number of null values >= the observed one; z = (obs - mean) / sd.

Symmetry operators
------------------
Relion's conventions: Cn / Dn with the n-fold on z and (Dn) a 2-fold on x;
T, O and I from the expansion starfiles in sifter.particle.data. Operators
are converted from Relion's (x, y, z) to array (z, y, x) order by conjugation
with the axis flip P.
"""
import re
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

P_FLIP = np.eye(3)[::-1]

DEFAULT_NS = tuple(range(2, 13))


# ===========================================================================
# Symmetry operators
# ===========================================================================

def xyz_to_zyx(R):
    """Express a rotation given in (x, y, z) coordinates in array (z, y, x) order."""
    return P_FLIP @ np.asarray(R, float) @ P_FLIP


def rotation_angle_axis(R):
    """
    Rotation angle (degrees, in [0, 180]) and unit axis of a rotation matrix.
    The sign of the axis is arbitrary.
    """
    R = np.asarray(R, float)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    w, v = np.linalg.eig(R)
    a = np.real(v[:, np.argmin(np.abs(w - 1))])
    return ang, a / np.linalg.norm(a)


def parse_group(sym):
    """
    Split a Relion point-group name.

    Returns
    -------
    (family, n): ('C', n) or ('D', n) for cyclic / dihedral groups, else
        (name, None) for T, O and I[1-4]
    """
    s = str(sym).strip().upper()
    m = re.fullmatch(r'([CD])(\d+)', s)
    if m:
        n = int(m.group(2))
        if n < 1:
            raise ValueError(f"invalid symmetry group '{sym}'")
        return m.group(1), n
    if re.fullmatch(r'T|O|I\d?', s):
        return s, None
    raise ValueError(f"unrecognised symmetry group '{sym}'; expected Cn, Dn, T, O or I[1-4]")


def _rot_xyz(axis, deg):
    axis = np.asarray(axis, float)
    return Rotation.from_rotvec(np.radians(deg) * axis / np.linalg.norm(axis)).as_matrix()


def group_operators(sym):
    """
    Non-identity elements of a point group in Relion's frame, in array
    (z, y, x) order, and their classes.

    Classes:
      Cn / Dn: 'Cn_z' (the n - 1 rotations about the principal axis) and,
          for Dn, 'C2_perp' (the n perpendicular 2-folds).
      T / O / I: 'C{k}_{angle}', the rotations by `angle` about the k-fold
          axes, e.g. for O 'C4_90' (the six +-90 deg rotations), 'C4_180',
          'C3_120' and 'C2_180'.

    Parameters
    ----------
    sym: Relion point-group name, e.g. 'C7', 'D7', 'T', 'O', 'I2'

    Returns
    -------
    elements: (k, 3, 3) array, ZYX convention
    classes: dict class name -> array of indices into elements
    """
    family, n = parse_group(sym)
    if family in ("C", "D"):
        els = [_rot_xyz([0, 0, 1], 360.0 * k / n) for k in range(1, n)]
        if family == "D":
            els += [_rot_xyz([np.cos(np.pi * k / n), np.sin(np.pi * k / n), 0.0], 180.0) for k in range(n)]
        elements = np.array([xyz_to_zyx(R) for R in els]).reshape(-1, 3, 3)
        classes = {"Cn_z": np.arange(n - 1)}
        if family == "D":
            classes["C2_perp"] = np.arange(n - 1, 2 * n - 1)
        return elements, classes

    from sifter.particle.symmetry import sym_ops_from_group
    ops = [R for R in sym_ops_from_group(family) if not np.allclose(R, np.eye(3), atol=1e-6)]
    elements = np.array([xyz_to_zyx(R) for R in ops])
    info = [rotation_angle_axis(R) for R in elements]
    # order of each element's axis = 360 / the smallest angle among elements sharing it
    orders = []
    for ang, ax in info:
        smallest = min(a for a, b in info if abs(abs(np.dot(ax, b)) - 1) < 1e-4)
        orders.append(int(round(360.0 / smallest)))
    classes = {}
    for i, ((ang, _), k) in enumerate(zip(info, orders)):
        classes.setdefault(f"C{k}_{int(round(ang))}", []).append(i)
    return elements, {k: np.array(v) for k, v in sorted(classes.items(), key=lambda kv: kv[0], reverse=True)}


def generator_classes(sym):
    """
    The element classes whose presence establishes the group, as in the OGDH
    scan: a group is present only if every one of them beats its null (read
    the minimum z). A subgroup always fits at least as well as its
    supergroup, so the group score alone cannot decide between them.

      Cn: Cn_z;  Dn: Cn_z, C2_perp;  T: C3_120, C2_180;  O: C4_90, C3_120;
      I: C5_72, C3_120 (the primitive rotations about the two highest-order
      kinds of axis).
    """
    family, n = parse_group(sym)
    if family == "C":
        return ["Cn_z"]
    if family == "D":
        return ["Cn_z", "C2_perp"] if n > 1 else ["C2_perp"]
    els, _ = group_operators(sym)
    orders = sorted({k for _, k in symmetry_axes(els)}, reverse=True)[:2]
    return [f"C{k}_{int(round(360 / k))}" for k in orders]


def element_table(elements, classes):
    """Per-element description: class, rotation angle and axis (frame coordinates, ZYX)."""
    cls_of = {int(i): name for name, idx in classes.items() for i in idx}
    rows = []
    for i, g in enumerate(elements):
        ang, ax = rotation_angle_axis(g)
        ax = np.where(np.abs(ax) < 1e-9, 0.0, ax)
        ax = ax if ax[np.flatnonzero(np.abs(ax) > 1e-6)[0]] > 0 else -ax     # first non-zero component positive
        rows.append(dict(element=i, cls=cls_of.get(i, ""), angle=round(ang, 3),
                         frame_axis_z=ax[0], frame_axis_y=ax[1], frame_axis_x=ax[2]))
    return rows


def class_axes(elements, classes, tol=1e-4):
    """
    The distinct axes of every element class.

    Returns
    -------
    {class: [(axis in frame coordinates (ZYX, first non-zero component
        positive), [indices of the class's elements about that axis])]}
        e.g. O's 'C4_90': three axes with the +90 and -90 deg rotation each
    """
    desc = element_table(elements, classes)
    out = {}
    for name, idx in classes.items():
        axes = []
        for i in idx:
            d = desc[int(i)]
            a = np.array([d["frame_axis_z"], d["frame_axis_y"], d["frame_axis_x"]])
            for b, members in axes:
                if abs(abs(a @ b) - 1) < tol:
                    members.append(int(i))
                    break
            else:
                axes.append((a, [int(i)]))
        out[name] = axes
    return out


def has_principal_axis(sym):
    """True for Cn / Dn, whose frames are characterised by one principal axis."""
    return parse_group(sym)[0] in ("C", "D")


def rot_axial(deg):
    """Rotation by `deg` about array axis 0 (the frame's principal axis), ZYX convention."""
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_perp(phi):
    """180-degree rotation about the perpendicular axis at angle `phi` from x towards y, ZYX convention."""
    p = np.radians(phi)
    u = np.array([0.0, np.sin(p), np.cos(p)])
    return 2 * np.outer(u, u) - np.eye(3)


# ===========================================================================
# Map preparation and the masked correlation
# ===========================================================================

def parse_filter(spec):
    """
    Gaussian filter from a spec string: 'bpHIGH-LOW' band-pass (e.g. 'bp12-30',
    resolutions in Angstrom), 'lpRES' low-pass (e.g. 'lp20') or 'none'.

    Returns
    -------
    function of spatial frequency |k| (1/A) -> filter gain
    """
    s = str(spec).strip().lower()
    if s == "none":
        return lambda K: np.ones_like(K)
    m = re.fullmatch(r'bp([\d.]+)-([\d.]+)', s)
    if m:
        hi, lo = sorted(float(x) for x in m.groups())
        return lambda K: np.exp(-2 * (hi * K) ** 2) * (1 - np.exp(-2 * (lo * K) ** 2))
    m = re.fullmatch(r'lp([\d.]+)', s)
    if m:
        res = float(m.group(1))
        return lambda K: np.exp(-2 * (res * K) ** 2)
    raise ValueError(f"unrecognised filter '{spec}'; expected e.g. 'bp12-30', 'lp20' or 'none'")


def working_grid(n, apix, target_apix):
    """
    Even box size and exact pixel size of the working grid after a Fourier
    crop of an n^3 map at `apix` towards `target_apix` (never upsampled).
    """
    N = int(min(n, max(2, 2 * round(n * apix / target_apix / 2))))
    return N, n * apix / N


def _check_box(vol):
    if vol.ndim != 3 or len(set(vol.shape)) != 1 or vol.shape[0] % 2:
        raise ValueError(f"expected a cubic box with an even edge, got {vol.shape}")


def prepare_map(vol, apix, filt="bp12-30", target_apix=6.0):
    """
    Filter a map and Fourier-crop it to the working grid. The box centre
    (shape / 2.0) is preserved, so frames carry over by scaling t.

    Returns
    -------
    (working volume as float64, working pixel size)
    """
    vol = np.asarray(vol, np.float64)
    _check_box(vol)
    n = vol.shape[0]
    N, apix_w = working_grid(n, apix, target_apix)
    k = np.fft.fftfreq(n, apix)
    K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    F = np.fft.fftn(vol) * parse_filter(filt)(K)
    idx = np.r_[0:N // 2, n - N // 2:n]
    out = np.real(np.fft.ifftn(F[np.ix_(idx, idx, idx)])) * (N / n) ** 3
    return out, apix_w


def spline_coefficients(vol):
    """Cubic spline coefficients for repeated sampling with sample()."""
    return spline_filter(np.asarray(vol, np.float64), order=3, mode="mirror")


def radial_profile(vol, apix, center=None):
    """
    Spherically averaged density, to size the mask.

    Returns
    -------
    (radii in Angstrom, mean density per one-voxel shell)
    """
    vol = np.asarray(vol, float)
    c = np.array(vol.shape) / 2.0 if center is None else np.asarray(center, float)
    zz, yy, xx = np.indices(vol.shape)
    r = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    b = np.round(r).astype(int).ravel()
    prof = np.bincount(b, vol.ravel()) / np.maximum(np.bincount(b), 1)
    return np.arange(len(prof)) * apix, prof


DEFAULT_EDGE_FRACTION = 0.2


def resolve_edge_width(radius, edge_width=None):
    """Width of the soft edge in Angstrom; default 20 % of the radius (so it reaches 0 at 1.2 x radius)."""
    w = DEFAULT_EDGE_FRACTION * radius if edge_width is None else float(edge_width)
    if radius <= 0 or w <= 0:
        raise ValueError(f"mask: radius ({radius}) and edge width ({w}) must be positive")
    return w


def spherical_mask(n, apix, radius, edge_width=None, shape="cos"):
    """
    Soft spherical mask about the box centre (shape / 2.0): 1 out to
    `radius`, falling to 0 at radius + edge_width (Angstrom; edge_width
    defaults to 0.2 x radius), by a raised cosine ('cos') or linearly
    ('linear'). Spherical, so that every rotation is compared fairly.
    """
    width = resolve_edge_width(radius, edge_width)
    g = np.arange(n) - n / 2.0
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(zz ** 2 + yy ** 2 + xx ** 2) * apix
    t = np.clip((r - radius) / width, 0, 1)
    if shape == "cos":
        return 0.5 * (1 + np.cos(np.pi * t))
    if shape == "linear":
        return 1 - t
    raise ValueError(f"unknown mask edge shape '{shape}'")


@dataclass
class ScoringGrid:
    """
    The points scored by weighted_cc: the support of a soft mask on the
    working grid.

    pts: (3, M) ZYX offsets of the support voxels from the box centre n / 2
    w: (M,) mask weights at those voxels
    support: (n, n, n) boolean support
    n: box size; apix: pixel size of the working grid
    """
    pts: np.ndarray
    w: np.ndarray
    support: np.ndarray
    n: int
    apix: float

    @classmethod
    def from_mask(cls, mask, apix):
        mask = np.asarray(mask, float)
        n = mask.shape[0]
        sup = mask > 0
        idx = np.array(np.nonzero(sup), float)
        return cls(pts=idx - n / 2.0, w=mask[sup], support=sup, n=n, apix=float(apix))

    @classmethod
    def sphere(cls, n, apix, radius, edge_width=None, shape="cos"):
        return cls.from_mask(spherical_mask(n, apix, radius, edge_width, shape), apix)


def weighted_cc(a, b, w):
    """Masked, mean-subtracted correlation of two sample vectors with weights w."""
    x = a * w
    y = b * w
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / den) if den > 0 else 0.0


def sample(coef, grid, R, t, g=None):
    """
    Values at the grid points of the map in frame (R, t), optionally acted on
    by a symmetry element g (frame coordinates):

        (g.W)(x) = V(R^T g^T (x - c) - t + c)

    coef: spline coefficients (spline_coefficients) of V on the working grid
    t: ZYX translation in working-grid voxels
    """
    M = R.T if g is None else R.T @ g.T
    src = M @ grid.pts - np.asarray(t, float)[:, None] + grid.n / 2.0
    return map_coordinates(coef, src, order=3, mode="mirror", prefilter=False)


# ===========================================================================
# Frames from relion_align_symmetry
# ===========================================================================

_RE_COM = re.compile(r"Center of mass: x= *(\S+) y= *(\S+) z= *(\S+)")
_RE_SOL = re.compile(r"refined solution is ROT = (\S+) TILT = (\S+) PSI = (\S+)")


def parse_relion_align_log(path):
    """
    Centre of mass and final orientation from a relion_align_symmetry log.

    Returns
    -------
    com: (3,) centre of mass in (x, y, z) voxels from the box centre
    euler: (rot, tilt, psi) of the last refined solution, degrees
    """
    with open(path) as f:
        s = f.read()
    m = _RE_COM.search(s)
    sols = _RE_SOL.findall(s)
    if m is None or not sols:
        raise ValueError(f"{path}: no centre of mass / refined solution found")
    return np.array([float(x) for x in m.groups()]), tuple(float(x) for x in sols[-1])


def frame_from_relion(com_xyz, euler, shape):
    """
    The frame (R, t) of a relion_align_symmetry solution, in sifter's convention.

    relion_align_symmetry moves the centre of mass to the box centre and then
    rotates; its aligned map is out(r) = v(A^T r + com) in (x, y, z) voxels
    about the box centre, with A = Euler_angles2matrix(rot, tilt, psi). In
    array (z, y, x) order with sifter's convention this is

        R = P A P,   t = -P com,

    with t in voxels of the map the log refers to. Relion's box centre is
    n // 2, which equals sifter's shape / 2.0 only for even boxes, so odd
    boxes are rejected.
    """
    if any(int(s) % 2 for s in shape):
        raise ValueError(f"frame_from_relion needs an even box, got {tuple(shape)}")
    from sifter.particle.rotation import euler_to_matrix_batch
    A = euler_to_matrix_batch(np.array([euler], float))[0]
    return P_FLIP @ A @ P_FLIP, -P_FLIP @ np.asarray(com_xyz, float)


def frame_check_cc(vol, aligned, apix, R, t, grid, filt="bp12-30", target_apix=6.0):
    """
    Masked band-limited correlation between the map resampled into frame
    (R, t) (t in input voxels) and Relion's aligned map: confirms that a
    frame reproduces relion_align_symmetry's solution (expect >= 0.99).
    """
    from sifter.volume.align import apply_rigid_transform
    ours = apply_rigid_transform(np.asarray(vol, float), R, t, order=3)
    a = prepare_map(ours, apix, filt, target_apix)[0][grid.support]
    b = prepare_map(aligned, apix, filt, target_apix)[0][grid.support]
    return weighted_cc(a, b, grid.w)


# ===========================================================================
# Test A: per-element scores
# ===========================================================================

def element_scores(coef, grid, R, t, elements):
    """s(g) = CC(W, g.W) for every element, W the map in frame (R, t)."""
    base = sample(coef, grid, R, t)
    return np.array([weighted_cc(base, sample(coef, grid, R, t, g), grid.w) for g in elements])


def group_scores(scores, classes):
    """Group score (mean over all elements) and the mean of each class."""
    out = {"group": float(np.mean(scores))}
    out.update({f"class:{k}": float(np.mean(scores[v])) for k, v in classes.items() if len(v)})
    return out


def group_score(coef, grid, R, t, elements):
    return float(np.mean(element_scores(coef, grid, R, t, elements)))


# ===========================================================================
# Local frame search
# ===========================================================================

def moves_principal_axis(elements):
    """True if some element does not fix the frame's principal axis (array axis 0)."""
    return bool(np.any(np.asarray(elements)[:, 0, 0] < 0.999))


def scan_axial_shift(coef, grid, R, t, elements, half_range=3.0, step=0.25):
    """
    Best symmetry centre along the frame's principal axis: the group score
    for centre shifts of up to +-half_range working voxels along the axis.
    Returns the translation t (working voxels) of the best shift.
    """
    axis = R[0]   # the frame's axis 0 expressed in input coordinates
    shifts = np.arange(-half_range, half_range + 1e-9, step)
    ts = [np.asarray(t, float) - s * axis for s in shifts]
    scores = [group_score(coef, grid, R, tt, elements) for tt in ts]
    return ts[int(np.argmax(scores))]


def refine_frame(coef, grid, R0, t0, elements, mode="RT", max_rot=6.0, max_shift=3.0,
                 axial_scan=None, axial_range=3.0, axial_step=0.25):
    """
    Local search of a frame for the maximum group score (Nelder-Mead).

    Parameters
    ----------
    coef: spline coefficients of the merged map (working grid)
    R0, t0: starting frame (t0 in working voxels)
    elements: group elements (group_operators)
    mode: 'none', 'R' (rotation only), 'T' (translation only) or 'RT'
    max_rot: soft cap on the rotation away from R0, degrees
    max_shift: soft cap on the translation away from the (scanned) start, working voxels
    axial_scan: scan the centre along the principal axis before the
        translation search; default: whenever some element moves the axis
        (Dn, T, O, I) and the mode includes translation
    axial_range, axial_step: the scan, in working voxels

    Returns
    -------
    R, t, info: info holds the group score, rotation (deg) and shift
        (working voxels) away from the start, and the number of evaluations
    """
    R0 = np.asarray(R0, float)
    t0 = np.asarray(t0, float)
    if mode not in ("none", "R", "T", "RT"):
        raise ValueError(f"unknown search mode '{mode}'")
    if mode == "none":
        return R0, t0, dict(score=group_score(coef, grid, R0, t0, elements), rot_deg=0.0,
                            shift_px=0.0, nfev=1)

    ts = t0
    if "T" in mode:
        if axial_scan is None:
            axial_scan = moves_principal_axis(elements)
        if axial_scan:
            ts = scan_axial_shift(coef, grid, R0, t0, elements, axial_range, axial_step)

    def penalty(d, cap):
        return max(0.0, d - cap) * 0.05

    if mode == "R":
        def unpack(x):
            return Rotation.from_rotvec(np.radians(x)).as_matrix() @ R0, ts

        def f(x):
            R, t = unpack(x)
            return -group_score(coef, grid, R, t, elements) + penalty(np.linalg.norm(x), max_rot)
        steps = [2.0, 2.0, 2.0]
    elif mode == "T":
        def unpack(x):
            return R0, ts + x

        def f(x):
            return -group_score(coef, grid, R0, ts + x, elements) + penalty(np.linalg.norm(x), max_shift)
        steps = [0.5, 0.5, 0.5]
    else:
        def unpack(x):
            return Rotation.from_rotvec(np.radians(x[:3])).as_matrix() @ R0, ts + x[3:]

        def f(x):
            R, t = unpack(x)
            return (-group_score(coef, grid, R, t, elements) + penalty(np.linalg.norm(x[:3]), max_rot)
                    + penalty(np.linalg.norm(x[3:]), max_shift))
        steps = [2.0, 2.0, 2.0, 0.5, 0.5, 0.5]

    k = len(steps)
    res = minimize(f, np.zeros(k), method="Nelder-Mead",
                   options=dict(initial_simplex=np.vstack([np.zeros(k), np.diag(steps)]),
                                maxfev=200 * k // 2, xatol=0.05, fatol=1e-5))
    R, t = unpack(res.x)
    return R, t, dict(score=group_score(coef, grid, R, t, elements),
                      rot_deg=rotation_angle_axis(R @ R0.T)[0],
                      shift_px=float(np.linalg.norm(t - t0)), nfev=int(res.nfev))


# ===========================================================================
# Test B: harmonic shares about the principal axis
# ===========================================================================

def axis_profiles(coefs, grid, R, t, step=2.0):
    """
    Axial profile P(theta) = CC(W, R_axis(theta) W), theta in [0, 360), and
    perpendicular profile Q(phi) = CC(W, R_u(phi)(180) W), phi in [0, 180),
    about the frame's principal axis.

    coefs: [merged] or [merged, half1, half2] spline coefficients. With half
        maps the cross-profile 1/2 [CC(h1, R h2) + CC(h2, R h1)] is added
        under 'h' (independent noise).

    Returns
    -------
    dict with 'theta', 'phi' and per kind ('m', 'h') 'z' and 'p' profiles
    """
    theta = np.arange(0.0, 360.0, step)
    phi = np.arange(0.0, 180.0, step)
    rots = {"z": [rot_axial(a) for a in theta], "p": [rot_perp(p) for p in phi]}
    out = {"theta": theta, "phi": phi}
    b = sample(coefs[0], grid, R, t)
    out["m"] = {k: np.array([weighted_cc(b, sample(coefs[0], grid, R, t, g), grid.w) for g in v])
                for k, v in rots.items()}
    if len(coefs) == 3:
        b1, b2 = sample(coefs[1], grid, R, t), sample(coefs[2], grid, R, t)
        out["h"] = {k: np.array([0.5 * (weighted_cc(b1, sample(coefs[2], grid, R, t, g), grid.w)
                                        + weighted_cc(b2, sample(coefs[1], grid, R, t, g), grid.w))
                                 for g in v])
                    for k, v in rots.items()}
    return out


def harmonic_shares(profile, angles, period, m_max=24, ns=DEFAULT_NS):
    """
    Cosine coefficients c_m (m = 1..m_max, cycles per `period` degrees) of a
    profile, and the n-fold shares S_n = sum_{m in nZ, m <= m_max} c_m+ /
    sum_m c_m+.

    Returns
    -------
    (c: (m_max,) array, shares: dict n -> S_n, NaN if no positive power)
    """
    w = 2 * np.pi * np.asarray(angles, float) / period
    c = np.array([np.mean(profile * np.cos(m * w)) for m in range(1, m_max + 1)])
    cp = np.clip(c, 0, None)
    tot = cp.sum()
    return c, {n: (float(cp[n - 1::n].sum() / tot) if tot > 0 else np.nan) for n in ns}


# ===========================================================================
# Scoring groups inside another group's frame
# ===========================================================================
#
# relion_align_symmetry puts each group in its own standard orientation, and
# a subgroup's standard orientation need not be the one it has inside a
# larger group: RELION's T has a 3-fold on z, while T inside O has its
# 2-folds on x, y and z. With a frame group F (e.g. O), a group H is scored
# inside F's frame in every orientation P with P H P^T contained in F (one per
# distinct subgroup, e.g. the three 4-fold axes for C4 / D4 in O), and the
# best orientation is kept, for the data and every null frame alike. H's
# frame is then P^T R for F's frame R, so H keeps its own element classes and
# its principal axis for test B. A group that is not a subgroup of F (e.g. I
# in O) is scored in its own RELION orientation within F's frame.
# ===========================================================================

def symmetry_axes(elements, tol=1e-4):
    """Distinct rotation axes of a set of elements, as (unit axis, order) pairs."""
    info = [rotation_angle_axis(R) for R in elements]
    axes = []
    for _, ax in info:
        if any(abs(abs(ax @ b) - 1) < tol for b, _ in axes):
            continue
        smallest = min(a for a, b in info if abs(abs(ax @ b) - 1) < tol)
        axes.append((ax, int(round(360.0 / smallest))))
    return axes


def _contains(container, elements, tol=1e-4):
    return all(min(np.abs(g - f).max() for f in container) < tol for g in elements)


def subgroup_embeddings(sym, frame_sym, tol=1e-4):
    """
    Orientations of group `sym` inside the frame of group `frame_sym`.

    Returns
    -------
    list of rotations P (ZYX), one per distinct subgroup P H P^T contained in
        frame_sym's elements (H = sym's elements in RELION's orientation);
        the identity first if RELION's orientation is already contained.
        Empty if sym is not a subgroup of frame_sym.
    """
    H, _ = group_operators(sym)
    F, _ = group_operators(frame_sym)
    if len(H) > len(F):
        return []
    found = [np.eye(3)] if _contains(F, H, tol) else []
    sets = [H] if found else []

    family, n = parse_group(sym)
    if family in ("C", "D"):
        a1, k1 = np.array([1.0, 0.0, 0.0]), n                       # principal axis (RELION z)
        a2, k2 = (np.array([0.0, 0.0, 1.0]), 2) if family == "D" else (None, None)   # a 2-fold (RELION x)
    else:
        axes = sorted(symmetry_axes(H, tol), key=lambda a: -a[1])
        a1, k1 = axes[0]
        a2, k2 = next((a, k) for a, k in axes[1:] if abs(abs(a @ a1) - 1) > tol)

    def add(P):
        sub = np.einsum("ij,njk,lk->nil", P, H, P)
        if _contains(F, sub, tol) and not any(_contains(S_, sub, tol) for S_ in sets):
            sets.append(sub)
            found.append(P)

    axes_F = symmetry_axes(F, tol)
    for b, o1 in axes_F:
        if o1 % k1:
            continue
        for b1 in (b, -b):
            if a2 is None:
                add(Rotation.align_vectors([b1], [a1])[0].as_matrix())
                continue
            ang = np.arccos(np.clip(a1 @ a2, -1, 1))
            for c, o2 in axes_F:
                if o2 % k2:
                    continue
                for b2 in (c, -c):
                    if abs(np.arccos(np.clip(b1 @ b2, -1, 1)) - ang) > 1e-3:
                        continue
                    P = Rotation.align_vectors([b1, b2], [a1, a2])[0].as_matrix()
                    if np.allclose(P @ a1, b1, atol=1e-6) and np.allclose(P @ a2, b2, atol=1e-6):
                        add(P)
    return found


def _same_group(a, b):
    return parse_group(a) == parse_group(b)


@dataclass
class ScoredGroup:
    """
    A group scored in a frame group's frame.

    embeddings: rotations P; the group's own frame is P^T R for the frame
        group's frame R
    embedded: False if the group is not a subgroup of the frame group (then
        its RELION orientation within the frame group's frame is used)
    """
    name: str
    elements: np.ndarray
    classes: dict
    embeddings: list
    embedded: bool


def scored_groups(groups, frame_sym):
    """ScoredGroup for every group, scored inside frame_sym's frame."""
    out = []
    for G in groups:
        els, cls = group_operators(G)
        Ps = [np.eye(3)] if _same_group(G, frame_sym) else subgroup_embeddings(G, frame_sym)
        out.append(ScoredGroup(G, els, cls, Ps or [np.eye(3)], bool(Ps)))
    return out


def best_embedding(coef, grid, R, t, sg):
    """(index, group scores) of the embedding of `sg` with the highest group score at frame (R, t)."""
    best = None
    for i, P in enumerate(sg.embeddings):
        sc = group_scores(element_scores(coef, grid, P.T @ R, t, sg.elements), sg.classes)
        if best is None or sc["group"] > best[1]["group"]:
            best = (i, sc)
    return best


# ===========================================================================
# Statistics at one frame (observed and null alike)
# ===========================================================================

def frame_statistics(coefs, grid, R, t, elements, classes, ns=DEFAULT_NS, m_max=24, step=2.0,
                     return_profiles=False):
    """
    Test A (merged map) and test B (merged map 'm'; half-map cross-profile 'h'
    when half maps are given) at frame (R, t).

    Keys: 'A:group', 'A:class:<name>', 'E:<i>' (the score of element i),
    'B:<kind>:S<n>', 'B:<kind>:Sp<n>'.
    """
    el = element_scores(coefs[0], grid, R, t, elements)
    stats = {f"A:{k}": v for k, v in group_scores(el, classes).items()}
    stats.update({f"E:{i}": float(v) for i, v in enumerate(el)})
    prof = axis_profiles(coefs, grid, R, t, step)
    for kind in ("m", "h"):
        if kind not in prof:
            continue
        cz, sz = harmonic_shares(prof[kind]["z"], prof["theta"], 360.0, m_max, ns)
        cp, sp = harmonic_shares(prof[kind]["p"], prof["phi"], 180.0, m_max, ns)
        prof[kind].update(c_z=cz, c_p=cp)
        stats.update({f"B:{kind}:S{n}": v for n, v in sz.items()})
        stats.update({f"B:{kind}:Sp{n}": v for n, v in sp.items()})
    return (stats, prof) if return_profiles else stats


# ===========================================================================
# Nulls
# ===========================================================================

def random_rotations(n, seed=0):
    """n uniformly random rotation matrices."""
    if n <= 0:
        return np.zeros((0, 3, 3))
    return Rotation.random(n, random_state=seed).as_matrix()


def scored_statistics(coefs, grid, R, t, scored, stats=None, return_profiles=False):
    """
    frame_statistics of every scored group at the frame group's frame (R, t),
    each group in its best embedding.

    Returns
    -------
    {group: dict(stats, embedding (index), R (the group's frame), profiles)}
    """
    out = {}
    for sg in scored:
        i, _ = best_embedding(coefs[0], grid, R, t, sg)
        RH = sg.embeddings[i].T @ R
        res = frame_statistics(coefs, grid, RH, t, sg.elements, sg.classes,
                               return_profiles=return_profiles, **(stats or {}))
        st, prof = res if return_profiles else (res, None)
        out[sg.name] = dict(stats=st, embedding=i, R=RH, profiles=prof)
    return out


def null_frame(coefs, grid, Q, R0, t0, frame_elements, scored, search=None, stats=None):
    """
    One null frame: the starting frame rotated by Q (about the same centre),
    given the search `search` (refine_frame kwargs, objective = the frame
    group's score; None = no search), then every scored group evaluated
    with scored_statistics.

    Returns
    -------
    (scored_statistics result, R, t)
    """
    R = np.asarray(Q, float) @ np.asarray(R0, float)
    t = np.asarray(t0, float)
    if search:
        R, t, _ = refine_frame(coefs[0], grid, R, t, frame_elements, **search)
    return scored_statistics(coefs, grid, R, t, scored, stats), R, t


_WORKER = {}


def _init_worker(payload):
    _WORKER.clear()
    _WORKER.update(payload)


def _null_worker(Q):
    w = _WORKER
    return null_frame(w["coefs"], w["grid"], Q, w["R0"], w["t0"], w["frame_elements"], w["scored"],
                      w["search"], w["stats"])


def run_nulls(coefs, grid, Qs, R0, t0, frame_elements, scored, search=None, stats=None, procs=1):
    """null_frame for every rotation in Qs, over `procs` processes."""
    payload = dict(coefs=coefs, grid=grid, R0=R0, t0=t0, frame_elements=frame_elements, scored=scored,
                   search=search, stats=stats)
    if procs <= 1 or len(Qs) <= 1:
        _init_worker(payload)
        return [_null_worker(Q) for Q in Qs]
    with Pool(procs, initializer=_init_worker, initargs=(payload,)) as pool:
        return pool.map(_null_worker, list(Qs), chunksize=1)


def frame_distance(R_a, R_b, elements=None, principal_axis=True):
    """
    Angle (degrees) between two frames: between their principal axes (either
    sign) if principal_axis, else the rotation between them modulo the group
    (smallest angle of g R_b R_a^T over g in the group and the identity).
    """
    R_a, R_b = np.asarray(R_a, float), np.asarray(R_b, float)
    if principal_axis:
        return float(np.degrees(np.arccos(np.clip(abs(R_a[0] @ R_b[0]), 0, 1))))
    D = R_b @ R_a.T
    cands = [np.eye(3)] + ([] if elements is None else list(elements))
    return min(rotation_angle_axis(g @ D)[0] for g in cands)


def null_summary(observed, null_values):
    """
    Observed value against a null sample: null mean / sd / max, z,
    p = (k + 1) / (N + 1) and p_null_ge = k / N, k = #(null >= observed).
    """
    nv = np.asarray(null_values, float)
    nv = nv[np.isfinite(nv)]
    N = len(nv)
    if N == 0 or not np.isfinite(observed):
        return dict(n_null=N, null_mean=np.nan, null_sd=np.nan, null_max=np.nan, z=np.nan,
                    p=np.nan, p_null_ge=np.nan)
    k = int((nv >= observed).sum())
    sd = float(nv.std(ddof=1)) if N > 1 else np.nan
    return dict(n_null=N, null_mean=float(nv.mean()), null_sd=sd, null_max=float(nv.max()),
                z=(observed - nv.mean()) / sd if sd and sd > 0 else np.nan,
                p=(k + 1) / (N + 1), p_null_ge=k / N)


def _split_key(key):
    """'A:group' / 'A:class:Cn_z' / 'E:3' / 'B:m:S7' -> (test, kind, stat, n)."""
    parts = key.split(":", 2)
    if parts[0] == "A":
        return "A", "m", key[2:], np.nan
    if parts[0] == "E":
        return "E", "m", "element", int(parts[1])
    m = re.fullmatch(r'(Sp|S)(\d+)', parts[2])
    return "B", parts[1], m.group(1), int(m.group(2))


def statistic_rows(observed, nulls, converged=None, **labels):
    """
    Long-format rows: every observed statistic against the null sample, over
    all null frames ('all') and, if `converged` is given, without the
    converged ones ('excl').
    """
    subsets = {"all": np.ones(len(nulls), bool)}
    n_conv = 0
    if converged is not None:
        converged = np.asarray(converged, bool)
        subsets["excl"] = ~converged
        n_conv = int(converged.sum())
    rows = []
    for key, obs in observed.items():
        test, kind, stat, n = _split_key(key)
        vals = np.array([s.get(key, np.nan) for s in nulls], float)
        for name, sel in subsets.items():
            rows.append(dict(labels, test=test, kind=kind, stat=stat, n=n, subset=name, score=obs,
                             n_converged=n_conv, **null_summary(obs, vals[sel])))
    return rows


# ===========================================================================
# Driver
# ===========================================================================

def axis_rows(observed, nulls, elements, classes, R_frame, converged=None, **labels):
    """
    Per-axis scores and the ranked-axis test of every element class.

    The score of an axis is the mean of the class's element scores about it
    (e.g. the +-90 deg rotations about one 4-fold axis). The class score
    averages its axes, so one strong axis can carry it. The ranked-axis test
    asks how many axes are present: the axes are sorted weakest first, in the
    data and separately within every null frame, and the k-th weakest
    observed axis is compared with the null distribution of the k-th
    weakest. If rank k beats the null, at least n_axes - k + 1 axes are
    present; rank 1 beating the null means all of them are.

    Rows, per class and null subset ('all' / 'excl' as statistic_rows):
      kind 'axis': every axis against its own null (axis = its index);
      kind 'rank': rank 1..n_axes (1 = weakest) against the null's same
        rank; `axis` is the observed axis holding that rank.
    Each row carries the axis in frame and input coordinates (ZYX).
    """
    subsets = {"all": np.ones(len(nulls), bool)}
    n_conv = 0
    if converged is not None:
        converged = np.asarray(converged, bool)
        subsets["excl"] = ~converged
        n_conv = int(converged.sum())
    rows = []
    for cls, axes in class_axes(elements, classes).items():
        n_ax = len(axes)
        obs = np.array([np.mean([observed[f"E:{i}"] for i in idx]) for _, idx in axes])
        nv = np.array([[np.mean([s[f"E:{i}"] for i in idx]) for _, idx in axes] for s in nulls],
                      float).reshape(len(nulls), n_ax)
        order = np.argsort(obs, kind="stable")
        rank_of = np.empty(n_ax, int)
        rank_of[order] = np.arange(1, n_ax + 1)
        nv_sorted = np.sort(nv, axis=1)

        def geom(k):
            a = axes[k][0]
            a_in = np.asarray(R_frame, float).T @ a
            return dict(axis=int(k), n_elements=len(axes[k][1]), frame_axis_z=a[0], frame_axis_y=a[1],
                        frame_axis_x=a[2], axis_z=a_in[0], axis_y=a_in[1], axis_x=a_in[2])

        for name, sel in subsets.items():
            for k in range(n_ax):
                rows.append(dict(labels, kind="axis", cls=cls, n_axes=n_ax, rank=int(rank_of[k]), subset=name,
                                 score=float(obs[k]), n_converged=n_conv, **geom(k),
                                 **null_summary(obs[k], nv[sel, k])))
            for r in range(n_ax):
                rows.append(dict(labels, kind="rank", cls=cls, n_axes=n_ax, rank=r + 1, subset=name,
                                 score=float(obs[order[r]]), n_converged=n_conv, **geom(order[r]),
                                 **null_summary(obs[order[r]], nv_sorted[sel, r])))
    return rows


def axes_present(rank_rows, alpha=0.01):
    """
    Number of axes present from the 'rank' rows of one class: n_axes - k + 1
    for the weakest rank k whose p <= alpha (0 if none).
    """
    sig = [int(r["rank"]) for r in rank_rows if np.isfinite(r["p"]) and r["p"] <= alpha]
    return (int(rank_rows[0]["n_axes"]) - min(sig) + 1) if sig else 0


def scan_map(vols, apix, starts, *, mask_radius, mask_edge_width=None, mask_edge_shape="cos", groups=None,
             filt="bp12-30", target_apix=6.0, search="RT", null="matched", nnull=200, seed=0, procs=1,
             conv_deg=10.0, max_rot=6.0, max_shift=18.0, axial_range=18.0, axial_step=1.5,
             ns=DEFAULT_NS, m_max=24, profile_step=2.0, aligned=None, min_align_cc=0.99, log=print):
    """
    Symmetry scan of one map.

    For each frame group F (the keys of `starts`): every candidate frame
    (e.g. relion_align_symmetry with the default and dense settings) is
    optionally checked against Relion's aligned map and searched locally for
    F's group score; the better searched frame is kept. The groups scored in
    F's frame (`groups[F]`, default just F; see subgroup_embeddings) are then
    evaluated with tests A and B at that frame (and at its unsearched start)
    and compared with the null, whose frames are searched for F's score too.

    Parameters
    ----------
    vols: dict with 'merged' and optionally 'half1', 'half2' (arrays, same box)
    apix: pixel size of the input maps, Angstrom
    starts: {frame group: {variant: (R, t)}}, frames in sifter's convention
        with t in input voxels (frame_from_relion)
    mask_radius, mask_edge_width, mask_edge_shape: spherical mask (Angstrom;
        the edge width defaults to 0.2 x the radius)
    groups: {frame group: [groups scored in its frame]}; the frame group
        itself is always scored. Default: each frame group scores only itself
    filt, target_apix: map preparation (prepare_map)
    search: local search of every frame: 'RT', 'R', 'T' or 'none'
    null: 'matched' (null frames get the same search) or 'unrefined'
    nnull, seed, procs: number of null frames, their seed, processes
    conv_deg: matched null: null frames within this angle of the observed
        frame (of the frame group) are 'converged' and dropped in the 'excl'
        statistics
    max_rot (deg), max_shift, axial_range, axial_step (Angstrom): search caps
    ns, m_max, profile_step: test B
    aligned: optional {frame group: {variant: Relion aligned map}} for the frame check
    min_align_cc: minimum CC of the frame check

    Returns
    -------
    dict with
      frames: rows describing every start and searched frame
      scores: long-format statistic rows (tests A and B)
      elements: per-element rows of test A (score of every operator against
          its null, with its class, angle and axis)
      axes: per-axis and ranked-axis rows of test A (axis_rows)
      nulls: rows of null-frame statistics
      profiles: {(frame group, group): test-B profiles at the chosen frame}
      chosen: {(frame group, group): dict(R, t (input voxels), variant, score, embedding)}
      apix_working: pixel size of the working grid
    """
    if null not in ("matched", "unrefined"):
        raise ValueError(f"unknown null '{null}'")
    groups = groups or {}
    merged = np.asarray(vols["merged"], np.float64)
    _check_box(merged)
    keys = ["merged"] + (["half1", "half2"] if vols.get("half1") is not None else [])
    for k in keys[1:]:
        if np.shape(vols[k]) != merged.shape:
            raise ValueError(f"{k}: shape {np.shape(vols[k])} differs from the merged map {merged.shape}")
    prepared = [prepare_map(vols[k], apix, filt, target_apix) for k in keys]
    apix_w = prepared[0][1]
    coefs = [spline_coefficients(v) for v, _ in prepared]
    N = prepared[0][0].shape[0]
    width = resolve_edge_width(mask_radius, mask_edge_width)
    if (mask_radius + width) / apix_w > N / 2.0:
        log(f"warning: mask edge ({mask_radius + width:.1f} A) exceeds the half box ({N / 2.0 * apix_w:.1f} A)")
    grid = ScoringGrid.sphere(N, apix_w, mask_radius, width, mask_edge_shape)
    scale = apix / apix_w     # input voxels -> working voxels
    search_kw = dict(mode=search, max_rot=max_rot, max_shift=max_shift / apix_w,
                     axial_range=axial_range / apix_w, axial_step=axial_step / apix_w)
    stat_kw = dict(ns=tuple(ns), m_max=m_max, step=profile_step)
    Qs = random_rotations(nnull, seed)
    log(f"working grid {N}^3 at {apix_w:.3f} A, filter {filt}, mask {mask_radius:g} A + {width:g} A "
        f"{mask_edge_shape} edge ({grid.pts.shape[1]} voxels), search {search}, null {null} (N={nnull})")

    frames, scores, elements, axes, null_rows, profiles, chosen = [], [], [], [], [], {}, {}
    for F, variants in starts.items():
        F_els, _ = group_operators(F)
        principal = has_principal_axis(F)
        names = [F] + [G for G in groups.get(F, []) if not _same_group(G, F)]
        scored = scored_groups(names, F)
        for sg in scored[1:]:
            if sg.embedded:
                log(f"{sg.name} in the {F} frame: {len(sg.embeddings)} orientation(s), best one kept")
            else:
                log(f"warning: {sg.name} is not a subgroup of {F}; scored in its own RELION orientation "
                    f"within the {F} frame")

        cands = {}
        for var, (R0, t0_in) in variants.items():
            R0 = np.asarray(R0, float)
            t0 = np.asarray(t0_in, float) * scale
            cc = np.nan
            if aligned and aligned.get(F, {}).get(var) is not None:
                cc = frame_check_cc(merged, aligned[F][var], apix, R0, t0_in, grid, filt, target_apix)
                if cc < min_align_cc:
                    raise ValueError(f"{F} {var}: frame does not reproduce Relion's aligned map "
                                     f"(CC {cc:.4f} < {min_align_cc})")
            s0 = group_score(coefs[0], grid, R0, t0, F_els)
            R, t, info = refine_frame(coefs[0], grid, R0, t0, F_els, **search_kw)
            cands[var] = (R0, t0, R, t, info, s0, cc)
        best = max(cands, key=lambda v: cands[v][4]["score"])
        for var, (R0, t0, R, t, info, s0, cc) in cands.items():
            for stage, (RR, tt, sc) in (("start", (R0, t0, s0)), ("searched", (R, t, info["score"]))):
                frames.append(dict(group=F, variant=var, stage=stage, chosen=(var == best), score=sc,
                                   align_check_cc=cc, rot_deg=info["rot_deg"] if stage == "searched" else 0.0,
                                   shift_A=info["shift_px"] * apix_w if stage == "searched" else 0.0,
                                   axis_z=RR[0, 0], axis_y=RR[0, 1], axis_x=RR[0, 2],
                                   centre_z_A=-tt[0] * apix_w, centre_y_A=-tt[1] * apix_w,
                                   centre_x_A=-tt[2] * apix_w))
        R0, t0, R, t, info, s0, cc = cands[best]
        log(f"{F}: {best} frame, group score {s0:.3f} -> {info['score']:.3f} "
            f"(rot {info['rot_deg']:.1f} deg, shift {info['shift_px'] * apix_w:.1f} A)")
        obs_start = scored_statistics(coefs, grid, R0, t0, scored, stat_kw)
        obs = scored_statistics(coefs, grid, R, t, scored, stat_kw, return_profiles=True)
        for sg in scored:
            o = obs[sg.name]
            profiles[(F, sg.name)] = o["profiles"]
            chosen[(F, sg.name)] = dict(R=o["R"], t=t / scale, variant=best, embedding=o["embedding"],
                                        score=o["stats"]["A:group"])

        res = run_nulls(coefs, grid, Qs, R0, t0, F_els, scored,
                        search=search_kw if (null == "matched" and search != "none") else None,
                        stats=stat_kw, procs=procs)
        conv = None
        if null == "matched" and search != "none":
            conv = np.array([frame_distance(R, Rn, F_els, principal) < conv_deg for _, Rn, _ in res])
        for i, (st, Rn, tn) in enumerate(res):
            for G, d in st.items():
                null_rows.append(dict(frame_group=F, group=G, i=i,
                                      converged=bool(conv[i]) if conv is not None else False,
                                      embedding=d["embedding"], axis_z=d["R"][0, 0], axis_y=d["R"][0, 1],
                                      axis_x=d["R"][0, 2], shift_A=float(np.linalg.norm(tn - t0)) * apix_w,
                                      **d["stats"]))
        for sg in scored:
            G = sg.name
            common = dict(frame_group=F, group=G, embedded=sg.embedded, variant=best, null=null)
            nstats = [st[G]["stats"] for st, _, _ in res]
            rows = statistic_rows(obs[G]["stats"], nstats, conv, frame="searched",
                                  embedding=obs[G]["embedding"], **common)
            if null == "unrefined":
                rows += statistic_rows(obs_start[G]["stats"], nstats, None, frame="start",
                                       embedding=obs_start[G]["embedding"], **common)
            ncommon = dict(common, embedding=obs[G]["embedding"])
            axes += axis_rows(obs[G]["stats"], nstats, sg.elements, sg.classes, obs[G]["R"], conv,
                              frame="searched", **ncommon)
            if null == "unrefined":
                axes += axis_rows(obs_start[G]["stats"], nstats, sg.elements, sg.classes, obs_start[G]["R"],
                                  None, frame="start", **dict(common, embedding=obs_start[G]["embedding"]))
            desc = {d["element"]: d for d in element_table(sg.elements, sg.classes)}
            for r in rows:
                if r["test"] != "E":
                    scores.append(r)
                    continue
                d = desc[r["n"]]
                RH = obs[G]["R"] if r["frame"] == "searched" else obs_start[G]["R"]
                a_in = RH.T @ np.array([d["frame_axis_z"], d["frame_axis_y"], d["frame_axis_x"]])
                elements.append({k: v for k, v in r.items() if k not in ("test", "kind", "stat", "n")}
                                | dict(element=r["n"], cls=d["cls"], angle=d["angle"],
                                       frame_axis_z=d["frame_axis_z"], frame_axis_y=d["frame_axis_y"],
                                       frame_axis_x=d["frame_axis_x"],
                                       axis_z=a_in[0], axis_y=a_in[1], axis_x=a_in[2]))
            a = [r for r in scores if r["group"] == G and r["frame_group"] == F and r["frame"] == "searched"
                 and r["stat"] == "group"]
            log(f"{G}{'' if G == F else f' in the {F} frame'}: test A group {a[-1]['score']:.3f}, "
                f"z {a[-1]['z']:+.1f} (p {a[-1]['p']:.3f}"
                + (f", {int(conv.sum())} converged null frames excluded" if conv is not None else "") + ")")
    return dict(frames=frames, scores=scores, elements=elements, axes=axes, nulls=null_rows,
                profiles=profiles, chosen=chosen, apix_working=apix_w)
