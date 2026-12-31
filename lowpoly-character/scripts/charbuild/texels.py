"""NumPy diagnostics for one texture page, with per-corner (not welded) UVs.

Position units are arbitrary but consistent. Sizes are (width, height).
Normalized image UVs start at the upper left; Blender UVs at the lower left.
No object names, material IDs, camera model or stylistic cutoffs are assumed.
"""
import numpy as np

_EPS = 64 * np.finfo(float).eps


def _finite(a, label):
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f"{label} must be finite")
    return a


def _image_uv(uv, origin):
    uv = _finite(uv, "uv")
    if uv.shape[-1:] != (2,) or origin not in ("image", "blender"):
        raise ValueError("Expected (...,2) UVs; origin must be 'image' or 'blender'")
    if origin == "blender":
        return uv * [1., -1.] + [0., 1.]
    return uv


def _triangles(uv, size, origin):
    size = _finite(size, "size")
    if size.shape != (2,) or np.any(size <= 0) or np.any(size != np.floor(size)):
        raise ValueError("size must be (width, height) in positive whole pixels")
    q = _image_uv(uv, origin)
    if q.ndim != 3 or q.shape[1:] != (3, 2):
        raise ValueError("Expected (F,3,2) normalized corner UVs")
    return q * size, np.any((q < 0.) | (q > 1.), axis=(1, 2))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _edges(p):
    edges = np.roll(p, -1, axis=1) - p
    return edges[:, 0], -edges[:, 2], np.sum(edges * edges, axis=2).max(axis=1)


def _frame(xyz, count):
    """Orthonormal tangent basis and inverse local edge matrix per triangle."""
    p = _finite(xyz, "xyz")
    if p.shape != (count, 3, 3):
        raise ValueError("Expected matching (F,3,3) triangle positions")
    a, b, longest2 = _edges(p)
    n = np.cross(a, b)
    area2 = np.linalg.norm(n, axis=1)
    valid = area2 > _EPS * longest2
    length = np.where(valid, np.linalg.norm(a, axis=1), 1.)
    ex = a / length[:, None]
    ey = np.cross(n / np.where(valid, area2, 1.)[:, None], ex)
    basis = np.stack([ex, ey], axis=1)
    # The first edge is (length,0), the second (dot(ex,b),area2/length).
    inverse = np.zeros((count, 2, 2))
    inverse[:, 0, 0] = 1. / length
    inverse[:, 0, 1] = -np.sum(ex * b, axis=1) / np.where(valid, area2, 1.)
    inverse[:, 1, 1] = length / np.where(valid, area2, 1.)
    inverse[~valid] = 0.
    return area2, valid, basis, inverse


def triangle_metrics(xyz, uv, size, *, origin="image"):
    """Per-face area, signed image orientation and directional sampling rates.

    Use arrays (F,3,3) and (F,3,2) with identical face/corner ordering.
    Singular values are ordered low to high, in texels per position unit.
    Degenerate maps have NaN rates. Outside a single page is a separate flag.
    """
    q, outside = _triangles(uv, size, origin)
    area2, good, _, inverse = _frame(xyz, len(q))
    a, b, longest2 = _edges(q)
    signed = _cross(a, b)
    mapped = np.abs(signed) > _EPS * longest2
    ok = good & mapped
    j = np.stack([a, b], axis=2) @ inverse
    rates = np.full((len(q), 2), np.nan)
    rates[ok] = np.linalg.svd(j[ok], compute_uv=False)[:, ::-1]
    return {
        "area_u2": area2 * .5,
        "signed_area_texels": signed * .5,
        "geometry_degenerate": ~good,
        "uv_degenerate": ~mapped,
        "outside": outside,
        "min_altitude_texels": np.abs(signed) / np.sqrt(np.where(longest2 > 0., longest2, 1.)),
        "texels_per_u": np.sqrt(np.abs(signed) / np.where(ok, area2, np.nan)),
        "principal_texels_per_u": rates,
        "anisotropy": rates[:, 1] / rates[:, 0],
    }


def stroke_budget(xyz, uv, size, tangent, width, *, pressure=1., screen=None,
                  clip_w=None, bary=None, origin="image"):
    """Local full width of a surface stroke normal to its transformed tangent.

    Pass a 3-vector and width in position units, scalar pressure in [0,1],
    or one of each per face. Optional screen corners are in pixels. Supply
    positive perspective divisors and surface barycentrics for a local
    perspective derivative; otherwise the screen map is affine.
    """
    q, _ = _triangles(uv, size, origin)
    count = len(q)
    _, valid, basis, inverse = _frame(xyz, count)
    direction = np.broadcast_to(_finite(tangent, "tangent"), (count, 3))
    t = (basis @ direction[..., None])[..., 0]
    length = np.linalg.norm(t, axis=1)
    valid &= length > _EPS * np.linalg.norm(direction, axis=1)
    t = t / np.where(valid, length, 1.)[:, None]
    width = np.broadcast_to(_finite(width, "width"), (count,))
    pressure = np.broadcast_to(_finite(pressure, "pressure"), (count,))
    if np.any(width < 0.) or np.any((pressure < 0.) | (pressure > 1.)):
        raise ValueError("Use nonnegative full widths and pressure in [0,1]")

    def transverse(corners):
        a, b, largest = _edges(corners)
        j = np.stack([a, b], axis=2) @ inverse
        along = np.linalg.norm((j @ t[..., None])[..., 0], axis=1)
        # Area = transformed base times perpendicular height, even under shear.
        ok = valid & (np.abs(_cross(a, b)) > _EPS * largest) & (along > 0.)
        return width * pressure * np.abs(np.linalg.det(j)) / np.where(ok, along, np.nan)

    result = {"texels": transverse(q)}
    if screen is None:
        if clip_w is not None or bary is not None:
            raise ValueError("Perspective inputs require screen corners")
        return result
    s = _finite(screen, "screen")
    if s.shape != q.shape:
        raise ValueError("Expected (F,3,2) projected screen corners")
    if clip_w is not None:
        w = np.broadcast_to(_finite(clip_w, "clip_w"), (count, 3))
        bc = np.broadcast_to(_finite(1./3. if bary is None else bary, "bary"), w.shape)
        if np.any(w <= 0.) or np.any(bc < 0.) or not np.allclose(bc.sum(1), 1.):
            raise ValueError("Use positive clip_w and nonnegative unit-sum barycentrics")
        divisor = (bc * w).sum(1)[:, None, None]
        centre = ((bc * w)[..., None] * s).sum(1, keepdims=True) / divisor
        s = w[..., None] * (s - centre) / divisor
    elif bary is not None:
        raise ValueError("bary only applies with clip_w")
    result["pixels"] = transverse(s)
    return result


def overlap_pairs(uv, size, *, origin="image"):
    """Yield face-index pairs with overlapping interiors, including mirrored stacks.

    Single page, no wrapping. Skip degenerate triangles and boundary contact.
    Sweep on X, then reject candidates separated by any of the six edges.
    Runtime can be quadratic for densely stacked faces.
    """
    q, _ = _triangles(uv, size, origin)
    a, b, longest2 = _edges(q)
    det = _cross(a, b)
    ids = np.flatnonzero(np.abs(det) > _EPS * longest2)
    q[det < 0.] = q[det < 0., ::-1]
    lo, hi = q.min(axis=1), q.max(axis=1)
    ids = ids[np.argsort(lo[ids, 0])]
    end = np.searchsorted(lo[ids, 0], hi[ids, 0])
    tol = _EPS * np.max(np.asarray(size, dtype=float))

    def separated(left, right):
        edges = np.roll(left, -1, axis=1) - left
        offsets = right[:, None, :, :] - left[:, :, None, :]
        far = _cross(edges[:, :, None, :], offsets).max(axis=2)
        return (far <= tol * np.linalg.norm(edges, axis=2)).any(axis=1)

    for i, face in enumerate(ids):
        other = ids[i+1:end[i]]
        other = other[(lo[other, 1] < hi[face, 1]) & (hi[other, 1] > lo[face, 1])]
        if len(other):
            first, rest = q[face:face+1], q[other]
            apart = separated(first, rest) | separated(rest, first)
            for j in other[~apart]:
                yield int(min(face, j)), int(max(face, j))


def _rgb(image):
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) == 0:
        raise ValueError("Expected a nonempty RGB image (H,W,3), no alpha")
    return a


def _linear(a, encoding):
    if a.dtype.kind == "u":
        rgb = a.astype(float) / np.iinfo(a.dtype).max
    elif a.dtype.kind == "f":
        rgb = _finite(a, "RGB")
        if np.any((rgb < 0.) | (rgb > 1.)):
            raise ValueError("Floating point RGB must be in [0,1]")
    else:
        raise ValueError("Expected unsigned integer or normalized float RGB")
    if encoding == "linear":
        return rgb
    if encoding != "srgb":
        raise ValueError("encoding must be 'srgb' or 'linear'")
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def sample_rgb(image, uv, *, origin="image", encoding="srgb"):
    """Bilinear linear-light RGB at normalized UVs, edge clamp within one page."""
    a = _rgb(image)
    q = _image_uv(uv, origin)
    if np.any((q < 0.) | (q > 1.)):
        raise ValueError("Sample UV outside the unit page")
    extent = np.array([a.shape[1], a.shape[0]])
    p = np.clip(q * extent - .5, 0., extent - 1)
    left = np.floor(p).astype(int)
    right = np.minimum(left + 1, extent - 1)
    x0, y0 = np.moveaxis(left, -1, 0)
    x1, y1 = np.moveaxis(right, -1, 0)
    tx, ty = np.moveaxis(p - left, -1, 0)[..., None]

    def row(y):
        return (1.-tx)*_linear(a[y, x0], encoding) + tx*_linear(a[y, x1], encoding)
    return (1.-ty)*row(y0) + ty*row(y1)


def swatch(image, mask, *, encoding="srgb"):
    """Median linear RGB and relative-luminance quantiles in one explicit mask."""
    a = _rgb(image)
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != a.shape[:2] or not mask.any():
        raise ValueError("Expected a nonempty boolean (H,W) selection")
    rgb = _linear(a[mask], encoding)
    y = rgb @ np.array([.2126, .7152, .0722])
    return {"count": len(y), "median_linear_rgb": np.median(rgb, axis=0),
            "luminance_10_50_90": np.quantile(y, [.1, .5, .9])}
