"""Fixed-camera comparisons of two registered silhouette masks."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def compare_masks(reference, candidate, *, ruler_px, valid=None):
    """Use pixel-centre distances. valid excludes unknown / occluded samples.

    Never re-centre or resize. Take the actual edges before applying valid;
    exclude a one-pixel band around masked areas to avoid artificial edges.
    """
    a,b = [np.asarray(m) for m in (reference,candidate)]
    if (a.ndim!=2 or a.shape != b.shape or a.dtype!=bool or b.dtype!=bool
            or not np.isfinite(ruler_px) or ruler_px <= 0):
        raise ValueError("Provide two same-size boolean masks and a positive fixed ruler in pixels")
    if valid is None:
        valid = np.ones_like(a)
    valid = np.asarray(valid)
    if valid.dtype!=bool or valid.shape != a.shape:
        raise ValueError("Invalid observation mask")
    stencil = np.ones((3,3), bool)
    interior = binary_erosion(valid, structure=stencil)
    edges = [(m & ~binary_erosion(m, structure=stencil)) & interior for m in (a,b)]
    if not all(np.any(m) for m in edges):
        raise ValueError("No comparable visible boundary in one or both masks")
    def directed(p,q):
        dist = distance_transform_edt(~q)
        sample = dist[p]
        i = int(sample.argmax())
        y,x = np.argwhere(p)[i]
        p95 = float(np.percentile(sample,95))
        return dict(count=len(sample), mean_px=float(sample.mean()), p95_px=p95,
                    p95_ratio=p95/ruler_px, peak_px=float(sample[i]), worst_xy=[int(x),int(y)])
    return dict(iou=float(np.sum(valid & a & b)/np.sum(valid & (a|b))),
                missing_px=int((valid & a & ~b).sum()), extra_px=int((valid & ~a & b).sum()),
                ruler_px=float(ruler_px), reference_to_candidate=directed(*edges),
                candidate_to_reference=directed(*edges[::-1]))
