"""Compare equal-size transparent RGBA silhouettes or binary grayscale masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from charfit.outline import compare_masks


def read(path, threshold):
    with Image.open(path) as image:
        if image.mode == 'RGBA':
            data = np.asarray(image.getchannel('A'))
            if data.min() == 255:
                raise ValueError(f"{path}: no transparency; provide an explicit grayscale mask")
        elif image.mode in ("1", "L"):
            data = np.asarray(image.convert("L"))
        else:
            raise ValueError(f"{path}: expected an alpha image or one-channel mask")
    return data >= threshold


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--valid", type=Path, help="White = observed; black = ignore")
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--ruler-px", type=float, required=True)
    parser.add_argument("--max-ratio", type=float, help="Maximum normalized P95, each direction")
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    if not 1 <= args.threshold <= 255 or (args.max_ratio is not None and
            (not np.isfinite(args.max_ratio) or args.max_ratio<0)):
        parser.error("Check threshold [1,255] and nonnegative ratio")
    try:
        r=compare_masks(read(args.reference,args.threshold), read(args.candidate,args.threshold),
                        ruler_px=args.ruler_px,valid=read(args.valid,128) if args.valid else None)
        r["threshold"]=args.threshold
        r["max_ratio"]=args.max_ratio
        p=max(r[k]["p95_ratio"] for k in ("candidate_to_reference","reference_to_candidate"))
        r["within_limit"]=None if args.max_ratio is None else bool(p<=args.max_ratio)
        with args.out.open('x',encoding='utf8') as f:
            json.dump(r,f,indent=2,allow_nan=False)
            f.write("\n")
    except (ValueError, OSError) as e:
        parser.error(str(e))
    print(f"IoU {r['iou']:.4f}, worst directional P95/ruler {p:.5f}")
    raise SystemExit(int(r["within_limit"] is False))
