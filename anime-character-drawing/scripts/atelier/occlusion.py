"""Depth-tested plate boundaries. Only visibility is sampled; pens stay vector."""
import cv2
import numpy as np

from master import contour
from form import _raster


def depth(rings, *, at=(-360.,-384.), scale=3., shape=(2120,2160)):
    """Orthographic depth of a closed sweep in the same units as the drawing."""
    rows, cols, _ = rings.shape
    ids = np.arange(rows*cols, dtype=np.int32).reshape(rows,cols)
    a, b = ids[:-1].ravel(), np.roll(ids[:-1],-1,axis=1).ravel()
    tri = np.vstack((np.stack([a,b,b+cols],-1), np.stack([a,b+cols,a+cols],-1)))
    x,y,z = rings.reshape(-1,3).T
    buf = np.full(shape, -1.e6, np.float32)
    face = np.empty(shape, np.int32)
    coord = np.empty(shape, np.float32)
    # Barycentric attributes are not needed here.
    _raster(tri,(x-at[0])*scale,(y-at[1])*scale,z,buf,face,coord,coord)
    return buf


def boundary(binary, origin, density):
    paths,_ = cv2.findContours(binary.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for path in paths:
        if cv2.contourArea(path)<density*density*6:
            continue
        q = cv2.approxPolyDP(path,.55*density,True)[:,0,:]/density + origin + .5/density
        for _ in range(2):
            q = (.18*np.roll(q,1,axis=0)+.64*q+.18*np.roll(q,-1,axis=0))
        out.append(np.vstack([q,q[:1]]))
    return out


def crown(front, matrix):
    # Compare skull and hair in one view, rather than bringing the entire shell
    # above the face. Only the overlap needs an additional occluding patch.
    start = (-260.,-307.)
    k = 4.
    dims = (1820,2080)
    grid = contour(np.linspace(-234,221,121)[:,None],
                   np.linspace(-np.pi,np.pi,208,endpoint=False)) @ matrix.T
    face = depth(grid,at=start,scale=k,shape=dims)
    cap = depth(front,at=start,scale=k,shape=dims)
    overlap = (cap>face)&(face>-1.e5)
    return boundary(cv2.dilate(overlap.astype('uint8'),np.ones((7,7),np.uint8)), start, k)


def visible_strips(patch, curves):
    """The far cross-sections of a bent horn must not show through the front."""
    offset = patch[...,:2].min((0,1))-3
    size = (patch[...,:2].max((0,1))-offset+3)*3.
    field = depth(patch,at=offset,scale=3.,shape=tuple(np.ceil(size[::-1]).astype(int)))
    for q in curves:
        x,y = np.clip((q[:,:2]-offset)*3,0,size-1).astype(int).T
        visible = q[:,2]>field[y,x]-3.
        yield [q[run,:2] for run in np.split(np.arange(len(q)),np.nonzero(np.diff(visible))[0]+1)
               if len(run)>1 and visible[run[0]]]
