"""Rigid camera and common gaze blocks. No screen deformation or character data."""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from .camera import rotation
from .eyes import iris_frame
from .inverse import camera, observation_residual


def register_block(model, view, initial, *, controls=None, horizontal=None, spread=None):
    """Fit one view with a fixed shape and optional quantized eye command.

    'controls' selects registration landmarks and drops ALL traces. Omitting
    the list consumes the whole drawing, only allowed on enrolled artwork.
    Use six camera variables; zero bounds mean locked. Horizontal stops are
    angles in degrees. Return the snapped solution after a new camera solve.
    """
    row = deepcopy(view)
    if controls is not None:
        if not controls or not set(controls) <= row['marks'].keys():
            raise ValueError('Supply actual visible controls')
        row['marks'] = {key: row['marks'][key] for key in controls}
        row['traces'] = {}
    elif row['role'] != 'fit':
        raise ValueError('An independent view requires explicit camera controls')
    prior, lim, initial = np.asarray([row['pose'],row['bounds'],initial],float)
    if (prior.shape != (6,) or not np.isfinite([prior,lim,initial]).all()
            or min(lim)<0 or prior[2]<=lim[2]):
        raise ValueError('Use finite orthographic pose, bounds and positive scale')
    free = lim>0
    x0 = np.clip((initial-prior)[free]/lim[free],-1.,1.)
    def pose(u):
        q = prior.copy()
        q[free] += lim[free]*u
        return q
    def residual(x):
        return np.r_[observation_residual(row,model,pose(x)),x]
    def fit(fun,start):
        result=least_squares(fun,start,bounds=(-1.,1.),ftol=1.e-6)
        if not result.success:
            raise ValueError('Registration failed: '+result.message)
        return result.x
    angles = {}
    if horizontal is not None:
        knots = np.asarray(horizontal,float)
        if (knots.ndim!=1 or not knots.size or not np.isfinite(knots).all() or
                np.any(np.diff(knots)<=0) or not (knots[0]<0<knots[-1])
                or not np.isfinite(float(spread)) or spread<=0 or row.get('closed')):
            raise ValueError('Use ordered left and right stops, positive spread and open eyes')
        extent = abs(knots).max()
        def both(x):
            row['look_deg'] = [x[-1]*extent,0.]
            return np.r_[residual(x[:-1]),x[-1]*extent/spread]
        seed = np.clip(row.get('look_deg',[0.])[0]/extent,-1.,1.)
        joint = fit(both,np.r_[x0,seed])
        raw = joint[-1]*extent
        stop = float(knots[np.argmin(abs(knots-raw))])
        row['look_deg'] = [stop,0.]
        angles = dict(horizontal_deg=stop,continuous_deg=float(raw))
        x0 = joint[:-1]
    x = fit(residual,x0) if len(x0) else x0
    return dict(pose=pose(x).tolist(),limits=np.flatnonzero(free)[np.abs(x)>.9999].tolist(),
                used=list(row['marks']),arcs=list(row['traces']),**angles)


def align_iris_pitch(cam, chord, eyes, *, yaw_deg, pitches_deg, min_room,
                     centre_sigma, edge_sigma, pitch_sigma, prior_weight=1.):
    """Pitch of ONE parallel gaze for two colored caps on a fixed head.

    eyes: list of dicts with center (3D globe), axis (neutral ink normal),
    radius, iris (both physical), cross (observed reference XY) and
    rows (observed ink limits, n by 2 by 2). Chord-normalized dispersions;
    angular spread in degrees. This projects the *uncut* circle only.
    An eyelid, pen stroke or lock can still obscure it; always ray-test.
    """
    angles=np.asarray(pitches_deg,float)
    pars=np.asarray([yaw_deg,min_room,centre_sigma,edge_sigma,pitch_sigma,prior_weight])
    if (cam.distance is not None or not len(eyes) or angles.ndim!=1 or not len(angles)
            or not np.isfinite(angles).all() or not np.isfinite(pars).all() or min_room<0
            or min(centre_sigma,edge_sigma,pitch_sigma)<=0 or prior_weight<0):
        raise ValueError('Check chart, angular search and positive dispersions')
    candidates=[]
    A=chord.basis@np.diag([1.,-1.])@cam.R[:2]*(cam.scale/chord.span)
    for pitch in angles:
        action=iris_frame(rotation(yaw_deg,pitch)[:,2])
        pivots,errors,slack=[],[],[]
        for item in eyes:
            normal=action@np.asarray(item['axis'],float)
            r=item['iris']
            if not 0<r<item['radius'] or not np.isclose(np.linalg.norm(normal),1.):
                raise ValueError('Use circular caps and unit mounting axes')
            L=np.sqrt(item['radius']**2-r**2)
            q=chord.local(cam.project(item['center']+L*normal))
            pivots.extend(q-chord.local(item['cross']))
            if not len(item['rows']):
                continue
            rows=chord.local(item['rows'])
            if (rows.ndim!=3 or rows.shape[1:]!=(2,2) or
                    not np.isfinite(rows).all() or np.any(rows[:,0,0]>=rows[:,1,0]) or
                    np.max(abs(rows[:,0,1]-rows[:,1,1]))>.005):
                raise ValueError('Each visible chord must have two ordered, level endpoints')
            axes=A@iris_frame(normal)[:,:2]*r
            S=axes@axes.T
            if S[1,1]<=1.e-12 or np.linalg.det(S)<=1.e-15:
                raise ValueError('Near-edge-on cap: use visible rays, not an ellipse fit')
            t=rows[:,:,1].mean(1)-q[1]
            x=q[0]+S[0,1]*t/S[1,1]
            w=np.sqrt(np.linalg.det(S)/S[1,1]*np.maximum(0.,1.-t*t/S[1,1]))
            errors.extend((np.column_stack([x-w,x+w])-rows[:,:,0]).ravel())
            slack.extend(np.sqrt(S[1,1])-abs(t))
        if not slack:
            raise ValueError('No independent ink rows')
        if min(slack)<min_room:
            continue
        cost=(np.mean(np.square(pivots))/centre_sigma**2+
              np.mean(np.square(errors))/edge_sigma**2+prior_weight*(pitch/pitch_sigma)**2)
        if not np.isfinite(cost):
            raise ValueError('Check eye registration data')
        candidates.append(dict(cost=float(cost),pitch_deg=float(pitch),room=float(min(slack)),
                               centre_residual=list(map(float,pivots)),
                               estimated_edge_rms=float(np.sqrt(np.mean(np.square(errors))))))
    if not candidates:
        raise ValueError('No common direction covers the measured color rows')
    return dict(best=min(candidates,key=lambda c:c['cost']),feasible=len(candidates),
                tested=len(angles),min_room=min_room)


def ink_support(points, centre, axes, rim):
    """First-order signed residual for a visible iris inside a projected lid.

    The zero set follows the intersection of two 2D regions. The ellipse
    uses an implicit normal-distance approximation; this is NOT the metric
    signed distance to a 3D object. Requires a simple forward aperture.
    """
    from .traces import project
    p=np.asarray(points,float)
    q=np.asarray(centre,float)
    a=np.asarray(axes,float)
    loop=np.asarray(rim,float)
    if (p.ndim!=2 or p.shape[1]!=2 or q.shape!=(2,) or a.shape!=(2,2) or
            loop.ndim!=2 or loop.shape[1]!=2 or len(loop)<3 or
            not np.isfinite(a).all() or not np.isfinite(q).all() or
            not np.isfinite(loop).all() or np.linalg.cond(a)>1.e4):
        raise ValueError('Use a finite lid loop and a non-degenerate ellipse')
    delta=p-q
    normal=delta@np.linalg.inv(a@a.T)
    slope=np.linalg.norm(normal,axis=1)
    if np.any(slope<1.e-12):
        raise ValueError('An ink boundary cannot be fitted at the cap centre')
    disc=(np.sum(normal*delta,axis=1)-1.)/(2.*slope)
    if not np.array_equal(loop[0],loop[-1]):
        loop=np.vstack([loop,loop[0]])
    rays=loop[None]-p[:,None]
    z=rays[...,0]+1j*rays[...,1]
    winding=np.sum(np.angle(z[:,1:]*np.conj(z[:,:-1])),axis=1)
    distance=project(p,loop).distance_px
    lid=np.where(abs(winding)>np.pi,-distance,distance)
    return np.maximum(lid,disc)


def register_with_gaze(model, hints, *, camera_radii, gaze_radii, stiffness, support=None):
    """Fit a rigid camera and a parallel two-axis look, never the shape.

    Hints are intentionally sparse. Supply only observations allowed in this
    solve, not a full view with a list of fields to ignore. The caller sets
    mark/arc design spreads and positivity bounds in the observation units.
    An optional support(model, shot, camera) supplies extra residuals of
    constant length. Returns active bounds and local data rank without priors.
    """
    pose=np.asarray(hints['pose'],float)
    span=np.r_[camera_radii,gaze_radii].astype(float)
    if (pose.shape!=(6,) or span.shape!=(8,) or not np.isfinite(np.r_[pose,span,stiffness]).all()
            or np.min(span)<=0. or pose[2]<=span[2] or stiffness<=0. or
            hints.get('closed') or hints.get('look_deg') is not None):
        raise ValueError('Check positive spreads and an open, unposed orthographic chart')
    def residual(x):
        z=x*span
        shot=dict(hints,look_deg=z[6:].tolist())
        data=observation_residual(shot,model,pose+z[:6])
        if support is not None:
            data=np.r_[data,support(model,shot,camera(pose+z[:6]))]
        return np.r_[x*stiffness,data]
    fit=least_squares(residual,np.zeros(8),bounds=(-1.,1.),ftol=1.e-5,xtol=1.e-5)
    if not fit.success:
        raise ValueError('Check pose observability: '+fit.message)
    s=np.linalg.svd(fit.jac[8:],compute_uv=False)
    z=fit.x*span
    return dict(pose=(pose+z[:6]).tolist(),look_deg=z[6:].tolist(),
                input_marks=list(hints['marks']),arc_inputs=hints['traces'],
                standardized_singular_values=s.tolist(),
                rank=int(np.sum(s>s[0]*1.e-6)) if len(s) else 0,
                on_limit=np.flatnonzero(abs(fit.x)>.9999).tolist(),
                evaluations=fit.nfev,cost=float(2.*fit.cost))
