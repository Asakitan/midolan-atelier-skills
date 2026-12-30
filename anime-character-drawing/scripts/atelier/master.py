"""Shared head construction in drawing units. X right, Y down, Z toward the viewer.

Only the neutral surface is built. All poses are rigid transformations of that
surface; there is no view-dependent width or a second 'far eye' scale.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

DRAW = Path(__file__).resolve().parents[1]
sys.path.append(str(DRAW))
from ring import Band, iris_basis, unit


@dataclass(frozen=True)
class Scale:
    distance: float = 176.
    radius: float = 205.
    eye_y: float = 75.
    sheet_distance: float = 57.
    sheet_eye_z: float = 688.
    sheet_origin_y: float = 1.
    iris_radius: float = 36.
    eye_radius: float = 57.5
    chord_z: float = 142.5

    rest_ratio: float = .63
    reflection: float = .49

    @property
    def rest_angle(self):
        # Side/front width of the same chord: tan(beta). In the illustration
        # the ocular surface turns away from the centre of the face.
        return np.arctan(self.rest_ratio)

    def rest_axis(self, side):
        return np.array([side*np.sin(self.rest_angle),0.,np.cos(self.rest_angle)])

    @property
    def arm(self):
        # The chord plane cuts a true sphere; this is not an offset decal.
        return np.sqrt(self.eye_radius**2-self.iris_radius**2)

    @property
    def k(self):
        return self.sheet_distance / self.distance

    def band(self, yaw=0., pitch=0., roll=0.):
        return Band(self.radius, self.eye_y, yaw, pitch, roll)

    def sheet(self, xyz):
        x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
        return np.stack((x*self.k, self.sheet_origin_y-z*self.k,
                         self.sheet_eye_z-(y-self.eye_y)*self.k), -1)

    def local(self, sheet):
        x, back, up = np.moveaxis(np.asarray(sheet), -1, 0)
        return np.stack((x/self.k, self.eye_y+(self.sheet_eye_z-up)/self.k,
                         (self.sheet_origin_y-back)/self.k), -1)

    def centre(self, side):
        # Bind the *measured chord* in rest; only its pigment follows
        # the curved front. Changing the viewing angle never moves C.
        center=np.array([side*self.distance*.5,self.eye_y,self.chord_z])
        return center - self.arm*self.rest_axis(side)

    def gaze(self, side, matrix, *, target=None, shift=None, ahead=False):
        """Exact flat study: C, P and N live in the requested view frame.

        Forward, parallel drawing axes use the pupil landmarks as the neutral
        datum. The alternative mounted study below has actual globe centres.
        """
        if sum([target is not None, shift is not None, ahead]) > 1:
            raise ValueError('Choose one gaze convention')
        c = matrix @ [side*self.distance*.5,self.eye_y,self.chord_z-self.arm]
        n = np.array([0., 0., 1.])
        if ahead:
            n = matrix[:, 2]
        elif target is not None:
            n = unit(np.asarray(target, float) - c)
        p = c + self.arm*n
        if shift is not None:
            p += [*shift, 0.]
        return (c, p, n, *iris_basis(n, matrix[:, 1]))

    def mounted(self, side, matrix, *, rest=False, target=None):
        """Turn both painted surfaces in the same head-space convention.

        Rest is the character sheet, not a physically divergent fixation.
        For a target, derive the incident ray from each actual pivot. Rotate
        the painted meridian with the resulting common visual motion.
        """
        n = self.rest_axis(side)
        u,v = iris_basis(n,[0.,1.,0.])
        turn = np.eye(3)
        if not rest:
            c = matrix@self.centre(side)
            aim = np.array([0.,0.,1.]) if target is None else unit(np.array(target)-c)
            ray = matrix.T@aim
            # A target behind the head is not a reason to roll the eyes back.
            # Fade the requested *motion*, not the measured iris size.
            strength = ease(ray[2],-.05,.42)
            yaw,pitch=np.arctan2(ray[:2],max(ray[2],1.e-6))
            yaw,pitch = np.clip([yaw,pitch],np.radians([-18.,-11.]),
                                np.radians([18.,11.]))*strength
            turn = frame(self.band(np.degrees(yaw),np.degrees(pitch)))
        c = matrix@self.centre(side)
        n,u,v = np.stack([n,u,v])@turn.T@matrix.T
        return c,c+self.arm*n,n,u,v

    def painted(self, side, matrix, *, rest=False, follow=False, **kwargs):
        if rest or follow:
            return self.mounted(side,matrix,rest=rest,target=kwargs.get('target'))
        return self.gaze(side,matrix,**kwargs)

    def pigment(self, side, points):
        """Lift planar pen coordinates onto the 3-D cornea. Invert the
        atlas parallax correction on its front branch; the rim is fixed.
        Coordinates are expressed in the eye's own right/down/front frame.
        """
        u,v=np.asarray(points).T
        r=self.iris_radius
        g=side*self.reflection*self.rest_ratio
        a=r*u+g*self.arm
        h=(a*g+np.sqrt(np.maximum(0.,(1.+g*g)*(self.eye_radius**2-(r*v)**2)-a*a)))/(1.+g*g)
        h=np.maximum(self.arm,h)
        return np.column_stack([a-g*h,r*v,h])


M = Scale()
BROW = [(43,-103),(65,-108),(92,-109),(115,-106),(132,-100)]
FRECKLES = ((139,27),(127,32))


def frame(band):
    # Three independent unit vectors, using exactly Band's convention.
    return np.stack([band.latitude(np.pi/2, 0)/band.radius,
                     band.latitude(0, band.radius)/band.radius, band.forward], axis=1)


def ease(x, a=0., b=1.):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def spline(control, n=32):
    """Interpolating Hermite chain, keeping the end knots."""
    p = np.asarray(control, float)
    if len(p) == 2:
        return np.linspace(*p, n)
    tangents = np.gradient(p, axis=0)
    t = np.linspace(0., len(p)-1, n)
    i = np.minimum(t.astype(int), len(p)-2)
    t = (t-i)[:, None]
    return (p[i]+(p[i+1]-p[i])*ease(t) + t*(1-t)*((1-t)*tangents[i]-t*tangents[i+1]))


def ellipse(x, y, a, b, n=72, tilt=0.):
    theta = np.linspace(0., np.pi*2, n+1)
    u, v = np.cos(theta)*a, np.sin(theta)*b
    co, si = np.cos(tilt), np.sin(tilt)
    return np.column_stack((x+co*u-si*v, y+si*u+co*v))


# The vermilion cap and the end of the white lash overhang the eye
# opening. Closing the opening at the lash tip creates a pointed wedge.
OPEN_IN, OPEN_OUT = 45.5, 146.75
# Move only the temporal part of the opening, not the pupil or red bead.
WING_RUN = 5.5
TIP_X, TIP_Y, TIP_RX, TIP_RY, TIP_TILT = 145.5, -15.3, 4.25, 3.45, .24
LASH_IN, LASH_OUT = 40., TIP_X+TIP_RX
# x (inside to outside), lower and upper edges of the white ribbon.
RIBBON = np.array([
    [45.,-19.6,-29.4], [51.,-20.35,-31.35], [61.,-22.3,-33.8],
    [75.,-24.15,-35.65], [85.,-24.55,-36.], [96.,-23.95,-35.65],
    [108.,-22.05,-34.1], [119.,-19.25,-30.7], [130.,-15.95,-26.75],
    [139.,-13.36,-22.25], [TIP_X,TIP_Y+TIP_RY,TIP_Y-TIP_RY],
])


def ribbon(x):
    """Rounded scarlet nose, a smooth silver arc and a soft, downturned tip."""
    x=np.asarray(x)
    low,high=np.moveaxis(interpolate(x,RIBBON,_RIBBON_DY),-1,0)
    for cx,cy,rx,ry,mask in ((45.,-24.5,5.,4.9,x<45.),
                             (TIP_X,TIP_Y+TIP_TILT*(x-TIP_X),TIP_RX,TIP_RY,x>TIP_X)):
        d=ry*np.sqrt(np.maximum(0.,1.-((x-cx)/rx)**2))
        low=np.where(mask,cy+d,low)
        high=np.where(mask,cy-d,high)
    return low,high


def blade(t):
    x=LASH_IN+(LASH_OUT-LASH_IN)*np.asarray(t)
    low,high=ribbon(x)
    # Preserve the single white accent above the iris. It does not extend
    # from the corner, and is not a row of crossing needle-like eyelashes.
    d=np.sqrt(((x-92.)/7.7)**2+.0025)-.05
    return x,low,high-19.8*np.maximum(0.,1.-d)**1.16


def lids(t):
    """Upper and lower waterlines sharing a tangent at each rounded end."""
    t=np.asarray(t)
    x=OPEN_IN+(OPEN_OUT-OPEN_IN)*t
    line,crease=ribbon(x)
    # A smooth reparameterization begins beyond the iris centre, with
    # unit derivative at both ends. Keep the inner arc in rest coordinates.
    u=np.clip((x-OPEN_IN-WING_RUN*ease(x,96.,OPEN_OUT))/(OPEN_OUT-OPEN_IN-WING_RUN),0.,1.)
    def end(q,run):
        return 1.-np.sqrt(np.maximum(0.,1.-np.clip(1.-q/run,0.,1.)**2))
    inner,outer=6.2,9.35
    corner=inner*end(u,.076)+outer*end(1.-u,.149)
    upper=line-1.4+corner
    ends=ribbon(np.array([OPEN_IN,OPEN_OUT]))[0]-1.4+[inner,outer]
    # Do not pull the lower line down with the corner. Round only its
    # outer third and preserve the old contact beneath the iris.
    seat=-7.48
    lower=ends[0]*(1.-u)+seat*u+(47.9-.18*u)*np.sqrt(4.*u*(1.-u))
    lower+=(ends[1]-seat)*ease(u,.67,1.)
    # Approved profile: carry the low arc all the way past the lower
    # cheek mark. No second upward pull or compensating eye scale.
    return x,upper,lower,crease


def canthus(x,y):
    """Rest depth of the two canthi, after sampling the eye-height band.
    The nasal lid continues *behind* the bridge, never on its silhouette.
    The outer lid wraps around the temple. The displacement is zero below
    the cheek and on the centreline. No screen-coordinate scaling is used.
    """
    x = np.abs(x)
    inner = 16.4*ease(x,2.,40.)*ease(x,130.,32.)
    arch = 6.6*ease(x,38.,89.)*ease(x,148.,119.)*ease(y,86.,56.)
    outer = 13.5*ease(x,106.,147.)*ease(x,183.,153.)
    return ((inner+outer)*ease(y,114.,86.)+arch)*ease(y,2.,37.)

def orbital(band,samples):
    q=M.band().project(samples)
    q[...,2]-=canthus(q[...,0],q[...,1])
    return q @ frame(band).T


def eyes(band, side, t):
    x, *heights = lids(t)
    return tuple(orbital(band,np.stack([side*x, v], -1)) for v in heights)

# Measured with the pupil as the depth datum, not as a height-dependent
# radius. A small corner at the closed lips replaces the recessed notch.
RIDGE = np.array([
    [-27.,208.], [5.,207.], [37.,203.], [55.,199.], [70.,196.],
    [78.,196.], [87.,199.], [96.,206.], [106.,217.2], [112.,223.1],
    [115.,224.], [118.,223.6], [124.,221.2], [139.,215.3], [154.,210.],
    [159.,208.1], [162.,206.1], [165.,203.0], [168.,201.7], [171.,200.3],
    [180.,195.6], [192.,187.], [203.,178.3], [210.,172.8],
    [216.,167.6], [219.,164.], [220.,161.4], [221.,157.5],
])

# y, half width, forward, back. The chin is outside the eye sphere.
PROFILE = np.asarray([
    (-234,2,  9,   4), (-232,35, 40, -27), (-222,75, 88,-73),
    (-201,114,129,-121), (-167,157,170,-163), (-117,190,196,-195),
    (-62,200,208,-212), (-27,199,209,-215), (5,196,204,-211),
    (37,192,201,-202), (61,187,195,-195), (75,183,191,-185),
    (91,176,186,-171), (112,167.5,184,-149), (127,158,187,-123),
    (139,149,189,-96), (152,137,191,-61), (165,121,189,-23),
    (178,101,185,11), (191,79,179,43), (203,54,174,74),
    (210,39,171,98), (216,26,166,122), (219,17,163,136),
    (220,12.7,161,142), (221,5.4,157.5,151)
], float)


def _slopes(knots):
    x, p = knots[:, 0], knots[:, 1:]
    h = np.diff(x)[:, None]
    sec = np.diff(p, axis=0)/h
    deriv = np.zeros_like(p)
    deriv[0], deriv[-1] = sec[0], sec[-1]
    a, b = sec[:-1], sec[1:]
    # Slope-limited cubic interpolation: no spurious ripples at the jaw.
    den = (h[:-1]+2*h[1:])*b + (2*h[:-1]+h[1:])*a
    np.divide(3*(h[:-1]+h[1:])*a*b, den, out=deriv[1:-1], where=a*b>0)
    return deriv


_DY = _slopes(PROFILE)
_RIDGE_DY = _slopes(RIDGE)
_RIBBON_DY = _slopes(RIBBON)
_RIBBON_DY[0] = 0.
_RIBBON_DY[-1] = [TIP_TILT,TIP_TILT]


def interpolate(y, knots, slopes):
    y = np.clip(y, knots[0, 0], knots[-1, 0])
    i = np.clip(np.searchsorted(knots[:, 0], y)-1, 0, len(knots)-2)
    h = knots[i+1, 0] - knots[i, 0]
    t = ((y - knots[i, 0])/h)[..., None]
    p = knots[i, 1:]
    return p+(knots[i+1, 1:]-p)*ease(t)+h[...,None]*t*(1.-t)*(
        (1.-t)*slopes[i]-t*slopes[i+1])


def section(y):
    return np.moveaxis(interpolate(y,PROFILE,_DY),-1,0)

def complexion(x, y):
    """Undecorated facial surface. Join the spherical belt to the soft planes."""
    x, y = np.broadcast_arrays(np.abs(x), y)
    w, f, b = section(y)
    weight = np.sqrt(np.maximum(0., 1.-(x/w)**2))
    front = (f+b+(f-b)*weight)*.5
    # Transition by height, not with a second side-to-side crease near the
    # orbit. At the temporal seam the depth correction vanishes continuously.
    orbit = ease(y,-124.,-27.)*ease(y,147.,102.)
    value = front + (w-f)*weight*orbit
    # Two supports: the nasal bridge and the softer plane of the lips.
    # Fix the sagittal silhouette independently of the shrinking jaw width;
    # the blend vanishes at the side seam and at the actual eye corners.
    target = interpolate(y,RIDGE,_RIDGE_DY)[...,0]
    datum = f + (w-f)*orbit
    flank = ease(y,97.,154.)
    broad = (1.-flank)*21.+flank*54.
    support = np.exp(-(x/broad)**2)
    support += (.31*ease(y,88.,110.)*ease(y,170.,143.))*(
                np.exp(-(x/39.)**2)-support)
    value += weight*(target-datum)*support*ease(y,-27.,20.)
    value -= canthus(x,y)
    # Roll the lip gently across the midline so a tiny closed mouth
    # still has a readable line in an exactly orthographic side view.
    value -= weight*9.0*np.exp(-((y-165)/9.)**2)*(
        np.exp(-(x/29.)**2)-np.exp(-(x/8.)**2))
    value += weight*3.3*np.exp(-((x-94)/51.)**2-((y-126)/16.)**2)
    return value


def contour(levels, theta):
    """Latitudinal section; theta=0 faces the camera in neutral."""
    y, t = np.broadcast_arrays(levels, theta)
    w, f, b = section(y)
    x = w*np.sin(t)
    c = np.cos(t)
    z = np.where(c>=0., complexion(x,y), (b+f+c*(f-b))*.5)
    return np.stack([x,y,z], -1)


def silhouette(band):
    """Tangent runs of horizontal sections for the lifted/tilted portrait."""
    y = np.linspace(-234, 221, 240)
    t = np.linspace(-np.pi, np.pi, 420, endpoint=False)
    rings = contour(y[:, None], t)
    mat = frame(band)
    # Find the silhouette in unrolled view, then apply roll to the whole path.
    flat = frame(M.band(band.yaw, band.pitch))
    ext = rings @ flat[0]
    index = np.arange(len(y))
    left = rings[index, np.argmin(ext,axis=1)]
    right = rings[index, np.argmax(ext,axis=1)]
    return np.vstack((left, right[::-1], left[:1])) @ mat.T
