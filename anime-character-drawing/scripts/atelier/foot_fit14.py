"""Fair the stocking without changing its approved length or forefoot breadth, in 2 mm drawing units."""
import numpy as np


# Fixed v012 sagittal ruler. A sliced contour and a whole pair of legs
# must produce the same positions without relying on the vertex order.
_HEEL = 31.54957
_LENGTH = 86.546258


def _fade(value, start, end):
    t = np.clip((value - start) / (end - start), 0., 1.)
    return t**3 * (10. + t * (6.*t - 15.))


def reshape(points):
    """Return fresh standing coordinates; preserve the ankle seam and sole."""
    out = np.array(points, dtype=float, copy=True)
    x, y, z = np.moveaxis(out, -1, 0)
    u = np.abs(x)
    s = (_HEEL - y) / _LENGTH

    # A lean tendon opens into the heel, then tapers at the medial arch.
    # Ease across the ball and roll the outside ray back into the tip.
    # No change in X at the approved 70% section on either edge; leave
    # all the plantar contact vertices at their original XYZ coordinates.
    inner = _fade(u, 18., 4.)
    outer = _fade(u, 20., 34.)
    rear = np.exp(-((s-.21)/.135)**2)
    hollow = np.exp(-((s-.419)/.106)**2)
    fore = _fade(s,.62,.52)
    ankle = (.91*inner-1.49*outer)*rear
    arch = (.94*inner-.38*outer)*hollow
    # Ease into the ball, then taper from it. Narrow the two tip edges
    # separately: the first ray is longer, the fifth turns back earlier.
    sweep = (.53*inner-.35*outer) * np.exp(-((s-.566)/.067)**2)
    crown = (1.38*inner-1.65*outer)*_fade(s,.713,.912)
    spread = (ankle+arch+sweep)*fore + crown
    gate = _fade(z,52.,25.) * _fade(z,2.65,5.2)
    out[...,0] += np.sign(x) * spread * gate
    # A shallow toe pad under a single continuous fabric envelope.
    # Round the medial corner, preserve the longest point and four
    # original roll supports (the last at height 2.37).
    toe = _fade(s,.79,.94)*_fade(z,2.65,5.8)
    tip = -.1 + .88*np.exp(-((u-6.9)/2.18)**2) - .37*np.exp(-((u-14.)/2.5)**2)
    out[...,1] += toe*tip*_fade(s,1.,.984)
    # The instep is higher on the medial side. Let the crest travel
    # diagonally towards the first ray; taper the lateral upper plane.
    # The load-bearing underside, ankle and all sagittal stations are fixed.
    cross = np.abs(out[...,0])
    peak = 17.6-9.*(s-.43)
    vault = np.exp(-((cross-peak)/8.5)**2-((s-.57)/.132)**2)
    outside = _fade(cross,20.,36.)*np.exp(-((s-.666)/.181)**2)
    roof = _fade(z,4.,12.)*_fade(z,46.,31.)*_fade(s,.375,.50)*_fade(s,.93,.78)
    out[...,2] += (.82*vault-.95*outside)*roof
    return _soften(out)


def _bell(v, centre, width):
    return np.exp(-((v-centre)/width)**2)


def _soften(points):
    """Post-map for foot_fit14.reshape(ruler14.calves(curves)); symmetric stations."""
    p=np.array(points,float,copy=True)
    x,y,z=np.moveaxis(p,-1,0)
    u=np.abs(x)
    s=(_HEEL-y)/_LENGTH
    # Let the inside edge travel from the ball towards the higher ankle.
    # The lateral edge turns a little earlier. Preserve both ends of the tape.
    medial=_fade(u,22.5,7.3)
    lateral=_fade(u,19.,29.)
    lean=(1.58*_fade(z,16.,22.)+2.03*_fade(z,19.,30.)+.65*_fade(z,30.,45.))*_fade(z,69.,42.)
    heel=_bell(s,.19,.198)
    rear=heel*(1.44*_bell(z,23.9,6.4)+.87*_bell(z,45.7,9.8))
    sweep=1.95*_bell(s,.520,.105)*_bell(z,18.4,6.5)*_fade(z,6.,14.)
    sweep+=.30*_bell(s,.434,.118)*_bell(z,20.,4.3)
    inner=lean*heel
    outer=sweep-rear
    gain=_fade(s,.018,.092)*_fade(s,.669,.59)*_fade(z,6.,10.)*_fade(z,71.,59.)
    dx=(medial*inner+lateral*outer)*gain
    # A moving parabola in the horizontal section, not a constant taper.
    # Smooth minimum pulls only the recessed part of the medial boundary.
    a=1.33+8.85*(1.-np.exp(-np.maximum(z-8.,0.)**2/184.))
    m=.614-.405*_fade(z,16.,34.)
    target=a+(21.+34.*(1.-_bell(z,24.,6.)))*(s-m)**2
    shape=.706*_fade(u,17.8,10.5)*_fade(s,.09,.2)*_fade(s,.66,.57)*_fade(z,12.,19.)*_fade(z,35.,28.)
    offset=target-u-dx
    dx+=.5*shape*(offset-np.hypot(offset,.4))
    # Full first ray, then a smaller second; ease the little scallops
    # as one stocking, keeping both the longest station and sole supports.
    tread=_fade(s,.765,.917)*_fade(z,2.65,6.3)
    lift=_fade(z,3.6,8.3)*_fade(s,.748,.923)
    roll=(.98*_bell(u,9.,5.)+.1*_bell(u,14.4,2.)-.55*_bell(u,24.,7.2))
    dx+=tread*(-.36*_bell(u,8.,5.5)+.33*_bell(u,14.,4.5)+.16*_bell(u,22.,4.2))
    dy=-.75*_bell(u,8.05,1.5)*_fade(u,9.75,8.2)
    dy+=.78*_bell(u,13.7,3.1)*_fade(u,10.58,12.3)
    dy+=.42*_fade(u,10.7,15.2)*_bell(u,14.2,2.8)
    dy-=_fade(u,10.7,13.45)*(.18*_bell(u,17.,1.15)+.31*_bell(u,22.,1.4)+.27*_bell(u,26.4,1.2))
    dome=1.22*_bell(s,.458,.047)-.75*_bell(s,.55,.065)
    roof=dome*_fade(z,13.,22.)*_fade(z,47.,39.)*_fade(s,.66,.57)
    x+=np.sign(x)*dx
    y+=tread*dy
    rise=.80*_bell(u,7.6,6.8)*_bell(s,.57,.12)*_bell(z,17.,8.)*_fade(z,5.,11.)
    pad=.48*_fade(u,20.,29.)*_bell(s,.686,.17)*_bell(z,6.8,4.8)*_fade(z,2.65,6.8)
    z+=(lift*roll+roof+rise+pad)*_fade(s,.14,.32)*_fade(z,50.,43.)
    return p

def wash(rgb, points, normals):
    """Low-contrast, asymmetric hosiery light. Keep the original toe design."""
    x = np.abs(points[:,0])
    y, z = points[:,1:].T
    s = (_HEEL-y)/_LENGTH
    nx = np.sign(points[:,0])*normals[:,0]
    top = _fade(normals[:,2], -.06, .61)*_fade(z,3.,10.)
    window = _fade(s,.36,.56)*_fade(s,.92,.72)*_fade(z,46.,28.)
    # Diffuse skylight follows the same travelling crest as the geometry.
    axis = x-(17.6-9.*(s-.43))
    glint = np.exp(-(axis/5.3)**2-((s-.58)/.23)**2)
    cool = _fade(x,16.,34.)*(.28+.72*_fade(nx,.04,.84))
    drop = (.16*cool + .078*np.exp(-((axis-7.)/3.8)**2))*top*window
    tone = np.array([178.,164.,191.],dtype='f')/255.
    value = rgb - np.maximum(rgb-tone,0.)*drop[:,None]
    value += (1.-value)*(.39*window*top*glint)[:,None]
    # One veil across all five rays: the fabric bridges a valley instead
    # of tracing five dark nail-shaped ridges at the tips.
    veil = _fade(s,.765,.957)*_fade(z,1.,5.5)*_fade(z,17.,10.)
    rose = np.array([249.,232.,236.])/255.
    return value + (rose-value)*(.34*veil)[:,None]
