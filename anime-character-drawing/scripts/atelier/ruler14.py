"""Orthographic sheet ruler. One standing unit = one design pixel = 2 mm.

No silhouette scale is inferred from the wrist hidden inside the cuff.
Draw in the accepted arm pose; register the yoke, calves and hem separately.
"""
import numpy as np

# Floor is 862. The first two columns are front and back; depths are the
# mean of the two opposing profiles. Sleeves are NOT measured as the waist.
SHEET = {'crown':819., 'chin':694., 'belt':583., 'lower':542.,
         'tip':359.5, 'hem_side':285., 'hem_low':252.5}
ROWS = np.array([[650.,106.,np.nan,np.nan], [622.,114.,np.nan,np.nan],
                 [559.,72.,np.nan,np.nan], [542.,74.,np.nan,np.nan],
                 [353.,205.,215.,186.], [317.,223.,234.,206.5],
                 [285.,235.,247.,219.5], [235.,36.,37.,39.],
                 [196.,37.,38.,38.], [76.,18.5,19.,21.5]])
# The front hem is measured between ink edges, not along the floor.
EDGE = np.array([[0,257],[12,254],[20,253],[32,254],[40,257],[48,258],
                 [60,258],[68,261],[76,265],[84,270],[96,272],
                 [104,275],[112,280],[118,285]],float)


def rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def bodice(points):
    """One monotone shared cage for shirt, pleats, buttons and six belt rows."""
    p = np.array(points,dtype=float,copy=True)
    x,y,z = np.moveaxis(p,-1,0)
    # Hold the sleeve seat fixed. Take the extra length from the black band,
    # not from the shoulder or either arm. Keep the front tucked into the belt.
    u = rise(z, 518., 577.)
    t = rise(z, 578., 615.)
    lift = (15.8-7.6*u)*(1.-t)
    waist = np.interp(z, [512.,529.,553.,563.,576.,584.,601.,615.],
                      [.878,.85,.897,.912,.949,.972,1.,1.])
    # Do not stretch a button into an ellipse. Let the side seam do more
    # of the work than the two centre-front columns.
    x *= 1.-(1.-waist)*(.45+.55*rise(np.abs(x),10.,35.))
    y += (-7.-y)*(.078-.023*u)*(1.-t)
    z += lift
    return p

# Uniform registration of the complete portrait, never a stretch of the face.
# Crown (825.20 -> 818.78), chin (683.30 -> 691.07), pupils (49 -> 44.1).
HEAD_SCALE = .90
PIVOT = np.array([0.,1.,761.])


def portrait(p):
    return PIVOT+HEAD_SCALE*(np.asarray(p)-PIVOT)


def inverse(p):
    return PIVOT+(np.asarray(p)-PIVOT)/HEAD_SCALE


def hair(p):
    # Do not pull the lower locks off the shoulders or shorten the back fall.
    p = np.asarray(p)
    return p+(portrait(p)-p)*rise(p[...,2:],664.,711.)


def legs(p):
    import foot_fit14
    return foot_fit14.reshape(calves(p))


# Rigid transport of the relaxed carriers. Avoid tracking a moving contact
# on the outer sleeve instead of its centreline. Matrices use standing XYZ.
ARM_ANGLES = np.array([[0.,0.,0.],[-13.,-.65,0.],[-5.3,-.21,0.]])


def links(fraction=1.):
    from arm_plan import JOINTS
    from motion_plan import rxyz
    rotations = np.array([rxyz(*angles) for angles in ARM_ANGLES*fraction])
    span = np.einsum('rij,rj->ri',rotations,np.diff(JOINTS,axis=0))
    q = np.vstack([JOINTS[0], JOINTS[0]+np.cumsum(span,axis=0)])
    return rotations,q


def carry(p, part):
    """Guide and cloth share transforms. The sleeve cap itself stays fixed."""
    from arm_plan import JOINTS
    p = np.asarray(p,dtype=float)
    r,q = links()
    flip = np.sign(p[...,0:1])
    u = p.copy()
    u[...,0] = np.abs(u[...,0])
    def rigid(i):
        return q[i]+(u-JOINTS[i])@r[i].T
    z = u[...,2:]
    if part=='Sleeves':
        upper = u+(rigid(0)-u)*rise(z,638.,583.)
        f = upper+(rigid(1)-upper)*rise(z,566.,490.)
    elif part=='Cuffs':
        f = rigid(1)
    elif part=='Hands':
        f = rigid(2)+(rigid(1)-rigid(2))*rise(z,428.,448.)
    else:
        raise ValueError(part)
    f[...,0] *= flip[...,0]
    return f



def calves(points):
    """Coplanar knee/ankle grips, fuller medial calf, quieter Achilles line."""
    p = np.array(points,dtype=float,copy=True)
    x,y,z = np.moveaxis(p,-1,0)
    band = rise(z,34.,73.)*rise(z,337.,242.)
    taper = np.exp(-((z-78.)/39.)**2)
    flare = np.exp(-((z-187.)/46.)**2)
    axis = np.interp(z,[32.,61.,95.,137.,193.,236.,305.],[19.4,20.,23.5,26.5,28.,28.,29.6])
    back = np.interp(z,[32.,76.,131.,180.,200.,235.,305.],[11.,14.8,17.4,17.,15.5,10.6,7.])
    u = np.abs(x)
    # Blend the radius, not the length of the tibia or the floor contact.
    inner = rise(u-axis,6.,-9.)
    dx = (.098+.092*taper+.018*flare)*(axis-u)
    dx += 2.12*taper-1.16*flare + .72*inner*np.exp(-((z-146.)/39.)**2)
    x += np.sign(x)*band*dx
    y += band*(back-y)*(.098+.079*taper+.028*flare)
    return p
