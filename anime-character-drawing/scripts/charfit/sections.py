"""Parametric frontal and lateral facial sections. Canonical pupil spacing = 1.

The adapter is for an upright, two-eye, approximately bilateral face. Its
parameters and priors come from the caller. Measurements mark visible ink
where the anatomy itself is not observable. All fitted values are proxies.
"""
from functools import cached_property
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull

from .eyes import opening_gain, stationary_skew, temporal_weight
from .traces import bending
from .camera import rotation
from .volumes import orbital_support


def lower_envelope(pixels):
    """Convex approximation to an exposed lower jaw, not a concave nose."""
    points=np.asarray(pixels,float).reshape(-1,2)
    q=points[ConvexHull(points).vertices]
    q=np.roll(q,-np.argmin(q[:,0]),axis=0)
    k=np.argmax(q[:,0])
    arcs=[q[:k+1],np.vstack((q[0],q[:k-1:-1]))]
    return max(arcs,key=lambda r:r[:,1].max())


def spline(table):
    return PchipInterpolator(*np.array(table,float).T,extrapolate=False)


class Portrait:
    """q = distance down from eye / eye-to-chin, not latitude.

    A section uses half-width, uncut central front, and posterior extent.
    Split the apex off locally, rather than making a whole ring nose-shaped.
    """
    def __init__(self,p,style):
        self.p=p
        self.style=style
        self.h=p['chin_drop']
        self.nose=p['nose_drop']/self.h
        self.mouth=p['mouth_drop']/self.h
        self.top=-p['skull_rise']/self.h

    @cached_property
    def width(self):
        d=self.p
        # Above the eyes: unknown skull, not the hair envelope. Approach
        # the summit with a square-root taper, not the tip of a cone.
        return spline([(self.top,.012),(.988*self.top,.182*d['temple']),
                       (.949*self.top,.379*d['temple']),(.90*self.top,.548*d['temple']),
                       (.77*self.top,.809*d['temple']),(.54*self.top,.978*d['temple']),
                       (.24*self.top,1.01*d['temple']),(0.,d['temple']),
                       (.30,d['malar']),(.525,d['cheek']),(.735,d['jaw']),
                       (.86,d['low_jaw']),(.949,d['round']),(.989,d['tip_width']),(1.,.010)])

    @cached_property
    def front(self):
        d=self.p
        return spline([(self.top,d['summit_z']),(.988*self.top,d['summit_z']+.18),
                       (.949*self.top,d['summit_z']+.39),(.90*self.top,d['brow_z']-.505),
                       (.77*self.top,d['brow_z']-.208),(.68*self.top,d['brow_z']-.109),(.40*self.top,d['brow_z']),
                       (-.27,d['forehead_z']),(0.,d['root_z']),(.082,d['root_z']+.018),
                       (self.nose,d['nose_z']),(.435,d['below_nose_z']),
                       (self.mouth,d['mouth_z']),(.823,d['lip_chin_z']),
                       (.943,d['chin_arc_z']),(.988,d['chin_z']+.031),(1.,d['chin_z']+.011)])

    @cached_property
    def rear(self):
        d=self.p
        return spline([(self.top,d['summit_z']-.026),(.988*self.top,d['summit_z']-.178),
                       (.949*self.top,d['summit_z']-.36),(.90*self.top,d['summit_z']-.492),
                       (.77*self.top,d['nape_z']+.272),(.68*self.top,d['nape_z']+.175),
                       (.4*self.top,d['nape_z']+.029),
                       (-.07,d['nape_z']),(0.27,d['nape_z']+.14),
                       (.53,d['mandible_z']),(.765,d['jaw_back_z']),
                       (.91,d['throat_z']),(.973,d['chin_back_z']),
                       (.994,d['chin_z']-.043),(1.,d['chin_z']-.011)])

    @cached_property
    def bed(self):
        # Interpolating a few depth DIFFERENCES and then subtracting that
        # spline can create a shelf across both cheeks. Fair the uncut face
        # instead. Carry the original profile only on the central relief.
        from scipy.interpolate import CubicSpline
        d=self.p
        knots=np.array([-.79,-.5,-.08,.31,.51,.745,.91,.976])
        return CubicSpline(knots,[self.front(-.79),d['brow_z']+.025,d['bed_z'],
            d['bed_z']+.049,d['mouth_z']-.034,d['lip_chin_z']+.017,
            d['chin_arc_z']+.011,self.front(.976)],bc_type='natural')

    def ridge(self,q):
        x=np.clip(q,self.bed.x[0],self.bed.x[-1])
        delta=np.maximum(0.,self.front(x)-self.bed(x))
        # Cubic entry replaces a zero-depth cusp. No negative displacement
        # at the summit or under the jaw.
        return delta*(1.-np.exp(-(delta/.017)**2))

    def section(self,q):
        """Rows Y,cx,cz,width,frontRadius,backRadius, with separate relief."""
        q=np.asarray(q,float)
        width=self.width(q)
        rear=self.rear(q)
        fore=self.front(q)-self.ridge(q)
        split_ratio=self.p['depth_split']
        if 'split_shift' in self.p:
            # A profile fixes anterior/posterior limits, not the sagittal
            # location of the widest transverse chord of a cheek.
            # Leave the lower orbital bracket alone. This degree of
            # freedom belongs to the cheek-to-mandible transition.
            t=np.clip((q-.34)/.41,0.,1.)
            split_ratio=split_ratio+self.p['split_shift']*t*t*(3.-2.*t)
            if np.any((split_ratio<=0)|(split_ratio>=1)):
                raise ValueError('Widest chord must lie inside the section')
        split=rear+split_ratio*(fore-rear)
        return np.column_stack((-q*self.h,np.zeros_like(q),split,2.*width,fore-split,split-rear))

    def relief_width(self,q):
        return (self.p['bridge_width']+
                .046*np.exp(-((np.asarray(q)-self.mouth)/.135)**2))

    def rings(self,q,count=56):
        y,_,z,w,f,b=self.section(q).T
        angle=np.arange(count)*2.*np.pi/count
        x=.5*w[:,None]*np.sin(angle)
        depth=z[:,None]+np.where(np.cos(angle)>=0,f[:,None],b[:,None])*np.cos(angle)
        if 'brow_plane' in self.style:
            support=orbital_support(np.sin(angle),y[:,None],**self.style['brow_plane'])
            depth+=np.where(np.cos(angle)>=0,f[:,None]*support,0.)
        depth+=np.where(np.cos(angle)>=0,self.ridge(q)[:,None]*
                        np.exp(-(x/self.relief_width(q)[:,None])**2),0.)
        rings=np.stack((x,np.broadcast_to(y[:,None],x.shape),depth),axis=-1)
        if 'ridge_field' in self.style:
            # The caller must convert its pin distance to these chart units.
            from .ridges import shift
            rings=shift(rings,q,**self.style['ridge_field'])
        return rings

    @cached_property
    def arch(self):
        data=dict(self.style['arch'])
        if self.style.get('lower_tangent_at_chord',False):
            d=self.p
            k=(.5-d['in_x'])/(d['out_x']-d['in_x'])
            slope=d['out_y']-d['in_y']
            depth=d['in_y']+k*slope-d['low_y']
            data['lower_skew']=stationary_skew(k,slope,depth,data['power'])
        elif 'lower_skew' in self.p:
            data['lower_skew']=self.p['lower_skew']
        return data

    def corners(self,side):
        """Outward abscissae; signed movements on an authored asymmetric face.

        Offsets act on skin only. Neither camera yaw nor the eye look vector
        enters this function. A positive dx moves *both* strokes to the right.
        """
        d=self.p
        i=d['in_x']+side*d.get('in_dx',0.)
        o=d['out_x']+side*d.get('out_dx',0.)
        a=d['in_y']+side*d.get('in_lift',0.)
        b=d['out_y']+side*d.get('out_lift',0.)
        if not i<.5<o:
            raise ValueError('Iris centre outside its two design stops')
        return i,o,a,b

    def aperture(self,t,side=1.,blink=0.):
        """Shared angular model, independent opening and globe depth."""
        d=self.p
        t=np.asarray(t)
        i,o,a,b=self.corners(side)
        x=(1.-t)*i+t*o
        line=(1.-t)*a+t*b
        gains=opening_gain(t,**self.arch)
        k=(.5-i)/(o-i)
        y0=a+k*(b-a)
        a=opening_gain(k,**self.arch)
        height=np.array([(d['up_y']-y0)/a[0],(d['low_y']-y0)/a[1]])
        down_i,down_o,sag=self.style['shut']
        closed=(1-t)*down_i+t*down_o+4.*t*(1.-t)*sag
        dy=(1.-blink)*gains*height.reshape((2,)+(1,)*t.ndim)+blink*closed
        z=(1.-t)*d['in_z']+t*d['out_z']+d['arch_z']*4.*t*(1.-t)
        slope=d['slope']+d.get('outer_return',0.)*temporal_weight(t)
        x,y,z=np.broadcast_arrays(side*x,line+dy,z+dy*slope)
        return np.stack((x,y,z),axis=-1)

    def globe(self,side):
        d=self.p
        theta=np.radians(d['cant_deg'])
        m=np.array([side*np.sin(theta),0.,np.cos(theta)])
        length=np.sqrt(d['radius']**2-d['iris']**2)
        return np.array([.5*side,0.,0.])-length*m,m

    def landmarks(self,closed=False):
        d=self.p
        out=dict(root=(0.,0.,d['root_z']),nose=(0.,-d['nose_drop'],d['nose_z']),
                 mouth=(0.,-d['mouth_drop'],d['mouth_z']),chin=(0.,-self.h,d['chin_z']),
                 neck_front=(0.,-.873,d['neck_front_z']),
                 collar=(0.,-d['collar_drop'],d['neck_front_z']))
        for name,side in [('L',1.),('R',-1.)]:
            i,o,_,_=self.corners(side)
            up,low=self.aperture([0.,(.5-i)/(o-i),1.],side=side,blink=float(closed))
            def part(key,p):
                out[key+'.'+name]=np.asarray(p)*[side,1.,1.]
            part('pupil',[.5,0.,0.])    # observable proxy: projected chord centre
            out['in.'+name],out['out.'+name]=up[0],up[-1]
            out['up.'+name],out['low.'+name]=up[1],low[1]
            part('mouth',[d['half_mouth'],-d['mouth_drop'],d['mouth_z']])
            part('arc',[.274,d['hair_rise'],d['summit_z']])
            part('neck',[d['half_neck'],-.855,d['neck_front_z']-d['half_neck']])
            a=np.radians(d['cant_deg'])
            for key,s in [('disk_inner',-1.),('disk_outer',1.)]:
                part(key,[.5+s*d['iris']*np.cos(a),0.,-s*d['iris']*np.sin(a)])
        return out

    @cached_property
    def jaw(self):
        return self.rings(np.linspace(.19,1.,68))

    def draw(self,view,cam,marks_only=False):
        closing=1. if view.get('closed') else float(view.get('closure',0.))
        if not 0.<=closing<=1.:
            raise ValueError('Use a closure between zero and one')
        marks=self.landmarks(closing)
        if 'look_deg' in view:
            # One direction in head space. Do NOT reflect a horizontal
            # eye motion with the outline of the contralateral aperture.
            # A compound gaze uses the same up-vector torsion convention
            # as the rig. Head roll remains a separate camera transformation.
            from .eyes import iris_frame
            action=iris_frame(rotation(*view['look_deg'])[:,2])
            for suffix,side in (('.L',1),('.R',-1)):
                c,_=self.globe(side)
                for label in ('pupil','disk_inner','disk_outer'):
                    key=label+suffix
                    marks[key]=c+action@(marks[key]-c)
        names=list(marks)
        xy=cam.project([marks[k] for k in names])
        points=dict(zip(names,xy))
        if not view.get('closed') and not marks_only:
            # The mark "above the cross" slides along a lid in oblique
            # views. Intersect the projected rim with this view's ruler;
            # never triangulate it as the same seam vertex at every angle.
            a=np.deg2rad(cam.roll)
            along=np.array([np.cos(a),np.sin(a)])
            knots=.5-.5*np.cos(np.linspace(0.,np.pi,65))
            for name,side in [('L',1.),('R',-1.)]:
                centre=points['pupil.'+name]
                rim=self.aperture(knots,side=side,blink=closing)
                for tag,line in zip(('up.','low.'),cam.project(rim)):
                    u=(line-centre)@along
                    crossings=np.flatnonzero((u[1:]>=0)!=(u[:-1]>=0))
                    if len(crossings):
                        i=crossings[np.argmin(abs(crossings-len(u)//2))]
                        weight=-u[i]/(u[i+1]-u[i])
                        points[tag+name]=line[i]+weight*(line[i+1]-line[i])
                    else:
                        points[tag+name]=line[np.argmin(abs(u))]
        traces={}
        oblique=None
        if not marks_only:
            for k in view['traces']:
                if k in ('profile','lip_chin','return'):
                    q=np.linspace(-.38,1.,192)
                    z=self.front(q)
                    if k=='return':
                        q=np.linspace(.73,1.,100)
                        z=self.rear(q)
                    traces[k]=cam.project(np.column_stack((np.zeros_like(q),-self.h*q,z)))
                elif (abs(cam.yaw)+abs(cam.pitch))<1.e-8:
                    q=np.linspace(-.30,1.,176)
                    y,_,z,w,*_=self.section(q).T
                    v=np.stack((w*.5,y,z),1)
                    if k=='jaw':
                        v=np.vstack((v*[-1.,1.,1.],v[::-1]))
                    traces[k]=cam.project(v)
                else:
                    if oblique is None:
                        oblique=lower_envelope(cam.project(self.jaw))
                    traces[k]=oblique
        return points,traces

    def regularize(self):
        d=self.p
        # Small integrated turning cost on the jaw and pre-nasal curve.
        # Leave out nose point and chin pole: they are authored corners.
        q=np.linspace(.04,.977,17)
        bend=bending(np.column_stack((self.width(q),q*self.h)))
        p=np.linspace(.355,.961,14)
        profile=bending(np.column_stack((self.front(p),p*self.h)))
        # Real visible skin bounds and a small prior on growth to the temple.
        width=self.width(np.linspace(.0,1.,31))
        trend=np.maximum(0.,np.diff(width))/.01
        c,n=self.globe(1.)
        cloud=self.aperture(np.linspace(0.,1.,25))
        shut=self.aperture(np.linspace(0.,1.,25),blink=1.)
        edge=np.concatenate([cloud,shut[:1]]+[
            cloud+f*(shut-cloud) for f in (.25,.5,.75)])
        distance=np.linalg.norm(edge-c,axis=2)-d['radius']
        gap=np.maximum(0.,self.style['clearance']-distance)/.0015
        # Frontmost globe must be behind a cheek/brow secant. This is a
        # local design prior, not a substitute for checking triangles.
        x=c[0]
        y,_,z,w,f,_=self.section(np.array([-.26,.26])/self.h).T
        skin=z+f*np.sqrt(1.-(2.*x/w)**2)
        if 'brow_plane' in self.style:
            skin+=f*orbital_support(2.*x/w,y,**self.style['brow_plane'])
        seat=skin.mean()-c[2]-d['radius']
        reg=[max(0.,self.style['setback']-seat)/.009,
             max(0.,seat-self.style['max_setback'])/.015,
             max(0.,d['nose_z']-.511)/.025,
             max(0.,d['in_y']+.006-d['up_y'])/.005,
             max(0.,d['low_y']+.127)/.012]
        # Opposite cups need their own intervening band of tissue. Constrain
        # rise separately from the iris diameter, not by flattening the eye.
        between=2.*(c[0]-d['radius']-self.style['cup_guard'])
        reg.append(max(0.,self.style['nasal_band']-between)/.001)
        target,spread=self.style['rise_over_width']
        rise=d['radius']-np.sqrt(d['radius']**2-d['iris']**2)
        reg.append((rise/(2.*max(self.width([-.50,0.,.22])))-target)/spread)
        if 'lower_slope_scale' in self.style:
            # Ink may end *above* the actual lower lid. Do not force a
            # horizontal lid at this column if another view refutes it.
            w=d['out_x']-d['in_x']
            k=(.5-d['in_x'])/w
            axis=d['out_y']-d['in_y']
            depth=d['in_y']+k*axis-d['low_y']
            target=stationary_skew(k,axis,depth,self.arch['power'])
            slope=depth*(target-self.arch['lower_skew'])/w
            reg.append(slope/self.style['lower_slope_scale'])
        if 'bridge_clear_deg' in self.style:
            # A second contour just beside the projected nose is often an
            # unintended fold of x' = x cos(theta) + z(x) sin(theta).
            # Keep that chart locally monotone up to the chosen view. This
            # is NOT a claim that a later profile should show both eyes.
            limit=1./np.tan(np.deg2rad(self.style['bridge_clear_deg']))
            levels=np.linspace(.085,.44,9)
            y,_,z,w,f,_=self.section(levels).T
            x=np.linspace(0.,.205,31)[None,:]
            ring=z[:,None]+f[:,None]*np.sqrt(np.maximum(0.,1.-(2.*x/w[:,None])**2))
            relief=self.ridge(levels)[:,None]*np.exp(-(x/self.relief_width(levels)[:,None])**2)
            slope=np.abs(np.diff(ring+relief,axis=1)/np.diff(x,axis=1))
            reg.extend(np.maximum(slope.max(1)-limit,0.)/.035)
        if 'rim_mean' in self.style:
            # Avoid a deep ledge between exposed eye and far cheek. This
            # penalizes average relief, not a uniform flattening of the eye.
            wanted,spread=self.style['rim_mean']
            reg.append((distance[:2,5:-5].mean()-wanted)/spread)
        return np.r_[.24*bend,.13*profile,trend,gap.ravel(),reg]
