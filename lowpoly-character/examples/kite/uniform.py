"""Kite only. Register independent paper cuts to the measured standing axes.

Input body stations use x, v (down), z in drawing grid divisions. Mesh axes
are x, eye_height - v, z. Convert the finished assembly to head U just once.
"""
import numpy as np

from charfit.volumes import loft
from arms import arms
from hands import hands
from boots import boots
from pleats import pleats
from tailor import _stand, _point, _silk, _lapel, _insignia, _shoulder, _cloth


def throat(plan,close):
    spec=plan['design']['calibration']
    rings,_=loft(spec['neck'],52,subdivisions=3)
    angle=2.*np.pi*np.arange(52)/52
    centre=12
    rings[centre-1:centre+2,:,1]+=np.array([.6,1.,.66])[:,None]*(
        1.16*np.sin(angle)**2+.77*np.sin(angle))
    v,f=close(rings)
    paint=['neck_shadow' if i//52>=centre-1 else 'skin' for i in range(len(f))]
    yield 'Neck','Base',paint,(v,f)


def coat(data,close,bead):
    """Drape collar, knot, rank and lapels on a common asymmetric body loft."""
    study=data['figure']
    origin=study['frame']['eye']
    section=np.asarray(study['torso'],float)
    v,w,f,b=section[::-1].T
    power=2.23
    rings,_=loft(np.stack((origin-v,0*v,(f+b)/2.,2*w,(f-b)/2.,(f-b)/2.),1),
                 80,exponent=power,subdivisions=4)
    y=rings[:,0,1]
    half=rings[:,20,0]
    mid=rings[:,20,2]
    depth=rings[:,0,2]-mid
    pts,faces=close(rings)
    # Shape two broad flat planes and a narrow shadow break under the armhole.
    tones=[]
    for row in faces:
        x,level,z=pts[row].mean(0)
        r=abs(x)/np.interp(level,y,half)
        front=z>np.interp(level,y,mid)
        tone='midnight' if front and r<.65 else 'jacket'
        if r>.93 and level<origin-214:
            tone='deep'
        tones.append(tone)
    yield 'Flight jacket','Base',tones,(pts,faces)

    def depth_at(x,ly,back=False):
        h=np.interp(ly,y,half)
        p=np.maximum(0.,1.-abs(x/h)**power)**(1./power)
        return np.interp(ly,y,mid)+np.interp(ly,y,depth)*p*(-1. if back else 1.)

    # Transport the bespoke dress-uniform pattern. Its old cutting chart is
    # NOT the world axes; convert the longitudinal knots to the new stations.
    sx=.493
    sz=.52
    centre=10.
    chart=np.array([70.,76.,87.,94.,105.,116.,124.,138.,160.,166.])
    heights=np.array([169.,175.,183.,195.,203.,212.,220.,237.,258.,265.])
    def level(h):
        return origin-np.interp(-h,chart,heights)
    def surface(x,h,back=False):
        z=depth_at(sx*x,level(h),back)
        return (z-centre)/sz-6.
    def top(x,z):
        # Invert the shoulder using actual radii in both directions.
        a,b=np.full_like(x,origin-212.),np.full_like(x,origin-195.)
        for _ in range(15):
            u=(a+b)*.5
            w=np.interp(u,y,half)
            front=abs((z+6.)*sz+centre-np.interp(u,y,mid))/np.interp(u,y,depth)
            inside=abs(sx*x/w)**power+front**power<=1.
            a,b=np.where(inside,u,a),np.where(inside,b,u)
        return -np.interp(origin-a,heights,chart)

    def pattern():
        yield _stand(close,np.asarray(data['neck_sections']))
        h=np.linspace(96.,151.,23)[:,None]
        x=(1.1+23.*(151.-h)/55.)*np.linspace(-1.,1.,13)
        z=surface(x,-h)
        yield _cloth('Shirt front',x,-h,z+1.08,z-.36,'white','linen')
        for sign,tag in [(-1,'R'),(1,'L')]:
            yield _lapel(sign,tag,surface)
            yield _point(sign,tag,surface,refine=True)
            yield next(_shoulder(sign,tag,surface,top))
        yield from _silk(surface,return_lift=7.53)
        yield from _insignia(surface)
    for label,bone,paint,(p,faces) in pattern():
        p[:,0]*=sx
        if label.startswith('Collar '):
            # Centre line of the new collar stands 8.76 sheet divisions
            # below the actual chin. Release before the shoulder seam.
            hh=-p[:,1]
            x0=np.clip((92.-hh)/4.2,0.,1.)*np.clip((hh-76.)/9.,0.,1.)
            p[:,1]=level(p[:,1])+3.62*x0
        else:
            p[:,1]=level(p[:,1])
        p[:,2]=(p[:,2]+6.)*sz+centre
        yield label,bone,paint,(p,faces)
    # Double rows follow the fitted cloth surface; no hovering front plate.
    for sign,key in [(-1,'R'),(1,'L')]:
        for i,h in enumerate([239.,261.]):
            x=sign*(14.-2.*i)
            z=float(depth_at(x,origin-h))
            yield f'Coat stud.{i}.{key}','Base','accent',bead([x,origin-h,z+.29],[1.65,1.65,.96],12)
    t=np.linspace(242.,280.,27)[:,None]
    x=np.array([-.34,.34])
    y0=origin-t
    z=depth_at(x,y0)
    yield _cloth('Stroke.Placket',x,y0,z+.29,z-.53,'crease','crease')


def outfit(plan,close,bead):
    design=plan['design']
    figure=design['figure']
    scale=design['calibration']['unit_per_grid']
    yield from throat(plan,close)
    def parts():
        yield from coat(design,close,bead)
        for component in [arms,hands,pleats,boots]:
            yield from component(figure)
    for name,bone,material,(v,f) in parts():
        yield name,bone,material,(np.asarray(v)*scale,f)
