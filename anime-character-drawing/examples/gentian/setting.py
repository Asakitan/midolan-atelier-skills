"""Recover one shared neutral face and a drawing ledger from the Gen design sheet."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'scripts'))
from charfit.gates import Axes, aperture, jaw_width, latitudes
from charfit.marks import _serial, unpack


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,data):
    with path.open('x',encoding='utf8',newline='\n') as fp:
        json.dump(_serial(data),fp,ensure_ascii=False,allow_nan=False,indent=1)
        fp.write('\n')


def heads(a,b,frame):
    """Observed lower width, profile depth, explicit cranial and hidden side priors."""
    f=lambda k:frame.front(a['marks'][k][0])
    p=lambda k:frame.profile(b['marks'][k][0])
    jaw=jaw_width(*(frame.front(a['arcs']['jaw_'+k]) for k in 'LR'))
    front_chin=f('chin')[1]
    side_chin=p('chin')[1]
    bottom=.5*(front_chin+side_chin)
    # Monotone cubic in X avoids flattening the tip. Pool subpixel neighbours.
    z0=p('chin')[0]
    y=jaw[:,0]
    y=y+(bottom-front_chin)*np.clip((y+20)/(front_chin+20),0,1)
    width=np.array([[bottom,.48]]+[[y[j:j+2].mean(),jaw[j:j+2,1].mean()]
            for j in range(1,len(jaw),2)]+[
            [-17.,30.45],[-11.,33.6],[-4.,36.9],[3.,38.6],[13.,40.15],
            [24.,41.9],[37.,42.15],[50.,39.7],[63.,33.],[70.,25.],[75.,14.],[77.,3.]])
    # [Y, widest-depth, underlying forehead or cheek Z, back, local crest, sigma].
    # Lateral volume behind the face is NOT read off the hair.
    chin=p('jaw_neck')
    profile=[[bottom,z0-.24,z0,z0-.6,0.,1.],
             [bottom+1.1,23.6,z0+.81,20.2,0.,2.],
             [chin[1],17.,z0+2.3,chin[0],0.,3.]]
    for key,split,rear,lift,scale in [
        ('jaw',9.,-5.,.65,5.),('lip_profile',4.,-16.,2.35,6.1),
        ('nose_base_proxy',1.,-24.,5.16,5.),('nose_tip',.2,-27.8,7.02,3.18),
        ('nose_root',.2,-31.,.2,3.1)]:
        z,Y=p(key)
        profile.append([Y,split,z-lift,rear,lift,scale])
    profile.extend([[5.,.1,35.72,-35.,0.,4.],[14.,-.3,39.,-38.,0.,4.],
          [25.,-.8,42.,-40.,0.,4.],[40.,-1.,42.5,-40.5,0.,4.],
          [54.,-1.5,38.5,-38.,0.,4.],[65.,-1.,32.,-32.,0.,4.],
          [70.,-.7,25.,-26.,0.,4.],[75.,.2,13.,-14.,0.,4.],[77.,1.,4.,-2.,0.,3.]])
    # No double rows where two source knots almost coincide.
    low=np.linspace(bottom,-16.,20,endpoint=False)
    grid=np.r_[low,np.arange(-16.,17.,2.),np.linspace(19.,69.,20),71.,73.,74.5,76.,77.]
    plane=latitudes(width,profile,grid)
    return plane,dict(observed_width=jaw,frontal_chin=front_chin,profile_chin=side_chin,
                      knots_width=width,knots_depth=profile)


def eyes(a,b,frame,style):
    out={}
    D=frame.spacing
    front=lambda k:frame.front(a['marks'][k][0])
    side=lambda k:frame.profile(b['marks'][k][0])
    for tag,sign in (('R',-1),('L',1)):
        xy=front('pupil.'+tag)
        i=front('in.'+tag)
        o=front('out.'+tag)
        iz=side('in.L')[0]+D*style['inner_relief_D']
        oz=side('out.L')[0]
        t=front('up.'+tag)
        s=front('lower_proxy.'+tag)
        t[1]+=D*style['edge_offset_D'][0]
        s[1]+=D*style['edge_offset_D'][1]
        # The vertical ink read on the side is an independent check, not a
        # requirement that a lateral silhouette be the same skin vertex.
        chart=[[*i,iz],[*o,oz],t,s]
        centre=[*xy,side('pupil.L')[0]+style['centre_bias_D']*D]
        out[tag]=aperture(sign,centre,chart,radius=D*style['radius_D'],
            iris=D*style['iris_D'],pupil=D*style['pupil_D'],
            clearance=D*style['clearance_D'],paint_tilt_deg=style['mount'],
            bend=D*style['arch_D'],slope=style['slope'],
            shape=style['curve'],close=D*np.asarray(style['close_D']))
    return out


def plan(data,*,as_drawn=True):
    a,b=data['front'],data['profile']
    p=lambda k:a['marks'][k][0]
    floor=float(np.mean(a['floor']))
    frame=Axes.from_marks([p('pupil.R'),p('pupil.L')],b['marks']['pupil.L'][0],
                          b['depth_zero'],floor,b['floor'])
    sections,fit=heads(a,b,frame)
    orbit=eyes(a,b,frame,data['eye'])
    story=dict(skull=sections,cut=dict(sides=128,levels=[-16.,0.,16.],
             rails=[2,27],rows=16,return_rows=12,release=3.25,cap_steps=14,
             stroke_rows=4,eyebrow_floor=[12.65,3.5]),axes=asdict(frame),floor=floor,cap=a['crown'],
             face_ink={k:frame.front(p(k)) for k in ('mouth','nose')},
             cornea=frame.spacing*data['eye']['cornea_D'],
             ink=frame.spacing*data['eye']['ink_D'],
             line=frame.spacing*data['art']['pen_D'])
    target=dict(schema='charfit.plan/1',id=data['id'],meters_per_unit=data['art']['unit_metres'],
                eyes=orbit,design=story)
    fit.update(axes=asdict(frame),height=floor-a['crown'],
         heel_residual=frame.side_v0-frame.v0+floor-b['floor'],
         side_eye_residual=frame.side_v0-b['marks']['pupil.L'][0][1],
         cap_heads=(floor-a['crown'])/(p('chin')[1]-a['crown']),
         crown_is_hair=True,occluded_body='Measured clothes, not bare shoulders or pelvis')
    if not as_drawn:
        # After sign-off on the eyes: shift the visible cheek by about two
        # pressure widths per side. Nothing above the lower socket cut moves.
        h=-sections[0,0]
        gauge=np.interp(-.63*h,sections[:,0],sections[:,1])
        value=2.*story['line']/gauge
        story['cheek']=dict(axis_x=0.,eye_y=0.,chin_y=-h,band=[16./h,.65,.75,1.],
                            core=.31*frame.spacing,ratio=value)
        fit['cheek_direction']=dict(reference_halfwidth=gauge,intended_change_U=2.*story['line'],
                                    strength=value,source='post-approval art direction; not a hidden observation')
    return _serial(target),_serial(fit)
