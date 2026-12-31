"""Near-ink poplin and the pale paired stays in I00 / I04. Neutral sRGB."""
import numpy as np


def _rise(t, a, b):
    u=np.clip((t-a)/(b-a),0.,1.)
    return u*u*(3.-2.*u)


def _stay(p,row,a):
    x,y,z=p.T
    # A little space under the upper turn. Follow the sewn V, not a Z cut.
    side=np.sin(a)**2
    top=2.205+.055*side
    tip=4.735-.085*side
    border=np.maximum(.68*_rise(abs(row-top),.045,.013),
                      .82*_rise(abs(row-tip),.202,.046))
    # The return is much narrower than the face; taper both rails into it.
    lane=35.*(abs(a)-.824)
    rails=.80*_rise(abs(lane),.72,.18)+.24*_rise(abs(lane+3.14),.54,.14)
    stitch=np.maximum(border,rails*_rise(row,top-.03,top+.025)*_rise(row,tip+.09,tip-.11))
    up=z>554.
    r=np.hypot(1.08*(abs(x)-np.where(up,20.15,18.95)),z-np.where(up,562.7,544.1))
    stud=(y<0.)*_rise(abs(r-1.76),.69,.18)
    dark=[13.,13.,14.]+_rise(row,3.4,2.6)[:,None]*[2.,2.,2.]
    return dark+np.maximum(stitch,stud)[:,None]*([213.,211.,215.]-dark)


def shade(name,rgb,p,n,*fields):
    """Drop-in ink_skirt16.shade; the outer pass already inverted waist16."""
    if name!='Skirt':
        return rgb.copy()
    row,u=fields
    a=2.*np.pi*((u+.5)%1.-.5)
    # I00's open middle reads 17 grey, I04 reads 13. No satin bands.
    light=_rise(np.cos(a+.28),-.58,.55)*_rise(row,5.,8.)
    light*=1.-.48*_rise(row,14.,16.)
    ink=[12.,12.,13.]+light[:,None]*[4.,4.,3.5]
    ink-=_rise(row,15.9,16.5)[:,None]*[5.,5.,4.]
    stay=row<=5.
    ink[stay]=_stay(p[stay],row[stay],a[stay])
    return (ink/255.).astype(rgb.dtype,copy=False)
