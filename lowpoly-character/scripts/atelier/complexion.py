"""Strokes in rest coordinates. Paint is baked before moving the eye origins."""
from functools import lru_cache

import numpy as np

import filament
import fringe
from master import (M, BROW, FRECKLES, OPEN_IN, OPEN_OUT, TIP_X, TIP_Y,
                    TIP_RX, TIP_RY, TIP_TILT, blade, ease, lids, spline)
from opal import iris_rgb
from orbits import EYES
from paint import rgb

DARK=rgb('#28172c')
SILK=rgb('#fffdfa')
PALE=rgb('#ffebe6')


def blend(c, tint, weight):
    if isinstance(tint,str):
        tint=rgb(tint)
    c+=(tint-c)*np.clip(weight,0,1)[:,None]


def cloud(x,y,u,v,a,b):
    return np.exp(-((x-u)/a)**2-((y-v)/b)**2)


def soft(distance, width):
    return np.exp(-(distance/width)**2)


def ink(distance, width, aa=.35):
    return ease(np.abs(distance),width+aa,max(0.,width-aa))


BROW_LINE = M.band().project(spline(BROW,72))
MARKS = M.band().project(FRECKLES)


def brow(c,x,y,alpha):
    u,v = BROW_LINE[:,0],BROW_LINE[:,1]
    center=np.interp(x,u,v)
    pressure=np.sqrt(np.maximum(0.,1.-((x-.5*(u[0]+u[-1]))/(.5*(u[-1]-u[0])))**2))
    blend(c,'#382634',alpha*pressure*ink(y-center,.88,.49))


@lru_cache(maxsize=1)
def fringe_trace():
    """Lowest visible point of the real fringe at each local horizontal position."""
    knots=np.linspace(-205.,205.,821)
    line=np.full_like(knots,-5.)
    for lock in fringe.front_paths():
        if lock['group']!='bang':
            continue
        surface=M.local(fringe.sections(lock)[:,:5,:])
        for row in surface[-10:]:
            q=row[np.argsort(row[:,0])]
            line=np.maximum(line,np.interp(knots,q[:,0],q[:,1],left=-5.,right=-5.))
    x=np.arange(-28,29)/12.
    kernel=np.exp(-x*x)
    return knots,np.convolve(line,kernel/kernel.sum(),mode='same')


def head(c,m,h,back,z,u,v):
    raw=h/M.k
    x=np.abs(raw)
    y=M.eye_y+(M.sheet_eye_z-z)/M.k
    depth=(M.sheet_origin_y-back)/M.k
    front=ease(depth,0,80)
    down=y-M.eye_y
    master=x*M.band().section/np.sqrt(np.maximum(4.,M.radius**2-y**2))
    t=np.clip((master-OPEN_IN)/(OPEN_OUT-OPEN_IN),0,1)
    _,top,bottom,base=lids(t)
    if m=='white':
        sclera(c,down)
        # The deepest recess of the inner corner catches a soft warm bounce.
        blend(c,'#edb3ae',.26*ease(x,66.,42.)*ease(depth,139.,180.))
        blend(c,'#f4c7c1',.34*ease(x,111.,143.)*ease(depth,76.,114.))
        return
    # Pearl-white paper with a narrow turning shadow. Keep the cheek colour
    # grouped, so the nose and mouth don't become two more airbrushed dots.
    c[:]=rgb('#fff6f5')
    turn=ease(x+.08*raw,105.,186.)*ease(depth,183.,84.)
    blend(c,'#ebb4c2',.44*turn+.09*ease(y,129.,217.)+.20*ease(depth,115.,4.))
    blend(c,'#fffcf8',.41*front*cloud(raw,y,-45.,75.,122.,126.))
    shadow=np.interp(raw-3.,*fringe_trace())
    drop=y-shadow
    blend(c,'#da8396',front*(.26*ease(drop,13.,-1.)+.29*ease(drop,4.,1.)))
    blend(c,'#9a526b',front*.22*ease(drop,2.,-1.)*ease(drop,-15.,-4.))
    blend(c,'#ed9c9a',front*.16*cloud(x,y,96,43,52,26))
    blush=cloud(x,y,110.,126.,47.,28.)
    blend(c,'#ff8791',front*(.28*blush+.13*cloud(x,y,109.,124.,35.,18.)))
    blend(c,'#df888f',front*.20*cloud(x,y,0,115.,10.2,8.5))
    blend(c,'#fffefa',front*.77*cloud(raw,y,-1.8,112.1,5.4,3.2))
    blend(c,'#aa5158',front*.69*soft(raw-.7-.24*(y-115.),.73)*soft(y-116.6,3.4))
    blend(c,'#fc9494',front*.14*cloud(x,y,0,165,16,6))
    blend(c,'#fffdf8',front*.88*cloud(x,y,1,169.1,5.4,.92))
    lip=np.maximum(0.,1.-(x/10.6)**2)
    blend(c,'#3c2530',front*ink(y-165-.006*x**2,1.14,.36)*ease(lip,0,.36))
    brow(c,x,y,.86*front)
    # Invert the front projection once for the embedded waterline marks.
    active=front*ease(t,.035,.23)*ease(t,.959,.68)
    blend(c,'#c56870',active*.41*ink(down-base+5.6,.54,.5))
    # An interrupted peach waterline instead of a closed, pointed dark loop.
    blend(c,'#c17179',active*.44*ink(down-bottom-.78,.68,.45))
    blend(c,'#fffdf9',active*.75*ink(down-bottom-1.3,.58,.46)*soft(t-.40,.21))
    blend(c,'#653347',active*.47*ink(down-top,.92,.6))
    for phase in (.53,.61,.70):
        dx = master-(OPEN_IN+(OPEN_OUT-OPEN_IN)*phase)
        dy = down-bottom
        blend(c,'#a45161',.62*active*soft(dx-.43*dy,.66)*soft(dy-1.,1.88))
    for px,py,pz in MARKS:
        blend(c,'#321c2c',front*ink(np.hypot(x-px,y-py),2.07,.39))
    # The two patches share one outward gesture, not a tiled screen texture.
    # Broken stagger and taper give a light rake even in the foreshortened view.
    for i,length in enumerate((2.9,4.3,5.0,5.7,6.7,7.5,7.1,6.6,5.4,4.1,2.5)):
        dx=x-87.-4.1*i
        dy=y-120.+.31*i
        taper=ease(abs(dy),length,length*.17)
        blend(c,'#dd7985',front*.395*taper*soft(dx+.57*dy,.69))


def neck(c,m,x,y,z,u,v):
    c[:]=rgb('#ffdfd4')
    fade=ease(z,613,646)
    blend(c,'#ac5569',.75*fade+.23*ease(y,-15,12))
    blend(c,'#853e5c',.45*ease(z+.12*x,637.,640.))
    blend(c,'#efaaa0',.48*soft(z-632.,4.8))


def lashes(c,m,x,y,z,u,v):
    c[:]=rgb('#391b31')
    if m=='black':
        return

    pos,h,e=blade(v)
    width=np.maximum(.24,h-e)
    edge=np.minimum(u,1-u)*width
    edge=np.minimum(edge,np.where((pos>84)&(pos<100)&(width*u>9.5),
                    (1.-u)*width*.52,100.))
    # On an end cap, distance to the *ellipse* matters. A vertical taper
    # alone gives a red hook at the inside and a sharp grey arrow outside.
    edge=np.minimum(edge,np.where(pos<45.,4.9-np.hypot(pos-45.,h-u*width+24.5),100.))
    edge=np.minimum(edge,np.where(pos>TIP_X,TIP_RY-np.hypot(TIP_RY/TIP_RX*(pos-TIP_X),
                                    h-u*width-TIP_Y-TIP_TILT*(pos-TIP_X)),100.))
    # Ink stays inside the true rounded edge and tapers through the return.
    pressure=1.+.18*soft(pos-53.,9.)-.12*soft(pos-124.,17.)
    white=ease(edge,1.12*pressure,1.69*pressure)
    blend(c,'#c26569',.58*soft(edge-.53,.28)*soft(v-.66,.28))
    blend(c,SILK,white)
    blend(c,'#c4b8d5',white*.42*soft(u-.23,.24))
    blend(c,'#fff1de',white*.65*soft(u-.75,.18))
    boundary=52.2+.72*(u-.5)**2
    blend(c,'#6b2338',white*ease(pos,boundary+1.15,boundary+.22))
    blend(c,'#ad3742',white*ease(pos,boundary+.37,boundary-.64))
    blend(c,'#ffada0',.87*white*cloud(pos,u,46.2,.64,4.07,.105))


def sclera(c,down):
    c[:]=rgb('#fffbf7')
    height=(down+26.)/61.
    blend(c,'#b58b9e',.66*ease(height,.55,-.04)+.095*soft(height-.23,.19))
    blend(c,'#825467',.44*ease(height,.30,-.016))
    blend(c,'#fffef9',.50*soft(height-.63,.22))
    blend(c,'#e29496',.16*ease(height,.79,1.12))


def globe(c,m,x,y,z,u,v):
    # The mesh is still in its unrotated chart. Orthographic projection
    # from the front hemisphere to the chord preserves the flat iris recipe.
    side=np.sign(x)
    pole=M.centre(1)
    a=(x/M.k-side*pole[0])/M.iris_radius
    b=(M.sheet_eye_z-z)/(M.k*M.iris_radius)
    if m=='black':
        # Calibrate the reflection in the painted atlas. Do not alter the UV
        # support or the silhouette. The correction dies at the limbus.
        axial=(M.sheet_origin_y-y)/M.k-pole[2]
        a+=M.reflection*side*M.rest_ratio*(axial-M.arm)/M.iris_radius
        c[:]=iris_rgb(a,b)
    else:
        sclera(c,b*M.iris_radius)


def bangs(c,m,x,y,z,u,v):
    filament.PAINT['Bangs'](c,m,x,y,z,u,v)
    brow(c,np.abs(x)/M.k,M.eye_y+(M.sheet_eye_z-z)/M.k,.86*ease(y,-32,-54))


PAINT={'Head':head,'Neck':neck,'Lashes':lashes,'Bangs':bangs,**dict.fromkeys(EYES,globe)}
