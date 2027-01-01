"""Peony: sculpted scallop, stitched patch and a four-lobed pupil.

Pigment is synthesized directly in the shared UV system. No raised face ink,
billboards, camera-driven paint, or sampled reference pixels in the export.
"""
import numpy as np
from charbuild.nib import span,line,lay,pigment,face_xy,polar
from charfit.marks import unpack


def occluder(name):
    return name.startswith(('SideLock.','Cap.','Fringe.','Flick.'))


def _stitch(c,x,y,hole,rgb):
    # Four measured inside corners define a sheared fabric coordinate frame.
    a,b,d,e=np.array(hole)
    v=(b-a+d-e)*.5
    w=(e-a+d-b)*.5
    A,B=np.linalg.inv(np.stack([v,w],axis=1))
    x=x-(a[0]+b[0]+d[0]+e[0])*.25
    y=y-(a[1]+b[1]+d[1]+e[1])*.25
    u=abs(A[0]*x+A[1]*y)
    t=abs(B[0]*x+B[1]*y)
    # Signed distances to the union of the crossed pairs. Use a mask on the
    # union itself so there is no dark seam through the stitched intersections.
    def strip(i,j,o,end):
        return np.maximum(np.maximum(.5-i,i-o),j-end)
    edge=np.minimum(strip(t,u,1.64,4.38),np.maximum(strip(u,t,1.94,2.65),B[0]*x+B[1]*y-2.04))
    lay(c,rgb('skin_ink'),.89*span(edge,.10,.01))
    lay(c,rgb('patch'),span(edge,-.012,-.093))


def _lash(c,x,y,data,k,record,rgb):
    eye,li,_,_=unpack(record)
    a,b=eye.corners[:,0]
    t=(x-a)/(b-a)
    nodes=np.linspace(0,1,257)
    top,bottom=eye.lids(nodes,**li)
    top=np.interp(t,nodes,top[:,1])
    low=np.interp(t,nodes,bottom[:,1])
    def curve(key):
        xx,yy=np.array(data['contours'][key+'.'+k]).T
        step=np.interp(x,xx,yy)
        return step,span(x,xx[0]-.095,xx[0]+.27)*span(x,xx[-1]+.095,xx[-1]-.27)
    # Interior pressure follows the true aperture. The measured outer ink can
    # reach further than the physical canthus; release at the free end.
    inner,_=curve('upper')
    outer,w=curve('upper_top')
    q=span(t,-.02,.05)*span(t,1.084,.994)
    floor=(1.-q)*inner+q*(top-.28)
    crest=np.maximum(outer,top+1.04*q)
    hi=w*span(y,crest+.124,crest-.124)*span(y,floor-.13,floor+.13)
    # Secondary nib hugs the entire top rim. Release a fine tip toward the
    # nose without leaving the angular photographic cut through the ink.
    nip=span(t,.014,.17)*span(t,.55,.42)
    nib=span(y,top-.23,top-.09)*span(y,top+1.43*nip+.06,top+1.43*nip-.11)
    hi=np.maximum(hi,nib*span(nip,0.,.15))
    fall,w=curve('lower')
    z=span(t,.20,.36)*span(t,.82,.682)
    fall=np.minimum(fall,low-.24*z)
    lo=w*span(y,fall-.225,fall+.02)*span(y,low+.34,low-.02)
    lay(c,rgb('wine'),np.maximum(hi,lo))
    lay(c,rgb('dark_wine'),.61*line(y-top,.178,.09)*hi*q)


def skin(plan,u,v,rgb,cast):
    data=plan['design']
    x,y,front=face_xy(data,u,v)
    D=data['axes']['spacing']
    w=abs(x)
    c=pigment(rgb('skin'),u)
    if cast:
        shade=cast(x*D,y*D)
        # A neutral shadow in the shared skin chart is trustworthy on the
        # fixed forehead and bridge, never across a closing painted lid.
        static=np.maximum(span(y,.32,.525),span(w,.255,.123))
        lay(c,[.65,.29,.43],.50*front*static*span(shade,.05,.93))
    # Keep the paired cheek planes graphic: soft edge but no balloon shading.
    blush=np.hypot((w-.495)/.181,(y+.403)/.179)
    lay(c,rgb('cheek'),.92*front*span(blush,1.102,.759))
    for k in ('nose','mouth'):
        a,b=np.array(data['face_ink'][k])/D
        if k=='nose':
            area=((x-a)/.051)**2+((y-b)/.038)**2
            lay(c,[.99,.62,.71],.21*front*np.exp(-area))
        else:
            width=(x-a)/.015
            lay(c,rgb('skin_ink'),front*line(y-b+.0035*width,.0063,.0022)*span(abs(width),.98,.35))
    # Strokes only on anterior skin. The swept forelock will truly occlude.
    a=(w-.32)/.45
    path=.497+.049*np.sin(a*np.pi)-.057*a
    press=span(a,-.061,.18)*span(a,1.04,.72)
    lay(c,rgb('hair'),.96*front*line(y-path,.001+.014*press,.003)*press)
    for k,r in plan['eyes'].items():
        use=(front>.01)&(r['globe']['side']*x>0.)&(w<1.)&(y>-.31)&(y<.36)
        if use.any():
            buff=c[use]
            _lash(buff,x[use]*D,y[use]*D,data,k,r,rgb)
            c[use]=buff
    use=(front>.01)&(x<-.12)&(x>-.81)&(y>-.84)&(y<-.24)
    if use.any():
        buff=c[use]
        _stitch(buff,x[use]*D,y[use]*D,data['patch'],rgb)
        c[use]=buff
    return c


def iris(data,side,u,v,rgb,eye,ri,rp):
    x,y,r,a=polar(u,v,eye,ri)
    c=pigment(rgb('white'),u)
    lay(c,[.75,.56,.71],.22*span(y,.24,.94)*span(a,1.4,.85))
    inside=(r<=1.)&(a<np.pi*.5)
    x,y,r=x[inside],y[inside],r[inside]
    col=pigment(rgb('iris_'+side),r)
    lay(col,[.95,.34,.76],.27*span(y,.38,.64))
    lay(col,[1.,.81,.99],.21*span(y,-.47,-.72))
    lay(col,rgb('wine'),.89*span(r,.939,.966))
    # Two round-ended diagonal bars share a single outlined boundary.
    # Correct the designed diagonal in local artwork space, not by camera.
    t=abs(x)*abs(eye.mount[2])*ri/rp
    z=abs(y)*ri/rp
    j=np.clip((t+z)*.5,0.,.658)
    d=np.hypot(t-j,z-j)
    lay(col,[.43,.28,.47],.78*span(d,.529,.487))
    lay(col,rgb('petal_'+side),span(d,.451,.384))
    c[inside]=col
    return c
