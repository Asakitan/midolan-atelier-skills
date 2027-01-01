"""Gentian. No pasted marks or lighting on hair; pressure and iris in local UV."""
import numpy as np
from charbuild.nib import span, line, lay, pigment, face_xy, polar
from charfit.marks import unpack


def occluder(name):
    return name.startswith(('Coif','Fringe','Wisp','Plume','Tile'))


def skin(plan,u,v,rgb,cast):
    data=plan['design']
    x,y,front=face_xy(data,u,v)
    w=abs(x)
    D=data['axes']['spacing']
    c=pigment(rgb('skin'),u)
    # A jaw plane before the edge; a small separate shade under the bangs.
    e=abs(u-.5)
    bottom=span(e,.142+.052*span(y,-.95,-.59),.155+.052*span(y,-.95,-.59))
    lay(c,rgb('veil'),.45*bottom*span(y,-.30,-.62))
    if cast:
        occlusion=cast(x*D,y*D)*front
        lay(c,[.75,.41,.48],.30*span(occlusion,.03,.97))
    spot=((w-.58)/.245)**2+((y+.215)/.126)**2
    lay(c,[1.,.52,.59],.15*front*np.exp(-spot))
    hatch=np.mod(w+.25*y+.04,.037)
    lay(c,[.93,.34,.42],.19*front*span(spot,.61,.2)*line(hatch-.018,.002,.0025))
    nose,mouth=[np.asarray(data['face_ink'][k])/D for k in ('nose','mouth')]
    a,b=x-nose[0],y-nose[1]
    lay(c,[1.,.60,.59],.28*front*np.exp(-((a/.051)**2+(b/.068)**2)))
    lay(c,rgb('skin_ink'),.68*front*line(a-.10*b,.004,.003)*span(abs(b),.019,.004))
    a,b=x-mouth[0],y-mouth[1]
    m=abs(a)/.052
    lip=b+.014*m*m-.0017*np.sin(m*np.pi)
    lay(c,[.88,.53,.55],.26*front*line(lip+.009,.011,.007)*span(m,1.,.52))
    lay(c,rgb('skin_ink'),.94*front*line(lip,.004+.002*m,.0024)*span(m,1.1,.78))
    # Two narrow brows at different angles; ink ends at the temple.
    t=(w-.302)/.505
    angle=np.where(x<0.,.021,.005)
    arc=.375+.043*4*t*(1.-t)+angle*(.5-t)
    weight=span(t,-.01,.18)*span(t,1.,.63)
    lay(c,[.26,.32,.43],.88*front*line(y-arc,.002+.008*weight,.003)*weight)
    path=.227+.049*4*t*(1.-t)+.025*(.4-t)
    lay(c,[.69,.42,.48],.61*front*line(y-path,.004,.0035)*weight)
    for tag,rec in plan['eyes'].items():
        eye,lids,_,_=unpack(rec)
        mask=(front>.003)&(eye.side*x>0.)&(w<1.)&(y>-.25)&(y<.36)
        if not mask.any():
            continue
        use=c[mask]
        _wedge(use,w[mask]*D,y[mask]*D,eye,lids,data['ink'])
        c[mask]=use
    return c


def _wedge(c,x,y,eye,lids,width):
    """A broken, swept nib on skin in the rest chart, not a floating decal."""
    a,b=eye.corners
    w=eye.side*(b[0]-a[0])
    t=(x-abs(a[0]))/w
    u=np.linspace(0.,1.,513)
    arc=eye.lids(u,**lids)
    top=np.interp(t,u,arc[0,:,1])
    low=np.interp(t,u,arc[1,:,1])
    def band(t0,t1,lo,hi,aa):
        return span(t,t0-.004,t0+.004)*span(t,t1+.004,t1-.004)*span(y,lo-aa,lo+aa)*span(y,hi+aa,hi-aa)
    ink=[.065,.048,.09]
    nib=width*(.23+.86*span(t,-.06,.44)+.17*span(t,.62,.86))
    paths=band(-.014,.94,top-.22,top+nib,.10)
    # One rising sweep; a downward point returns to the lower rim.
    q=np.clip((t-.69)/.47,0,1)
    h1=np.interp(.69,u,arc[0,:,1])
    tail=b[1]+.98*width
    outer=(1-q)*(h1+1.12*width)+q*tail-.37*np.sin(q*np.pi)
    # Join to the outer mark progressively, so pressure does not create a step.
    a0=span(t,.69,.89)
    high=(1.-a0)*(top+nib)+a0*outer
    start=b[1]-.89*width
    bot=start+(tail-start)*np.clip((t-.94)/.22,0,1)**.85
    bot=np.minimum(np.where(t>.94,bot,top-.16),np.where(t<1.,top-.1,bot))
    paths=np.maximum(paths,band(.68,1.16,bot,high,.095))
    q=np.clip((t-.946)/.108,0,1)
    end=np.interp(.958,u,arc[1,:,1])
    hook=band(.946,1.054,end+(b[1]-end)*q**1.25,
              np.where(t>.97,high-.36*width,low+.055+.65*width*q),.10)
    paths=np.maximum(paths,hook)
    for start,sweep,rise,base in ((.701,.112,1.52,1.00),(.859,.09,1.45,1.14)):
        s=np.clip((y-np.interp(start,u,arc[0,:,1]))/(width*rise),0,1)
        # Taper each point in the direction of the upper lid.
        tick=line((t-start)-s*s*sweep,.043*(1.-s)**.78,.0045)
        tick*=span(s,.31,.5)*span(s,1.,.97)*span(y,b[1]+base*.37,b[1]+width)
        paths=np.maximum(paths,tick)
    lay(c,[.8,.474,.51],.34*span(t,.27,.68)*span(abs(y-low),.37,.07)*span(t,1.,.98))
    lay(c,ink,paths)


def iris(data,side,u,v,rgb,eye,ri,rp):
    x,y,r,a=polar(u,v,eye,ri)
    c=pigment(rgb('white'),u)
    lay(c,[.80,.78,.85],.53*span(y,.14,.67)*span(a,1.03,.62))
    inside=(r<=1.) & (a<np.pi*.5)
    x,y,r=x[inside],y[inside],r[inside]
    d=pigment([.50,.765,.985],r)
    # Crisp shelves, bright blue water and an ink-blue outer rim.
    t=y-.105*x*x
    lay(d,[.34,.609,.894],span(t,-.21,.45))
    lay(d,[.193,.344,.556],.58*span(t,.335,.368))
    lay(d,[.75,.902,1.],.81*span(t,-.46,-.81))
    lay(d,[.963,.989,1.],.47*span(t,-.762,-.805)*span(abs(x),.52,.24))
    az=np.arctan2(y,x)
    dash=np.cos(az*29.+.66*np.sin(9.*az))
    lay(d,[.86,.971,1.],.25*span(dash,.58,1.)*span(r,.4,.7)*span(r,.91,.72)*span(y,-.11,-.36))
    lay(d,[.234,.452,.78],.42*line(r-.829,.012,.012))
    lay(d,rgb('deep'),span(r,.913,.952))
    lay(d,[.28,.495,.76],.72*span(-y,.28,.93)*span(r,.939,.957))
    q=np.hypot((x-.005)*1.32,(y+.017)*.89)
    lay(d,[.034,.158,.30],span(q,rp/ri+.022,rp/ri-.017))
    lay(d,[.31,.638,.88],.47*span(q,.210,.162)*span(-y,.09,.196))
    for cx,cy,rx,ry,f in ((-.053,.182,.086,.135,1.),(-.166,.365,.026,.036,.89),(.386,-.39,.027,.033,.78)):
        d0=np.hypot((x-cx)/rx,(y-cy)/ry)
        lay(d,[1.,1.,1.],f*span(d0,1.08,.86))
    c[inside]=d
    return c
