"""Kite's two orthographic paper views. Construction precedes surface fitting."""
import json
import numpy as np
from charfit.camera import Camera
from charfit.marks import unpack
from charfit.strokes import guide, envelope
from charfit.volumes import loft, measure_sections

INK='#222033'
GREY='#69708A'
ROSE='#BC6370'
GREEN='#09736F'


def relief(x,y,registration=None):
    if registration is not None:
        rows=np.asarray(registration['ridge'])
        amplitude=np.interp(y,rows[:,0],rows[:,1])
        radius=np.interp(y,rows[:,0],rows[:,2])
        return amplitude*np.exp(-(x/radius)**2)
    return (5.2*np.exp(-((x/6.0)**2+((y+15.2)/6.45)**2))
            + 2.9*np.exp(-((x/6.8)**2+((y+6.)/16.)**2))
            + 1.45*np.exp(-((x/12.)**2+((y+30.)/4.)**2)))


def constraints(plan):
    """Keep physical guide stations, landmarks and the neutral eye model together."""
    design=plan['design']
    shape={key:design[key] for key in ('lash_pen','brow_plane','orbital_fan','paint_guard','brow_lift','settle','diagonals') if key in design}
    return dict(**shape,schema='kite.draft/1',id=plan['id'],meters_per_unit=plan['meters_per_unit'],
                eyes=plan['eyes'],cornea_u=design['cornea_u'],profiles={k:design[k] for k in
                    ('head_sections','neck_sections','shoulder_sections')},
                guides=design['guides'],palette=design['palette'],
                calibration=design.get('calibration'),figure=design.get('figure'))


def draft(folder,plan,plate):
    """Use the same two principal scales; never shrink one head to suit the other."""
    from PIL import Image
    b=plate()
    palette={k:'#'+v for k,v in plan['design']['palette'].items()}
    fit=plan['design'].get('calibration')
    scale,cy=(2.61,551.) if fit else (2.82,513.)
    front=Camera(scale,(451.,cy))
    left=Camera(scale,(1268.,cy),yaw=-90.)
    g=plan['design']['guides']
    b.label(61,39,'KITE   /   THE PAPER CUT',49)
    b.label(1661,46,'02    BEFORE SURFACES',22,GREEN,'ra')
    b.label(1661,84,f'ORTHOGRAPHIC    /    {scale:.2f} PX PER U',18,GREY,'ra')
    b.path([[60,132],[1660,132]],2)
    for y in (0.,plan['design']['head_sections'][0][0],-94.):
        h=front.project([0.,y,0.])[1]
        b.path([[63,h],[1658,h]],1,'#D7DAD1')
        b.label(860,h-25,'Y = %.1f'%y,16,GREEN,'ma')

    def silhouette(cam,section,tint):
        stations=plan['design'][section]
        if fit and section=='neck_sections':
            stations=fit['neck']
        if fit and section=='shoulder_sections':
            stations=[]
            for h,r,f,a in plan['design']['figure']['torso'][::-1]:
                if h>240:
                    continue
                stations.append(np.asarray([135.-h,0.,(f+a)/2,2*r,(f-a)/2,(f-a)/2])*fit['unit_per_grid'])
        rings,_=loft(stations,48,subdivisions=8)
        y,x,z,w,a,d=measure_sections(rings).T
        if section=='shoulder_sections' and not fit:
            lift=.5*(plan['design']['head_sections'][0][0]-y[-1]-27.)
            t=(y-y[0])/(y[-1]-y[0])
            y=y+lift*t*t*(3.-2.*t)
        if cam is front:
            p,q=x-w*.5,x+w*.5
        else:
            p,q=-(z+a),-(z-d)
            if section=='head_sections':
                p-=relief(0.,y,fit)
        centre=np.array(cam.principal)
        lo=centre+cam.scale*np.column_stack((p,-y))
        hi=centre+cam.scale*np.column_stack((q,-y))
        edge=np.vstack((lo,hi[::-1],lo[0]))
        b.fill(edge,palette[tint])
        b.path(edge,1.6,INK)
        return rings

    def plane(xyz,k):
        if fit:
            xyz=np.array(xyz,dtype=float)
            xyz[:,0]*=.81
            xyz[:,1]*=.96
        poly=front.project(np.column_stack((xyz,np.zeros(len(xyz)))))
        b.fill(poly,palette[k])
        b.path(np.vstack((poly,poly[0])),1.65,INK)

    def lock(row):
        p,t,d=guide(row['stations'])
        # Paper breadth, not the complete sweep: choose which side of a flat
        # section is meant to face this view. Verify foreshortening in 3D.
        weight=.58 if row['id'].startswith(('Tuck','Plume','Under','Bob')) else .8
        lo,hi=envelope(front,p,np.maximum(d[:,1],weight*d[:,0]))
        q=np.vstack((lo,hi[::-1]))
        b.fill(q,palette[row['tint']])
        skip=int(.23*len(lo))
        for edge in (lo,hi):
            b.path(edge[skip:],1.55,INK)
        a,z=int(.32*len(lo)),int(.79*len(lo))
        b.stroke(.7*lo[a:z]+.3*hi[a:z],np.sin(np.linspace(0.,np.pi,z-a)),
                 1.15,GREY,row['id'])

    # Tapered back mass behind the jaw. This is an ink block, not a traced render.
    v=np.linspace(0,2*np.pi,181)
    rise=fit['keys']['hair_rise']*fit['unit_per_D'] if fit else 112.
    o=np.stack((92.*np.cos(v),.5*(rise-76.)+.5*(rise+76.)*np.sin(v),0.*v),1)
    b.fill(front.project(o),palette['hair'])
    b.path(front.project(o),1.9)
    for row in g:
        if row['layer']=='rear' and row['id'].startswith(('Bob','Flick','Plume','Under')):
            lock(row)
    silhouette(front,'neck_sections','skin')
    silhouette(front,'shoulder_sections','jacket')
    plane(np.array([(-25,-91),(25,-91),(0,-152)]),'white')
    for s in (-1,1):
        plane(np.array([(24,-90),(48,-102),(41,-109),(51,-110),(0,-159),
                        (0,-146),(9,-129)])*[s,1],'collar')
        if not fit:
            b.path(front.project([[86*s,-114,0],[93*s,-140,0],[94*s,-165,0]]),1.35,palette['linen'])
        if not fit:
            b.path(front.project([[55*s,-95,0],[91*s,-110,0]]),10,palette['collar'])
            for k in (72,78):
                b.path(front.project([[k*s,-98.-(k-72)*.45,0],[k*s,-106.-(k-72)*.45,0]]),5.7,palette['accent'])
        plane(np.array([(0,-87),(23,-77),(38,-99),(25,-116),(0,-96)])*[s,1],'white')
        plane(np.array([(0,-92),(5,-97),(17,-127),(13,-135),(0,-111)])*[s,1],'cloth')
    plane(np.array([(-8,-94),(0,-86),(8,-94),(0,-105)]),'cloth')
    b.dot(front.project([0,-90 if fit else -94,0]),5,palette['accent'])
    plane(np.array([(48,-126),(60,-129),(65,-124),(70,-129),(82,-126),(70,-134),
                    (65,-134),(65,-136),(60,-134)]),'accent')
    silhouette(front,'head_sections','skin')
    b.pair((0,0,1,1),plan,{},window=front)
    for s in (-1.,1.):
        x=np.linspace(15.,53.,70)
        a=1.-((x-34.)/19.)**2
        lift=plan['design'].get('brow_lift',0.)
        b.stroke(front.project(np.stack((s*x,18.+lift+4.3*a,0.*x),1)),
                 a**.5,2.56,INK,'brow')
    mx,my,mw=fit['mouth'] if fit else (0.,-30.4,5.)
    t=np.linspace(-1.,1.,45)
    b.stroke(front.project(np.stack((mx+mw*t,my+.5*t**2,0.*t),1)),
             1.-t**2,2.3,INK,'mouth')
    b.dot(front.project([.42,fit['nose_y'] if fit else -15.2,0]),1.53,ROSE)
    b.dot(front.project([51.,-16.,0]),1.49,INK)
    # Arrange roots behind the part rather than painting over the brow.
    dome=np.linspace(0,np.pi,100)
    upper=front.project(np.stack((83.*np.cos(dome),39.+(rise-39.)*np.sin(dome),0.*dome),1))
    b.fill(upper,palette['hair'])
    b.path(upper,1.7,INK)
    for row in g:
        if row['layer']=='fringe':
            lock(row)
    for i in range(2):
        b.path(front.project([[40,61.-6.5*i,0],[56,54.-6.5*i,0]]),7,palette['accent'])

    silhouette(left,'neck_sections','skin')
    silhouette(left,'shoulder_sections','jacket')
    silhouette(left,'head_sections','skin')
    for row in g:
        p,_,_=guide(row['stations'])
        if p[:,0].mean()<-12:
            continue
        key=row['layer']=='fringe'
        xy=left.project(p)
        b.stroke(xy,.15+.85*np.sin(np.linspace(0.,np.pi,len(p))),
                 3.45 if key else 2.5,GREEN if key else GREY,row['id']+' / side')
        b.dot(xy[-1],3.15,INK)
    eye,style,ri,rp=unpack(plan['eyes']['L'])
    for lid in eye.lids(np.linspace(0,1,90),**style):
        b.path(left.project(lid),3,INK)
    p=eye.center+eye.radius*np.stack((0.*v,np.sin(v),np.cos(v)),1)
    b.path(left.project(p),1.5,ROSE)
    b.path(left.project(eye.rim(eye.mount,ri)),4,ROSE)
    b.dot(left.project(eye.center),5,INK)
    nose=left.project([0.,fit['nose_y'],fit['origin'][2]+fit['keys']['nose_z']*fit['unit_per_D']]
                      if fit else [0.,-15.,78.])
    b.path([nose,nose+[-51,39]],1.7,ROSE)
    b.label(*nose+[-53,44],'nose relief',17,ROSE,'ma')
    b.path([[60,1023],[1660,1023]],2)
    b.label(60,1049,'01    DESIGN     /     frontal lines and local colour',21,GREEN)
    b.label(1660,1049,'02    SIDE RAILS    /    facial relief, near socket and lock directions',21,GREEN,'ra')
    b.label(60,1091,'Design sketches.  Validate overlaps, the collar cut and facial relief against the finished geometry.',17,GREY)
    b.im.resize((1720,1140),Image.Resampling.LANCZOS).save(folder/'draft.png')
    data=constraints(plan)
    data['cameras']=[vars(cam) for cam in (front,left)]
    data['strokes']=b.pens
    (folder/'draft.json').write_text(json.dumps(data,allow_nan=False)+'\n',encoding='utf8')
