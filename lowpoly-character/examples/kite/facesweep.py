"""Neutral Kite face sections. Compare geometric support, not drawings or pixels.

python -B facesweep.py PLAN_A GLB_A PLAN_B GLB_B --out NEW_FOLDER
No fitted camera, image processing, mesh edits or style threshold.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

from reproject import Study, neutral, read, save, section
from audit import SKIN


LEVELS = (.30, .45, .55, .65, .735, .80, .86, .91, .95)
ALPHA = np.linspace(0., 90., 181)
STEP = np.radians(ALPHA[1])
LABELS = ('A', 'B')


def load(plan, glb):
    """Evaluate frame 1 in head-local coordinates, retaining the actual GLB triangles."""
    study = Study(read(plan), glb)
    if study.errors:
        raise ValueError(f'Invalid delivered study: {study.errors}')
    origin, D = neutral(study)
    xyz, triangles = study.get(1)[2][study.face_id]
    skin = triangles[study.bits == SKIN]
    p = (xyz-origin)/D
    used = np.unique(skin)
    chin = float(p[used,1].min())
    if not chin < 0:
        raise ValueError('Missing a chin below the neutral eye line')
    cuts, outlines = {}, {}
    for q in LEVELS:
        y = q*chin
        segments,_ = section(p, skin, [0.,1.,0.], y)
        # section uses half-open crossings. Add exactly on-plane vertices for
        # tangent vertices, edges or flat patches not assigned a line segment.
        on = used[p[used,1] == y]
        points = np.vstack((segments.reshape(-1,3),p[on]))[:,[0,2]]
        if not len(segments):
            raise ValueError(f'No exterior skin section at q={q}')
        cuts[q] = np.unique(points, axis=0)
        outlines[q] = segments[:,:,[0,2]]
    # Compare topology independent of UV splits and exported primitive order.
    faces = np.sort(study.bind[skin],axis=1)
    faces = faces[np.lexsort(faces.T)]
    return dict(meta=dict(origin_U=origin, D_U=D, eye_to_chin_D=-chin,
                          meters_per_unit=study.unit, skin_triangles=len(skin)),
                cuts=cuts, outlines=outlines, face=xyz[study.ordered], topology=faces,
                rim=np.vstack([xyz[study.aperture[k]].reshape(-1,3) for k in ('R','L')]))


def support(points, side):
    """One yaw branch, from the frontal limit to the profile. Coordinates in D.

    For alpha=abs(yaw), normal n=(side*cos(alpha),sin(alpha)) selects the
    forward-facing silhouette end C. Opposite normal -n selects J. The two
    branches approach opposite F contacts at zero and must not be differenced
    across that swap. A linear functional on a segment attains its maximum
    at an endpoint, so no resampling of the cut or angular hull fit is needed.
    """
    c,s = np.cos(np.radians(ALPHA)),np.sin(np.radians(ALPHA))
    c[-1] = 0.
    n = np.column_stack((side*c,s))
    tangent = np.column_stack((-side*s,c))
    result = {}
    for k,sign in (('C',1.),('J',-1.)):
        scores = (sign*n)@points.T
        h = scores.max(axis=1)
        # At an exact support edge choose the outgoing contact; at the last
        # sample use the incoming one. This tie rule does not change h.
        slopes = (sign*tangent)@points.T
        slopes[-1] *= -1
        eps = 32*np.finfo(float).eps*max(1.,float(np.max(abs(points))))
        index = np.argmax(np.where(scores >= h[:,None]-eps,slopes,-np.inf),axis=1)
        result[k] = h
        result[k+'_x'],result[k+'_z'] = points[index].T
    result['width'] = result['C']+result['J']
    result['x_min'] = -result['J'] if side>0 else -result['C']
    result['x_max'] = result['C'] if side>0 else result['J']
    depth = tangent@points.T
    result['z_min'],result['z_max'] = depth.min(axis=1),depth.max(axis=1)
    return result


def events(points, label, q):
    """All hull edge normals, including contact switches between yaw samples.

    At a supporting edge e, the derivative of the support changes by |e|
    per radian because the derivative of the unit normal is a unit tangent.
    The contact may jump even though the silhouette position is continuous.
    """
    hull = points[ConvexHull(points).vertices]
    for a,b in zip(hull,np.roll(hull,-1,axis=0)):
        ex,ez = b-a
        nx,nz = ez,-ex                 # outward normal of a CCW edge
        side = 1 if nx>=0 else -1
        yaw = float(np.degrees(np.arctan2(side*nz,side*nx)))
        role = 'C' if nz>0 else 'J' if nz<0 else 'F'
        yield dict(study=label,q=q,yaw_deg=yaw,role=role,
                   boundary=abs(yaw) in (0.,90.),
                   x1_D=a[0],z1_D=a[1],x2_D=b[0],z2_D=b[1],
                   slope_jump_D_per_rad=float(np.linalg.norm(b-a)))


def peak(values, angles):
    i = int(np.argmax(abs(values)))
    return dict(absolute=float(abs(values[i])),signed=float(values[i]),yaw_deg=float(angles[i]))


def continuity(branch, side):
    """Signed sweep diagnostics. Derivatives below use increasing |yaw| in radians."""
    angles = ALPHA*side
    mid = (angles[1:]+angles[:-1])/2
    data = {}
    for name in ('C','J','width'):
        h = branch[name]
        # Remove the exact rotation of one fixed point. A stationary support
        # contact would give zero here, even on a curved sinusoidal trace.
        turn = (h[2:]+h[:-2]-2*np.cos(STEP)*h[1:-1])/np.sin(STEP)
        item = dict(max_step_D=peak(np.diff(h),mid),
                    slope_D_per_rad=peak(np.diff(h)/STEP,mid),
                    slope_excursion_D_per_rad=peak(turn,angles[1:-1]))
        if name != 'width':
            jump = np.hypot(np.diff(branch[name+'_x']),np.diff(branch[name+'_z']))
            item['contact_step_D'] = peak(jump,mid)
        data[name] = item
    return data


def compare(first, second):
    pair = first,second
    meta = [m['meta'] for m in pair]
    D = meta[0]['D_U']
    # Transport allowance for float32 positions, skinning, origin subtraction
    # and ruler normalization. Not an artistic threshold or a display pixel.
    extent = max(1.,*(float(np.max(abs(m['face'])))/D for m in pair))
    tol = 16*np.finfo(np.float32).eps*extent
    same = (first['face'].shape==second['face'].shape and
            np.array_equal(first['topology'],second['topology']))
    yz = np.max(abs(second['face'][:,1:]-first['face'][:,1:]))/D if same else None
    # Use existing ordered aperture bindings and centreline vertices, never
    # a guessed eye bounding box or points classified by rendered colour.
    centre = abs(first['face'][:,0]-meta[0]['origin_U'][0])<=D*tol
    mid = np.max(abs(second['face'][centre]-first['face'][centre]))/D if same and centre.any() else None
    rim = np.max(abs(second['rim']-first['rim']))/D if second['rim'].shape==first['rim'].shape else None
    guards = dict(tolerance_D=float(tol),same_skin_topology=bool(same),
                  centreline_change_D=mid,aperture_change_D=rim,
                  same_units=meta[0]['meters_per_unit']==meta[1]['meters_per_unit'],
                  ruler_drift_D=abs(meta[1]['D_U']-D)/D,
                  origin_drift_D=np.linalg.norm(meta[1]['origin_U']-meta[0]['origin_U'])/D,
                  section_drop_drift_D=abs(meta[1]['eye_to_chin_D']-meta[0]['eye_to_chin_D']),
                  max_vertex_yz_change_D=yz, front_D=0., profile_D=0.)
    rows,switches,sections = [],[],[]
    for q in LEVELS:
        info = dict(q=q, branches={})
        sections.append(info)
        for label,mesh in zip(LABELS,pair):
            points = mesh['cuts'][q]
            edges = sorted(events(points,label,q),key=lambda e:e['yaw_deg'])
            switches.extend(edges)
            info[label] = dict(y_D=-q*mesh['meta']['eye_to_chin_D'],points=len(points),
                               max_switch=max(edges,key=lambda e:e['slope_jump_D_per_rad']))
        for side in (-1,1):
            a,b = [support(m['cuts'][q],side) for m in pair]
            delta = {k:b[k]-a[k] for k in a}
            guard = {}
            for name,i in (('front_D',0),('profile_D',-1)):
                guard[name] = max(abs(delta[k][i]) for k in ('x_min','x_max','width'))
                guards[name] = max(guards[name],guard[name])
            for label,branch in zip(LABELS,(a,b)):
                info[label]['F_plus' if side>0 else 'F_minus'] = [
                    branch['C_x'][0],branch['C_z'][0]]
            info['branches'][str(side)] = dict(guards=guard,
                A=continuity(a,side),B=continuity(b,side),
                peak_delta_D={k:peak(delta[k],side*ALPHA) for k in ('C','J','width','x_min','x_max')})
            # At zero put F+ in C's fields, F- in J's. Save only one zero row.
            for i in (range(len(ALPHA)-1,0,-1) if side<0 else range(len(ALPHA))):
                row = dict(q=q,yaw_deg=side*ALPHA[i],C_role='C' if i else 'F+',
                           J_role='J' if i else 'F-')
                for key,values in (('A',a),('B',b),('d',delta)):
                    row.update({f'{key}_{k}_D':v[i] for k,v in values.items()})
                rows.append(row)
    guards['ok'] = bool(same and guards['same_units'] and mid is not None and rim is not None and max(
        guards[k] for k in ('ruler_drift_D','origin_drift_D','section_drop_drift_D','centreline_change_D','aperture_change_D',
                            'max_vertex_yz_change_D','front_D','profile_D'))<=tol)
    peaks = {}
    for key in ('C','J','width'):
        field = 'd_'+key+'_D'
        winner = max(rows,key=lambda r:abs(r[field]))
        peaks[key] = dict(q=winner['q'],yaw_deg=winner['yaw_deg'],signed_D=winner[field])
    report = dict(schema='kite.face-sweep/1',frame=1,step_deg=ALPHA[1],
                  A=meta[0],B=meta[1],guards=guards,peaks=peaks,sections=sections,
                  limits=[
        'Exact horizontal triangle cuts. q is the fraction of the measured eye-to-chin drop.',
        'Orthographic geometric supports only. No photo error, visibility score or style pass.',
        'F+ and F- are maximum and minimum frontal X contacts. Nonzero yaw branches swap sides.',
        'C=max(sign(yaw)*screenX); J=max(-sign(yaw)*screenX). Width=C+J. Contacts x,z are local.',
        'x_min/max and z_min/max are signed in the camera frame. d means B minus A, in measured D.',
        'Step diagnostics use interval mid-angles, never a cross-zero contact swap. Slopes use |yaw|.',
        'For step h radians, excursion at i is (s[i+1]+s[i-1]-2 cos(h) s[i])/sin(h). It cancels one fixed contact.',
        'Exact switch CSV: tied hull endpoints and slope jump, not a break in width. Boundary rows are ties.',
        'Floating guard = 16 float32 eps times face extent in D. Compare rulers, XYZ centreline and rim bindings, YZ and frontal/profile supports.'
    ])
    return rows,switches,report


def plot(rows, path):
    """Matched panel scales; never normalize by each strip's own peak change."""
    colors = ('#B84C34','#DE8334','#9A8819','#529247','#00807F','#2176AB','#4553A0','#835290','#AA4D78')
    paper,ink,muted = '#F6F2EA','#18313B','#556A70'
    shape,aa = (1960,1376),2
    image = Image.new('RGB',tuple(aa*v for v in shape),paper)
    draw = ImageDraw.Draw(image)
    def text(x,y,s,n=19,tone=ink,anchor='lm'):
        draw.text((x*aa,y*aa),s,font=ImageFont.load_default(size=n*aa),fill=tone,anchor=anchor)
    def line(xy,color,width=2):
        draw.line([tuple(v) for v in aa*np.asarray(xy)],fill=color,width=round(width*aa),joint='curve')
    def table(key):
        return np.array([r[key] for r in rows]).reshape(len(LEVELS),-1)
    angles = table('yaw_deg')[0]
    span = max(float(np.max(abs(table('d_'+k+'_D')))) for k in ('C','J','width'))
    radius = max(1.e-5,span*1.1)
    top = np.ceil(max(table('A_width_D').max(),table('B_width_D').max())*4)/4
    text(55,52,'F1   /   FACE SUPPORT THROUGH YAW',40)
    text(1905,52,'NEUTRAL SKIN    +    ORTHOGRAPHIC    /    NOT IMAGE ERROR',20,muted,'rm')
    text(55,114,'q    eye to chin',20)
    for i,(q,color) in enumerate(zip(LEVELS,colors)):
        x = 260+183*i
        line([(x,114),(x+45,114)],color,4)
        text(x+59,114,f'{q:g}',21,color)
    for index,(name,key) in enumerate((('Width  /  B in colour, A dashed','width'),
                                      ('Width change  /  B - A','width'),
                                      ('C   forward-side change  /  B - A','C'),
                                      ('J   rear-side change  /  B - A','J'))):
        x,y = 157+(index%2)*956,243+(index//2)*540
        w,h = 758,374
        lo,hi = (-radius,radius) if index else (0.,top)
        X = lambda v:x+(v+90)*w/180
        Y = lambda v:y+(hi-v)*h/(hi-lo)
        text(x,y-51,name,24)
        text(x+w,y-49,'D',18,muted,'rm')
        for v in np.linspace(lo,hi,5):
            j = Y(v)
            line([(x,j),(x+w,j)],'#C5CCCB' if v else '#77898A',1.3)
            text(x-13,j,f'{v:.4g}',17,muted,'rm')
        for a in range(-90,91,30):
            i = X(a)
            line([(i,y),(i,y+h)],'#DFDCD5' if a else '#9AA9A9',1.3)
            text(i,y+h+25,str(a),18,muted,'mm')
        values = table(('d_' if index else 'B_')+key+'_D')
        for series,col in zip(values,colors):
            pts = np.column_stack((X(angles),Y(series)))
            if index>1:
                # No artificial segment between contacts of opposite sides.
                line(pts[angles<0],col,2.4)
                line(pts[angles>=0],col,2.4)
            else:
                line(pts,col,2.4)
        if not index:
            for series in table('A_width_D'):
                pts = np.column_stack((X(angles),Y(series)))
                for i in range(0,len(pts)-1,8):
                    line(pts[i:i+5],ink,1.2)
    line([(55,1255),(1905,1255)],muted,1)
    text(57,1292,'Horizontal: signed yaw (degrees). Height: eye-spacing units D. C and J switch physical sides at 0 degrees; F contacts are in the report.',20)
    text(57,1338,f'Largest absolute support or width change: {span:.7g} D.  This is a comparison of geometry only, not a new view of an original drawing.',19,muted)
    image.resize(shape,Image.Resampling.LANCZOS).save(path)


def loci(pair, rows, report, path):
    """Contact positions on real XZ cuts, not a reconstructed silhouette from samples."""
    size,aa = (1840,1630),2
    paper,ink = '#F6F2EA','#18313B'
    colors = {'C':'#BA442E','J':'#067B79','F':'#8058A3'}
    image = Image.new('RGB',tuple(aa*v for v in size),paper)
    draw = ImageDraw.Draw(image)
    def text(x,y,s,n=19,tone=ink,anchor='lm'):
        draw.text((aa*x,aa*y),s,fill=tone,anchor=anchor,font=ImageFont.load_default(size=aa*n))
    def line(points,color,w=1):
        draw.line([tuple(t) for t in aa*np.asarray(points)],fill=color,width=round(w*aa))
    text(48,47,'F1   /   SECTION CONTACTS',37)
    text(1792,47,'Head X right, Z up. Equal XZ scale within each cell; zoom varies by cut.',20,ink,'rm')
    text(48,104,'A    grey      /      B    ink',20)
    text(395,104,'F   frontal extrema',20,colors['F'])
    text(675,104,'C   forward end',20,colors['C'])
    text(960,104,'J   rear end',20,colors['J'])
    text(1792,104,'B contacts every 10 deg, both yaw signs',19,ink,'rm')
    for j,(q,info) in enumerate(zip(LEVELS,report['sections'])):
        x,y = 47+590*(j%3),151+464*(j//3)
        line([(x,y),(x+552,y)],'#C6CCCA')
        p = np.vstack([m['cuts'][q] for m in pair])
        centre = (p.min(axis=0)+p.max(axis=0))/2
        span = np.ptp(p,axis=0)
        scale = min(510/span[0],334/span[1])
        def pixel(t):
            return [x+276,y+222]+(np.asarray(t)-centre)*[scale,-scale]
        text(x+6,y+29,f'q = {q:.3f}',22)
        text(x+546,y+29,f'Frame width {510/scale:.3f} D',17,ink,'rm')
        line(pixel([[0,p[:,1].min()],[0,p[:,1].max()]]),'#DDDBD5')
        for mesh,color,width in zip(pair,('#AFB6BA',ink),(4,1.4)):
            for segment in pixel(mesh['outlines'][q]):
                line(segment,color,width)
        event = info['B']['max_switch']
        color = colors[event['role']]
        a,b = pixel([[event['x1_D'],event['z1_D']],[event['x2_D'],event['z2_D']]])
        length = np.linalg.norm(b-a)
        for k in np.arange(0.,length,10.):
            line([a+(b-a)*k/length,a+(b-a)*min(k+5,length)/length],color,1.9)
        for r in rows:
            if r['q']!=q or r['yaw_deg']%10:
                continue
            for key in ('C','J'):
                u,v = pixel((r['B_'+key+'_x_D'],r['B_'+key+'_z_D']))
                symbol = draw.ellipse if r['yaw_deg'] else draw.rectangle
                color = colors[key] if r['yaw_deg'] else colors['F']
                symbol(tuple(aa*np.array([u-3.8,v-3.8,u+3.8,v+3.8])),fill=color)
        text(x+276,y+428,'B  /  %s tie at %+.2f deg: %.4f D'%(event['role'],event['yaw_deg'],
             event['slope_jump_D_per_rad']),18,ink,'mm')
    line([(48,1555),(1792,1555)],ink)
    text(48,1592,'Dashes join the largest tied contact pair in B. A jump in contact is not a discontinuity in width or a measured artwork mismatch.',20)
    image.resize(size,Image.Resampling.LANCZOS).save(path)


def write_csv(path,rows):
    with path.open('x',encoding='utf8',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('plan_A','glb_A','plan_B','glb_B'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('Choose a new output folder')
    pair = load(args.plan_A,args.glb_A), load(args.plan_B,args.glb_B)
    rows,switches,report = compare(*pair)
    out = args.out
    out.mkdir(parents=True)
    write_csv(out/'sweep.csv',rows)
    write_csv(out/'contacts.csv',switches)
    save(out/'sweep.json',report)
    plot(rows,out/'sweep.png')
    loci(pair,rows,report,out/'loci.png')
    print(len(rows),'width samples;',len(switches),'support edges.')
    print('Max frontal and profile support changes: %.7g D, %.7g D' %
          (report['guards']['front_D'],report['guards']['profile_D']))
    if not report['guards']['ok']:
        raise SystemExit('A/B isolation failed; inspect sweep.json before comparing.')


if __name__=='__main__':
    main()
