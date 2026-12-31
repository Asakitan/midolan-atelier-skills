"""Two paper poses of Kite. Input is fitted paper stations, not posed mesh vertices.

Call draw(plan['design']['figure'], marks, records, new_folder). Each station
is [x, v down, z forward]. The shoulder and wrist are not cloth measurements.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kite_figure import Study, smooth, PAPER, INK, MEASURE, NOTE, PRIOR, STITCH, S, ZOOM

SIZE = (2240, 1632)
CENTRES = (345, 866, 1400, 1921)
TOP = 155
NECK = np.array([0., 173.75])
SIDES = ('R', 'L')


def direction(q):
    length = np.linalg.norm(q)
    if length < 1.e-6:
        raise ValueError('End-on limb: draw a separate axial view')
    return q/length


def normal(axis):
    return np.array([axis[1], -axis[0]])


class PoseBoard(Study):
    def __init__(self, figure):
        super().__init__(figure)
        self.image = Image.new('RGB',tuple(d*S for d in SIZE),PAPER)
        self.pen = ImageDraw.Draw(self.image)
        self.side = self.head_symbol = False
        self.signs = (-1,1)

    def map(self, q):
        p = np.asarray(q, float)
        if self.head_symbol:
            # A small expression glyph, deliberately separate from head calibration.
            x,v = p[...,0],p[...,1]
            turn = self.head_sin*26*np.clip(1-(x/54)**2,0,1)*np.clip((173.75-v)/24,0,1)
            p = self.eye_pos + np.stack((x+turn-26*self.head_sin,v-135),axis=-1)@self.roll.T
        return S*(p*ZOOM+[self.centre,TOP])

    def project(self, xyz):
        x,v,z = np.asarray(xyz, float).T
        return np.column_stack((self.cs*x+self.sn*(z-11),v))

    def depth(self, xyz):
        x,_,z = np.asarray(xyz, float).T
        return self.cs*(z-11)-self.sn*x

    def rings(self, name):
        # Orthographic support interval of an ellipse at each neutral paper row.
        v,r,f,b = np.asarray(self.inputs[name],float).T
        middle = self.sn*((f+b)/2-11)
        extent = np.hypot(self.cs*r, self.sn*(f-b)/2)
        return np.column_stack((v,middle-extent,middle+extent))

    def setup(self, code, marks, record):
        self.view = code
        yaw = marks['yaw_deg']
        self.cs,self.sn = np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
        self.target = {k:marks[k] for k in ('seam','ankles','hem_span')}
        self.torso = self.rings('torso')
        self.skirt = self.rings('skirt')
        v,lo,hi = self.skirt.T
        peak = (hi-lo).argmax()
        growth = np.clip((v-424)/(v[peak]-424),0,1)
        spread = (self.target['hem_span']-(hi-lo)[peak])/2
        correction = spread*growth**2*(3-2*growth)
        lo -= correction
        hi += correction
        self.crest = self.skirt[peak]
        self.projected,self.depths = {},{}
        for limb,count in (('arms',5),('lower',3)):
            stations = record[limb]['stations']
            self.projected[limb],self.depths[limb] = {},{}
            for side in SIDES:
                pts = np.asarray(stations[side],float)
                if pts.shape != (count,3) or not np.isfinite(pts).all():
                    raise ValueError(f'{code}/{limb}/{side}: expected {count} unrotated [x,v,z] stations')
                self.projected[limb][side] = self.project(pts)
                self.depths[limb][side] = self.depth(pts)
        self.eye_pos=np.asarray(record['cervical']['registered_center_B'])
        self.head_sin=np.sin(np.radians(record['aim'][0]))
        tilt=record['aim'][2]
        cs,sn = np.cos(np.radians(tilt)),np.sin(np.radians(tilt))
        self.roll = np.array([[cs,-sn],[sn,cs]])
        self.register[code] = dict(yaw_deg=yaw, stations_xv=self.projected, depth=self.depths,
                                   head_symbol_roll_deg=tilt, targets=self.target,
                                   paper_hem_addition_per_side=spread, seam_delta_xv={},
                                   stocking_delta_x={}, stocking_axis={})
        self.data = self.register[code]
        for side in SIDES:
            self.data['seam_delta_xv'][side] = self.projected['arms'][side][2]-self.target['seam'][side]

    def leg(self, side):
        # Carry neutral shank curvature on the new hip-knee-ankle chain. Only
        # the lateral component of a stocking proxy is comparable at its own v.
        sign = 1 if side=='L' else -1
        rest = np.array([self.inputs['joint'][k] for k in ('hip','knee','ankle')],float)
        rest[:,0] *= sign
        hip,knee,ankle = self.projected['lower'][side]
        base = self.project(rest)
        # Stop before the standing instep: the posed shoe owns the dorsum.
        sections = np.asarray(self.inputs['leg'],float)
        v,x,z,w,f,b = sections[sections[:,0]<rest[-1,1]].T
        frac = np.interp(v,rest[:,1],[0,1,2])
        centres = self.project(np.column_stack((sign*x,v,z)))
        centre = centres + np.column_stack([np.interp(frac,[0,1,2],u)
                         for u in (np.array([hip,knee,ankle])-base).T])
        half = np.hypot(self.cs*w,self.sn*(f-b)/2)
        # Blend only the top of the illustrated shoe. The neutral section just
        # above the ankle includes its instep; carrying that offset all the way
        # into the new tread would draw the same instep twice in the turned view.
        cuff = np.clip((v-(rest[-1,1]-24))/23,0,1)
        cuff = cuff*cuff*(3-2*cuff)
        centre[:,0] += cuff*(ankle[0]-centre[:,0])
        half += cuff*(11.5-half)
        centre = np.vstack((centre,ankle+[0,7]))
        half = np.r_[half,11.6]
        edge = np.column_stack((centre[:,1],centre[:,0]-half,centre[:,0]+half))
        l,r = self.outline(edge,'sock',STITCH if self.guides else 'ink_cloth')
        self.data['stocking_axis'][side] = centre
        tx,tv = self.target['ankles'][side]
        self.data['stocking_delta_x'][side] = np.interp(tv,centre[:,1],centre[:,0])-tx
        if not self.guides:
            a,b = (l,r) if sign>0 else (r,l)
            shade = np.interp(a[:,1],[570,640,750,810],[.30,.22,.07,.16])[:,None]
            self.patch(np.vstack((a,(a+shade*(b-a))[::-1])),'sock_fold',None)
            self.line(a,'ink_cloth')
        # Sole and strap are a drawing proposal relative to the solved ankle.
        dx = 43*self.sn-1.3*sign
        h = 861-self.inputs['joint']['ankle'][1]
        if abs(self.sn)<.1:
            toe = smooth([(-12,-3),(-10,4),(5,5),(12,-4),(14,10),(dx+15,21),
                          (dx+10,h-1),(dx-9,h-1),(dx-15,21),(-14,10),(-12,-3)])
        else:
            # The rolled tread and small heel are visible at the leftward turn.
            toe = np.vstack((smooth([(-14,-5),(-10,4),(4,5),(13,-4),(16,6),(15,h-3)]),
                             [(13,h),(4,h),(3,h-4),(-5,h-5)],
                             smooth([(dx+10,h-2),(dx+2,h),(dx-11,h-1),(dx-16,h-6),
                                     (dx-14,17),(-19,9),(-14,-5)])))
        self.patch(toe+ankle,'leather' if not self.guides else '#E5E3E4',STITCH if self.guides else 'ink_cloth')
        if not self.guides:
            self.line(ankle+np.array([(-12,-6),(12,-2)]),'boot',4.1)
            self.dot(ankle+[10*sign,-4],2,'accent')
            self.line(ankle+smooth([(dx-14,22),(dx-3,26),(dx+12,22)]),'gold_edge',1.1)
            self.line(ankle+np.array([[dx-8,17],[dx-2,16]]),'hair_dark',.9)

    def eye_mark(self,x,s):
        if self.view=='I00':
            self.line(smooth(np.array([[-9,0],[-1,3],[7,2],[12,-1]])*[s,1]+[x,135]),'lash',1.5)
            self.line(np.array([[8,1],[11,3]])*[s,1]+[x,135],'lash',1)
        else:
            super().eye_mark(x,s)

    def garment(self):
        edge = STITCH if self.guides else 'ink_cloth'
        self.patch([(-10,158),(10,158),(9,179),(16,195),(-16,195),(-9,179)],'skin',edge)
        self.outline(self.torso,'#E8EAED' if self.guides else 'midnight',edge)
        _,a,b = self.torso[-1]
        _,c,d = self.skirt[0]
        mid = (c+d)*.5
        belt = [(a-2,277),(b+2,277),(d+2,319),(mid+24*self.sn,323),(c-2,319)]
        self.patch(belt,'#DDE0E8' if self.guides else 'deep',edge)
        if not self.guides:
            # Visible decoration on the forward half of the paper sections.
            def cloth(q):
                x,v = np.asarray(q).T
                h,w,f,b = np.asarray(self.inputs['torso']).T
                width = np.interp(v,h,w)
                z = np.interp(v,h,(f+b)/2)+np.interp(v,h,(f-b)/2)*np.sqrt(np.maximum(0,1-(x/width)**2))
                return self.project(np.column_stack((x,v,z)))
            self.patch(cloth([(-22,197),(22,197),(0,255)]),'white')
            for s in (-1,1):
                def mark(q,ink):
                    self.patch(cloth(np.array(q)*[s,1]),ink)
                mark([(15,193),(37,211),(29,215),(35,219),(0,258),(4,239)],'collar')
                mark([(0,183),(13,176),(24,198),(15,210),(0,193)],'white')
                mark([(0,194),(7,199),(18,224),(12,218),(9,227),(0,203)],'cloth')
                for v in (255,267):
                    self.dot(cloth([(s*12,v)])[0],1.5,'accent')
            self.patch(cloth([(0,185),(7,192),(0,201),(-7,192)]),'cloth')
            self.dot(cloth([(0,192)])[0],2.3,'accent')
            self.patch(cloth([(14,236),(20,238),(23,234),(26,238),(31,236),(23,244)]),'accent','gold_dark')
            self.line(np.array(belt[:2])+[0,4],'gold_edge',1)
            self.line(np.array(belt[2:])-[0,4],'gold_edge',1)
        self.head_symbol = True
        if self.guides:
            q = np.linspace(0,2*np.pi,101)
            self.line(np.column_stack((54*np.sin(q),107+63*np.cos(q))),STITCH)
            self.line([(-38,135),(38,135)],STITCH)
            self.line([(0,48),(0,171)],STITCH)
        else:
            self.head()
        self.head_symbol = False

    def sleeve(self, side):
        sh,el,seam,wrist,tip = self.projected['arms'][side]
        upper = direction(el-sh)
        fore = direction(seam-el)
        a,b = normal(upper),normal(fore)
        edge = STITCH if self.guides else 'ink_cloth'
        # Ink a continuous taper around the bend; the seam is not a joint.
        def rail(s):
            return smooth([sh+9*s*a-6*upper, sh+14*s*a+14*upper,
                           .6*sh+.4*el+s*a*15, .21*sh+.79*el+s*a*16,
                           el+9*s*(a+b), .66*el+.34*seam+s*b*19,
                           .13*el+.87*seam+s*b*18,seam+s*b*15])
        l,r = rail(-1),rail(1)
        cap = smooth([r[0],sh-11*upper,l[0]])
        self.patch(np.vstack((l,r[::-1],cap)), '#EAEBEE' if self.guides else 'jacket',edge)
        if not self.guides:
            inner = .81*l+.19*r
            self.patch(np.vstack((l[3:],inner[:2:-1])),'deep',None)
            self.line(l,'ink_cloth')
            self.line((.19*l+.81*r)[5:-4],'midnight',1.9)
            self.line(smooth([el-8*fore+9*a,el+3*b,el+6*fore+8*b]),'crease',.94)
            self.line([sh-8*upper-8*a,sh-6*upper+8*a],'collar',5)
            for k in (-3,2):
                self.line([sh-9*upper+a*k,sh-4*upper+a*k],'accent',2.1)
        # Stylised glove, projected through wrist and longest tip. Individual
        # finger articulations and the exact cuff opening are not observations.
        hand = direction(tip-wrist)
        across = normal(hand)
        if side=='L':
            across *= -1
        t = np.linalg.norm(tip-wrist)
        def palm(x,u):
            return wrist+x*across+t*u*hand
        glove = smooth([palm(-7,0),palm(-10,.39),palm(-10,.72),palm(-8,.84),
                        palm(-6,.82),palm(-5,.92),palm(-3,.94),palm(-2,.928),
                        tip,palm(2,.98),palm(3,.925),palm(5,.94),palm(8,.92),
                        palm(9,.67),palm(11,.69),palm(13,.62),palm(11,.31),palm(8,0)])
        self.patch(glove,'white',edge,.7)
        for x,u in ((-6,.82),(-2,.928),(3,.925),(9,.67)):
            self.line([palm(x-.6,.5),palm(x,u)],STITCH,.52)
        if not self.guides:
            self.patch([palm(-8,.3),palm(-6,.69),palm(6,.58),palm(8,.28)],'linen',None)
        mouth = wrist+.34*(tip-wrist)
        out = direction(mouth-seam)
        n = normal(direction(.65*out+.35*fore))
        w = np.linspace(-1,1,71)
        bottom = mouth+29*w[:,None]*n+(3.5-6*w*w+1.1*np.cos(w*3*np.pi))[:,None]*out
        rim = np.vstack((seam-15*b,bottom,seam+15*b))
        self.patch(rim,'white',edge)
        if not self.guides:
            for f in (.19,.57,.79):
                k = round(f*70)
                start = seam+(f-.5)*28*b+out*3
                self.patch([start,bottom[k-3],bottom[k+4]],'linen',None)
                self.line([start,bottom[k]],'hair_dark',.62)
            self.line(bottom-3*out,'linen',1.6)
            self.line([seam-15*b,seam+15*b],'accent',1.65)

    def axes(self):
        # Do not move predicted nodes onto the source markers; expose residuals.
        upper = self.projected['arms']
        lower = self.projected['lower']
        self.line([upper[s][0] for s in SIDES],STITCH)
        self.line([lower[s][0] for s in SIDES],STITCH)
        self.line([NECK,[0,276],np.mean([lower[s][0] for s in SIDES],axis=0)],STITCH)
        self.dot(NECK,3,INK)
        for side in SIDES:
            tone = PRIOR if side=='L' else '#7B465C'
            side_sign = 1 if side=='L' else -1
            for q in (upper[side],lower[side]):
                self.line(q,tone,1.5)
                for pt in q:
                    self.dot(pt,3.3,tone)
                    self.dot(pt,1.5,PAPER)
            x,y = self.map(upper[side][0]+[20*side_sign,0])/S
            self.text(x,y,side,17,tone,'mm')
            for key,source in (('seam',upper[side][2]),('ankles',lower[side][2])):
                target = np.array(self.target[key][side])
                if key=='seam':
                    self.line([target,source],MEASURE,.84)
                    ring = np.linspace(0,2*np.pi,41)
                    mark = 6*np.column_stack((np.cos(ring),np.sin(ring)))
                else:
                    pos = target+[self.data['stocking_delta_x'][side],0]
                    self.dot(pos,2.2,tone)
                    mark = np.array([[-5,-5],[5,-5],[5,5],[-5,5],[-5,-5]])
                self.line(target+mark,MEASURE,1.49)
        v,a,b = self.crest
        self.line([(a,v),(b,v)],MEASURE,1.28)
        for x in (a,b):
            self.line([(x,v-5),(x,v+5)],MEASURE,1.25)
        self.text(self.centre+112,TOP+v*ZOOM-17,f"{self.target['hem_span']:.1f} u",16,MEASURE,'mm')

    def pair(self, index, marks):
        name = self.view
        for self.guides in (False,True):
            self.centre = CENTRES[2*index+int(self.guides)]
            title = 'AXES   /   TARGETS' if self.guides else ('GATHER   /   SHUT' if not index else 'CROSS   /   LEAN')
            self.text(self.centre,176,name+'     '+title,19,INK,'mm')
            for side in sorted(SIDES,key=lambda s:self.depths['lower'][s][-1]):
                self.leg(side)
            self.pleats()
            self.garment()
            for side in sorted(SIDES,key=lambda s:np.mean(self.depths['arms'][s][2:])):
                self.sleeve(side)
            if self.guides:
                self.axes()
        x = CENTRES[2*index]-232
        seam = [np.linalg.norm(self.data['seam_delta_xv'][s]) for s in ('L','R')]
        low = [self.data['stocking_delta_x'][s] for s in ('L','R')]
        self.text(x,1476,f"{name}   /   yaw {marks['yaw_deg']:+.2f} deg",19,INK)
        self.text(x+263,1476,'Seam L/R   %.1f / %.1f u'%tuple(seam),18,MEASURE)
        self.text(x+568,1476,'Stocking dX L/R   %+.1f / %+.1f u'%tuple(low),18,MEASURE)

    def page(self, posemarks, records):
        self.text(53,51,'KITE   /   KEY POSES',43)
        self.text(2184,53,'04     PAPER REGISTRATION     /     NOT A RENDER',23,MEASURE,'rm')
        self.text(55,106,f'One scale, {ZOOM:g} px / u.  Neck and floor register both drawings.  Character L and R follow the person.',20,NOTE)
        self.text(2184,106,'Cuff seam circles   /   Low stocking squares   /   Hem width only',19,MEASURE,'rm')
        self.pen.line((55*S,139*S,2184*S,139*S),fill=INK,width=S*2)
        self.centre = 74
        self.line([(0,44),(0,861)],NOTE)
        for v in range(50,861,10):
            self.line([(-6 if v%50==0 else -3,v),(0,v)],NOTE,.63)
        for v in (135,173.75,276,324,410,575,626,785,861):
            h = TOP+v*ZOOM
            self.text(59,h,f'{v:g}',16,NOTE,'rm')
            self.pen.line((74*S,h*S,2184*S,h*S),fill=INK if v==861 else '#DFDAD0',width=S)
        self.pen.line((1132*S,154*S,1132*S,1448*S),fill='#D6D0CA',width=S)
        for i,code in enumerate(('I00','I04')):
            marks = posemarks['poses'][code]
            self.setup(code,marks,records[code])
            self.pair(i,marks)
        self.text(55,1542,'MEASURED',18,MEASURE)
        self.text(195,1542,'Green marks are inputs. Stocking squares are proxies, not ankle joints. Seam values are screen distances; dX compares the paper axis dot with the square centre.',19,NOTE)
        self.text(55,1590,'PROPOSED',18,PRIOR)
        self.text(195,1590,'Red and plum chains are projected stations. Head gestures, layering, hand shapes and pleats are illustrative. Width is set from the input, not an independent test.',19,NOTE)


def draw(figure, posemarks, records, folder):
    """Write the two design/axis pairs and an auditable normalized registration."""
    folder = Path(folder)
    path, log = folder/'poses.png', folder/'pose-registration.json'
    if path.exists() or log.exists():
        raise FileExistsError('Draw the pose study into a fresh folder')
    if posemarks['schema'] != 'kite-poses/1':
        raise ValueError('Expected the Kite pose registration')
    if 'design' in figure:
        figure = figure['design']['figure']
    plate = PoseBoard(figure)
    plate.page(posemarks,records)
    report = dict(schema='kite.pose-paper/1', scale_px_per_u=ZOOM, centres_px=CENTRES, v_origin_px=TOP,
                  coordinate='Normalized x,v down. Depth positive toward camera. Deltas are projected minus input.',
                  limits='Pose stations only; head gesture, cuff and glove contours and depth order are drawing proposals. Hem span is an input.',
                  poses=plate.register)
    log.write_text(json.dumps(report,allow_nan=False,indent=2,default=lambda x:x.tolist())+'\n',encoding='utf8')
    plate.image.resize(SIZE,Image.Resampling.LANCZOS).save(path)
    return path
