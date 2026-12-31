"""Kite's uniform study, drawn from registered paper stations, never a render.

python -B kite_figure.py FIGURE.json --out NEW_DIRECTORY
The first two columns are the proposed design; the last two expose its assumptions.
For a different character replace the cut, marks, head registration and styling.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER, INK, NOTE = '#F6F2EA', '#17313C', '#506466'
MEASURE, PRIOR, STITCH = '#087D78', '#BB482F', '#8490A1'
PAGE = (1960, 1540)
S, ZOOM, OFFSET = 2, 1.48, 129
CENTRES = (313, 747, 1195, 1634)
FLOOR = 861.

# [row v, half span X, +Z extreme, -Z extreme]. These are the Kite jacket,
# not the skin or the aperture between the two sleeves.
JACKET = [[195,25,27,-13], [203,45,31,-18], [212,48,35,-19], [220,43,42,-20],
          [240,43,55,-19], [255,42,57,-16], [270,38,54,-12], [284,35,49,-4.6]]
# Reference reads, independent of the fitted sections. Each is [row, left, right].
# "opening" is the exposed fabric, never a measurement of the torso underneath.
READS = {
    'front': {'neck':[171,-8.86,8.83], 'outer sleeves':[220,-54.1,54],
              'opening':[300,-36.16,36.13], 'exposed skirt':[390,-54.18,55.18],
              'skirt crest':[575,-118.78,118.25], 'calf':[659,-48.76,-11.09],
              'shank':[789,-33.12,-14.81]},
    'profile': {'skirt crest':[576,-108.27,111.37],
                'calf':[652,-12,27.1], 'shank':[782,-.76,20.42]},
}


def smooth(points, samples=9):
    """Interpolate brush guides in their drawing order; keep corners as separate runs."""
    p = np.asarray(points, float)
    d = np.diff(p, axis=0)
    m = np.vstack((d[0], (d[1:] + d[:-1]) / 2, d[-1]))
    t = np.arange(samples)[:, None, None] / samples
    q = p[:-1] + t * (m[:-1] + t * (3*d - 2*m[:-1] - m[1:] + t*(m[:-1]+m[1:]-2*d)))
    return np.vstack((q.transpose(1,0,2).reshape(-1,2), p[-1]))


def column(rows, side, leg=False):
    """Signed paper bounds. The side drawing faces left; front/rear are absolute Z."""
    rows = np.asarray(rows, float)
    v = rows[:, 0]
    if np.any(np.diff(v) <= 0):
        raise ValueError('Order stations from top to bottom')
    if side:
        a, b = -rows[:, -2], -rows[:, -1]
    elif leg:
        a, b = rows[:, 1]-rows[:, 3], rows[:, 1]+rows[:, 3]
    else:
        a, b = -rows[:, 1], rows[:, 1]
    if np.any(a >= b):
        raise ValueError('Empty or reversed paper section')
    return np.column_stack((v, a, b))


class Study:
    def __init__(self, figure):
        design = json.loads(Path(__file__).with_name('kite.json').read_text(encoding='utf8'))['design']
        palette = dict(design['palette'], midnight='292D48', deep='191A2D', crease='151623',
                       sock='F5F2FA', sock_fold='DCD9EB', boot='222031', leather='353348',
                       gold_edge='E19C46', blush='E9C8CB')
        self.palette = {k:'#'+v for k,v in palette.items()}
        self.image = Image.new('RGB', tuple(S*d for d in PAGE), PAPER)
        self.pen = ImageDraw.Draw(self.image)
        self.inputs = {k:figure[k] for k in ('joint','leg','skirt')}
        self.inputs['torso'] = figure.get('torso', JACKET)
        self.register = {}

    def text(self, x, y, label, size=20, color=INK, anchor='lm'):
        self.pen.text((S*x,S*y), label, font=ImageFont.load_default(size=S*size),
                      fill=color, anchor=anchor)

    def map(self, q):
        return S*(np.asarray(q)*ZOOM + [self.centre, OFFSET])

    def line(self, q, color='line', width=.86):
        self.pen.line([tuple(t) for t in self.map(q)], fill=self.palette.get(color,color),
                      width=max(1,round(width*ZOOM*S)), joint='curve')

    def patch(self, q, color, edge='line', width=.85):
        self.pen.polygon([tuple(t) for t in self.map(q)], fill=self.palette.get(color,color))
        if edge:
            self.line(np.vstack((q,q[0])),edge,width)

    def dot(self, xy, radius, color):
        x,y = self.map(xy)
        r = radius*S*ZOOM
        self.pen.ellipse((x-r,y-r,x+r,y+r),fill=self.palette.get(color,color))

    def outline(self, bounds, color, edge):
        v, a, b = bounds.T
        lo, hi = [smooth(np.column_stack((x,v))) for x in (a,b)]
        self.patch(np.vstack((lo,hi[::-1])),color,edge)
        return lo,hi

    def prepare(self, index):
        self.centre = CENTRES[index]
        self.side = bool(index % 2)
        self.guides = index >= 2
        self.signs = (1,) if self.side else (-1,1)
        self.view = 'profile' if self.side else 'front'
        self.j = {k:np.array([-z if self.side else x,v])
                  for k,(x,v,z) in self.inputs['joint'].items()}
        self.skirt = column(self.inputs['skirt'], self.side)
        self.leg = column(self.inputs['leg'], self.side, True)
        self.torso = column(self.inputs['torso'], self.side)
        self.register[self.view] = dict(joint=self.j, leg=self.leg, skirt=self.skirt, torso=self.torso)

    def hosiery(self):
        for sign in self.signs:
            r = self.leg.copy()
            r[:,1:] *= sign
            lo,hi = self.outline(r,'sock',STITCH if self.guides else 'ink_cloth')
            if self.guides:
                for v,a,b in r:
                    self.line([(a,v),(b,v)],'#B1AFB4',.53)
                continue
            inner = hi if self.side else lo
            f = np.clip((inner[:,1]-620)/150,0,1)
            shade = inner*(.58+.31*f[:,None]) + (lo+hi)/2*(.42-.31*f[:,None])
            self.patch(np.vstack((inner,shade[::-1])),'sock_fold',None)
            # Clip the hem shadow to the curving stocking before restoring both outlines.
            top = lo[lo[:,1] <= 624]
            far = hi[hi[:,1] <= 617]
            self.patch(np.vstack((top,far[::-1])),'sock_fold',None)
            self.line(lo,'ink_cloth')
            self.line(hi,'ink_cloth')
        self.shoes()

    def shoes(self):
        # A low stacked heel brings both support patches to the shared ground line.
        if self.side:
            h = self.j['ankle'][0]
            sole = np.array([[-61,851],[-57,859],[-49,861],[-26,861],[-13,857],
                             [-5,857],[-4,861],[13,861],[15,851],[15,838]])
            vamp = smooth([(-61,851),(-57,845),(-36,837),(-21,837),(-1,834),(13,826),(15,836),(15,851)])
            shoe = np.vstack((vamp,sole[8::-1]))
            shoe[:,0] += h
            self.patch(shoe,'leather',STITCH if self.guides else 'ink_cloth')
            self.patch(sole[:9]+[h,0],'boot',None)
            self.line(sole[:9]+[h,0],'line')
            self.line(smooth([(-60,851),(-46,855),(-25,855),(-8,851),(15,849)])+[h,0],'gold_dark',.8)
            self.patch(np.array([[-27,839],[-18,821],[-12,820],[-19,840]])+[h,0],'boot')
            self.dot([h-18,829],2.3,'accent')
            self.line([[-43+h,846],[-35+h,844]],'hair_dark',1)
        else:
            for s in self.signs:
                pos = self.leg[-1,1:].mean()
                def at(q):
                    return (np.asarray(q)+[pos,0])*[s,1]
                shape = smooth([(-13,827),(-10,836),(1,838),(13,826),(15,842),
                                (14,854),(9,860),(3,861),(-8,860),(-14,855),(-15,844),(-13,827)])
                self.patch(at(shape),'leather',STITCH if self.guides else 'ink_cloth')
                self.patch(at([(-13,820),(12,825),(14,831),(-13,826)]),'boot')
                self.dot(at((10,827)),2.1,'accent')
                self.line(at(smooth([(-14,852),(-4,856),(6,856),(14,852)])),'boot',2.5)
                self.line(at(smooth([(-14,851),(-4,855),(6,855),(14,851)])),'gold_dark',.8)
                self.line(at([(-7,845),(1,843)]),'hair_dark',1.2)

    def pleats(self):
        # The lower rails describe the drop of a curved hem, not a full-width
        # horizontal edge. Only the crest reaches the entire projected span.
        peak = np.argmax(self.skirt[:,2]-self.skirt[:,1])
        rows = self.skirt[:peak+1]
        crest,left,right = rows[-1]
        bottom = self.skirt[-1,0]
        def hem(q):
            return crest+(bottom-crest)*np.sqrt(np.maximum(0,1-q*q))*(.966+.034*np.cos(q*6*np.pi))
        q = np.linspace(-1,1,221)
        end = np.column_stack(((left+right+(right-left)*q)/2, hem(q)))
        self.register[self.view]['visible_hem'] = end
        l,r = [smooth(np.column_stack((x,rows[:,0]))) for x in rows.T[1:]]
        edge = np.vstack((l,end,r[::-1]))
        if self.guides:
            self.line(edge,STITCH)
            for v,a,b in rows:
                self.line([(a,v),(b,v)],'#C5C4C6',.59)
            return
        self.patch(edge,'jacket','ink_cloth')
        def dart(frac,stop):
            track = (l+r)/2+frac*(r-l)/2
            point = ((left+right+(right-left)*frac)/2,hem(frac)-stop)
            return np.vstack((track[track[:,1]<point[1]],point))
        for f in (-.96,-.78,-.49,-.18,.2,.53,.83):
            width = .075 if f<0 else .102
            a,b = dart(f,1),dart(f+width,2)
            k = len(a)//5
            self.patch(np.vstack((a[k:],b[:k:-1])),'deep',None)
            self.line(a[len(a)//3:],'crease',.73)
            if abs(f)<.65:
                c = dart(f-.045,12)
                self.patch(np.vstack((a[k:-9],c[:k:-1])),'midnight',None)
        for inset,tone,w in ((11,'gold_dark',.8),(8,'accent',1.55)):
            stripe = end-[0,inset]
            # End both stripes on the turning edge, not beyond it.
            y = stripe[:,1]
            stripe[:,0] = np.clip(stripe[:,0],np.interp(y,l[:,1],l[:,0])+.6,
                                  np.interp(y,r[:,1],r[:,0])-.6)
            self.line(stripe,tone,w)
        self.line(edge,'ink_cloth',1.05)

    def arm(self, s):
        # Keep hand, cuff seam and wrist pivot separate, in this paper pose.
        sh,el,wr,mp,tip,seam,lip = (self.j[k] for k in
                                  ('shoulder','elbow','wrist','mcp','middle','seam','lip'))
        def draw(q,*args):
            self.patch(np.asarray(q)*[s,1],*args)
        def pen(q,*args):
            self.line(np.asarray(q)*[s,1],*args)
        side = self.side
        # Work from the narrower inner cloth edge to the flared outer edge.
        outward = -1 if side else 1
        def across(p,a,y=0):
            return p+[a*outward,y]
        a = across(seam, -21 if side else -16, 4)
        b = across(seam, 22 if side else 16, -4)
        inner_turn = [across(el,-15,35)] if side else [across(el,-10,35),across(el,-4.5,57)]
        inside = smooth([across(sh,-13,-7),across(sh,-14,17),across(el,-19 if side else -23,-40),
                         across(el,-20,0),*inner_turn,a])
        outside = smooth([across(sh,-13,-7),across(sh,2,-11),across(sh,12 if side else 11,6),
                          across(sh,17 if side else 16,45),across(el,23 if side else 19),
                          across(el,35 if side else 31,46),across(seam,25 if side else 17,-12),b])
        if s == 1:
            self.register[self.view]['sleeve'] = dict(inner=inside, outer=outside)
        draw(np.vstack((inside,outside[::-1])), '#ECEDF0' if self.guides else 'jacket',
             STITCH if self.guides else 'ink_cloth')
        if not self.guides:
            shadow = inside[5:].copy()
            shadow[:,0] += outward*np.interp(shadow[:,1],[220,308,350,409],[3,5,9,6])
            draw(np.vstack((inside[5:],shadow[::-1])),'deep',None)
            pen(inside,'ink_cloth')
            pen(smooth([across(sh,6,6),across(el,11,-14),across(el,22,39),across(b,-6,-7)]),'midnight',2)
            pen(smooth([across(a,5,-3),across(a,10,-17),across(a,16,-23)]),'crease',.7)
            # Twin stripes at the shoulder cap are not skeleton landmarks.
            bar = [across(sh,-14,-13),across(sh,7,-8)]
            pen(bar,'collar',6)
            for i in (-3,2):
                pen([across(sh,i,-13),across(sh,i-2,-7)],'accent',2.4)
        # Small fingers grouped in projection. Not an assertion of phalanx lengths.
        w = 13.1 if side else 10.2
        root = (wr+mp)*.5
        path = [across(root,-9),across(root,9),across(mp,w,-3),across(mp,w,10),
                across(tip,8,-7),across(tip,6,-3),across(tip,3,-6),across(tip,2,-1),
                tip,across(tip,-2,-2),across(tip,-4,-1),across(tip,-6,-3),
                across(tip,-7,-14),across(mp,-w,15),across(mp,-w-1,10),across(mp,-w,-1)]
        draw(path,'skin',STITCH if self.guides else 'ink_skin',.72)
        for k,h in ((3,-6),(-2,-2),(-7,-14)):
            pen([across(mp,k,8),across(tip,k,h)],'rim',.54)
        # The bright cuff lip is wider than the hand, not a wrist location.
        flare = 39.3 if side else 30.4
        u = np.linspace(-1,1,95)
        # Each silhouette exposes a different part of the fluted mouth.
        tilt,bow,fold = (8.3,5.5,1.55) if side else (6.5,9.5,.8)
        rim = np.column_stack((lip[0]+u*flare*outward,
                               lip[1]-tilt*u-bow*u*u+fold*np.cos(3.5*np.pi*u)))
        if s == 1:
            lowest = 466.5 if side else 463.5
            self.register[self.view]['sleeve'].update(
                cuff_lip=rim, hand=path, lowest_observed_v=lowest,
                lowest_delta_v=rim[:,1].max()-lowest)
        draw(np.vstack((a,rim,b)),'white',STITCH if self.guides else 'ink_cloth')
        if self.guides:
            return
        for f in (.19,.55,.85):
            n = int(f*(len(u)-1))
            draw([a+(b-a)*f+[0,5], rim[n-3], rim[n+4]],'linen',None)
            pen([a+(b-a)*f+[0,5],rim[n]],'hair_dark',.65)
        pen(rim-[0,4],'linen',1.4)
        pen([a,b],'accent',1.6)
        pen(rim,'ink_cloth')

    def bodice(self):
        # Shoulder slope, chest and belt are distinct; a short throat remains visible.
        if self.side:
            neck = [(-17,153),(10,155),(9,187),(14,204),(-29,204),(-17,183)]
            belt = [(-51,278),(5,277),(11,311),(-3,315),(-50,320),(-49,297)]
        else:
            neck = [(-9,157),(9,157),(8.9,179),(18,195),(0,210),(-18,195),(-8.9,179)]
            belt = [(-39,279),(-10,276),(10,276),(39,279),(36,301),(37,319),
                    (6,320),(0,324),(-6,320),(-37,319),(-36,301)]
        edge = STITCH if self.guides else 'ink_cloth'
        self.register[self.view].update(neck=neck,belt=belt)
        self.patch(neck,'skin',STITCH if self.guides else 'ink_skin')
        self.outline(self.torso,'#ECEDEF' if self.guides else 'midnight',edge)
        self.patch(belt,'#DFE1E8' if self.guides else 'deep',edge)
        if self.guides:
            for v,a,b in self.torso:
                self.line([(a,v),(b,v)],'#BDC4CE',.67)
            return
        if self.side:
            self.patch([(-20,161),(9,157),(-11,182),(-18,182)],'neck_shadow',None)
            self.patch([(-27,195),(-38,204),(-57,229),(-42,215),(-35,230),
                        (-29,210),(-11,196)],'collar')
            self.patch([(-16,178),(-6,178),(-1,201),(-32,210),(-30,192)],'white')
            self.patch([(-28,190),(-41,203),(-54,225),(-40,211),(-25,200)],'cloth')
            self.line([(-37,206),(-54,225)],'shade')
            self.dot((-31,198),2.8,'accent')
            self.line([(-50,281),(5,280)],'gold_edge',1.15)
            self.line([(-50,317),(9,309)],'gold_edge',.9)
            return
        self.patch([(-10,161),(10,160),(8,174),(0,179),(-9,172)],'neck_shadow',None)
        self.patch([(-23,199),(23,199),(0,264)],'white')
        self.line([(0,253),(0,276)],'crease',1.2)
        for s in (-1,1):
            def face(q,color,edge='ink_cloth'):
                self.patch(np.asarray(q)*[s,1],color,edge)
            face([(14,191),(36,206),(31,215),(38,217),(0,263),(5,241)],'collar')
            self.line(np.array([[35,218],[7,253]])*[s,1],'leather')
            face([(0,180),(13,174),(25,198),(17,211),(0,191)],'white')
            face([(0,192),(6,198),(18,225),(11,221),(9,231),(0,200)],'cloth')
            face([(2,198),(11,205),(14,217),(6,206)],'shade',None)
            self.line(np.array([[22,196],[44,205]])*[s,1],'collar',5)
            for j in (33,38):
                h = 200+(j-33)*.4
                self.line(np.array([[j,h-2],[j-2,h+3]])*[s,1],'accent',2.4)
            self.line(np.array([[24,284],[20,313]])*[s,1],'midnight',2.25)
            self.line(np.array([[0,279],[22,280],[38,282]])*[s,1],'gold_edge',1)
            self.line(np.array([[0,321],[6,317],[36,316]])*[s,1],'gold_edge',1.35)
            for h in (254,267,293,305):
                self.dot((s*14,h),1.65,'accent')
        self.patch([(-7,192),(0,185),(7,192),(0,201)],'cloth')
        self.dot((0,192),2.5,'accent')
        self.patch([(18,234),(26,236),(29,232),(32,236),(41,233),(36,239),
                    (31,240),(29,243),(27,240),(22,239)],'accent','gold_dark',.68)
        self.patch([(-5,298),(0,291),(5,298),(0,305)],'accent')
        self.patch([(-2.5,298),(0,295),(2.5,298),(0,301)],'leather',None)

    def eye_mark(self, x, s):
        # A few brush shapes for a distant eye line, not the rig's iris map.
        def at(q):
            return np.array(q)*[.36 if self.side else s,1]+[x,135]
        high = smooth(at([(-10,0),(-6,-5.4),(-1,-6.7),(6,-6.5),(10,-3)]))
        low = smooth(at([(10,-3),(8,2),(2,6.6),(-5,6),(-10,0)]))
        self.patch(np.vstack((high,low)),'white',None)
        iris = smooth(at([(-6,-4.8),(-1,-6.2),(5,-5.8),(6.4,0),(4,5),
                         (0,6.3),(-4.8,4.7),(-6,-.1),(-6,-4.8)]))
        self.patch(iris,'iris','rim',.6)
        self.patch(at([(-6,-5),(-1,-6),(5,-6),(6,-2),(2,-2),(-6,.5)]),'gold_dark',None)
        self.patch(smooth(at([(-3,-5),(2,-5),(3,1),(1,3),(-2,2),(-3,-5)])),'pupil',None)
        self.patch(at([(-4,-3),(-2,-3.5),(-1,-5),(0,-3.5),(1,-3),(-1,-1)]),'white',None)
        self.line(high,'lash',1.65)
        self.line(at([(4,-6.4),(10,-6.5),(14,-8.5),(10,-4)]),'lash',1.25)
        self.line(low[9:17],'rim',.65)
        self.line(at([(6,8),(9,7)]),'blush',1.1)

    def head(self):
        # Miniature registration glyphs only. The independent eye and head studies
        # define the actual face, not these simplified marks at full-figure scale.
        x0 = -37.63 if self.side else 0
        if self.side:
            face = [(-39,84),(-43,106),(-40,134),(-45,143),(-40,149),(-38,157),
                    (-31,170),(-23,169),(-8,161),(18,131),(12,90),(-39,84)]
            back = [(-50,106),(-41,74),(-22,52),(10,44),(45,55),(63,86),(64,124),
                    (74,153),(58,148),(63,171),(49,160),(32,184),(14,177),(-3,123)]
        else:
            face = [(-45,102),(-42,135),(-34,150),(-15,165),(0,170),(14,165),
                    (34,150),(42,135),(45,102),(0,68),(-45,102)]
            back = [(-57,135),(-55,91),(-42,65),(-21,48),(5,43),(37,56),(54,81),(58,127)]
        if self.guides:
            self.line(smooth(back),STITCH)
            self.patch(smooth(face),'#EEEAE6',STITCH)
            self.line([(x0-37,135),(x0+37,135)],MEASURE,.77)
            for x in ([-37.63] if self.side else [-22.465,22.465]):
                self.dot((x,135),1.85,MEASURE)
            return
        self.patch(smooth(back),'hair_dark','ink_hair',1.05)
        if not self.side:
            for s in self.signs:
                def mirror(pts):
                    return np.asarray(pts)*[s,1]
                a = smooth(mirror([(13,48),(35,58),(54,91),(61,134),(76,155)]))
                b = np.vstack([smooth(mirror(q)) for q in (
                    [(76,155),(65,154),(58,151)],[(58,151),(60,161),(66,169)],
                    [(66,169),(55,166),(49,161)],[(49,161),(42,175),(29,181)],
                    [(29,181),(35,175),(36,171)],[(36,171),(32,173),(24,174)],
                    [(24,174),(34,147),(28,113)])])
                self.patch(np.vstack((a,b)),'hair','ink_hair')
                self.patch(mirror([(37,139),(58,159),(45,155),(36,176),(29,180)]),'hair_dark',None)
        self.patch(smooth(face),'skin','ink_skin')
        for s in self.signs:
            self.eye_mark(x0 if self.side else 22.465*s,s)
        x = -38 if self.side else 0
        self.line([(x-1,155),(x+4,155)],'rim',.95)
        if self.side:
            cap = smooth([(-51,107),(-45,81),(-24,55),(6,43.4),(35,51),(56,75),(63,105)])
            self.patch(np.vstack((cap,[(51,139),(22,121),(-17,87)])),'hair',None)
            self.line(cap,'ink_hair')
            for a,b,tint in [
                ([(4,47),(-25,64),(-42,87),(-51,124)], [(-51,124),(-28,103),(-8,61)],'hair'),
                ([(-13,56),(-27,80),(-32,107),(-26,124)], [(-26,124),(-15,99),(-10,68)],'hair_light'),
                ([(2,52),(25,85),(38,137),(62,163)], [(62,163),(53,137),(55,92),(44,69)],'hair'),
                ([(3,53),(12,92),(12,135),(32,172)], [(32,172),(38,143),(34,99),(15,62)],'hair_light'),
                ([(-3,54),(-20,95),(-20,137),(-32,159)], [(-32,159),(-14,144),(-7,112),(-1,61)],'hair_light'),
                ([(0,53),(-11,99),(-6,138),(-17,169)], [(-17,169),(2,148),(10,109),(7,75)],'hair')]:
                u,v = smooth(a),smooth(b)
                self.patch(np.vstack((u,v)),tint,None)
                self.line(u[6:],'ink_hair')
                self.line(v[:-7],'ink_hair')
            self.patch([(-38,78),(-27,69),(-12,66),(-15,70),(-30,76)],'white',None)
            for j in (0,5):
                self.line([(-22,89+j),(-6,83+j)],'ink_hair',3.6)
                self.line([(-22,89+j),(-6,83+j)],'accent',2.4)
            self.line(smooth([(12,61),(28,91),(37,136),(57,159)]),'hair_dark',1.6)
        else:
            crown = smooth([(-55,96),(-45,72),(-22,50),(4,43.3),(29,51),(47,70),(55,99)])
            self.patch(np.vstack((crown,[[38,107],[0,103],[-41,107]])),'hair',None)
            self.line(crown,'ink_hair')
            for s in self.signs:
                lo = smooth(np.array([(s*16,54),(s*38,80),(s*40,117),(s*32,150),(s*23,162)]))
                hi = smooth(np.array([(s*23,162),(s*42,151),(s*51,125),(s*53,94),(s*39,69)]))
                self.patch(np.vstack((lo,hi)),'hair_light','ink_hair')
                self.line(smooth(np.array([[45,103],[43,133],[31,152]])*[s,1]),'hair_dark',1.6)
            for a,b in [
                ([(8,49),(-19,61),(-38,94),(-39,122)], [(-39,122),(-12,99),(9,56)]),
                ([(10,46),(-7,73),(-19,106),(-11,125)], [(-11,125),(0,100),(14,58)]),
                ([(13,46),(2,81),(-1,111),(7,125)], [(7,125),(16,88),(17,57)]),
                ([(13,49),(23,102),(33,116),(44,121)], [(44,121),(37,81),(15,49)])]:
                left,right = smooth(a),smooth(b)
                self.patch(np.vstack((left,right)),'hair',None)
                self.line(left[6:],'ink_hair')
                self.line(right[:-8],'ink_hair',.71)
            self.patch([(-40,83),(-34,76),(-9,69),(-13,76),(-25,79),(-23,76)],'white',None)
            for j in (0,5):
                self.line([(26,90+j),(42,96+j)],'ink_hair',3.6)
                self.line([(26,90+j),(42,96+j)],'accent',2.4)

    def structure(self):
        # Joint coordinates are pose hypotheses even where a cloth edge is visible.
        for s in self.signs:
            for names in (('shoulder','elbow','wrist','mcp','middle'),('hip','knee','ankle')):
                track = np.array([self.j[k] for k in names])*[s,1]
                self.line(track,PRIOR,1.22)
                for pt in track:
                    self.dot(pt,3.1,PRIOR)
                    self.dot(pt,1.52,PAPER)
            for name in ('seam','lip'):
                x,v = self.j[name]*[s,1]
                self.line([(x-6,v),(x+6,v)],INK,1.35)
        sh,hip = self.j['shoulder'],self.j['hip']
        if self.side:
            spine = smooth([(0,152),(-4,180),sh,(-13,251),(-20,304),hip])
        else:
            spine = [(0,152),(0,hip[1])]
            for x,y in (sh,hip):
                self.line([(-x,y),(x,y)],PRIOR)
        self.line(spine,PRIOR,1.2)
        for v,a,b in READS[self.view].values():
            self.line([(a,v),(b,v)],MEASURE,1.34)
            for x in (a,b):
                self.line([(x,v-3.2),(x,v+3.2)],MEASURE,1.3)
        if self.side:
            self.line([(-51.43,852),(-51.43,865),(25.42,865),(25.42,838)],MEASURE,.86)
        for name,label in (('shoulder','shoulder'),('elbow','elbow'),('wrist','wrist'),
                           ('middle','tip'),('hip','hip'),('knee','knee'),('ankle','ankle')):
            x,v = self.j[name]
            stop = 118 if not self.side else 112
            self.line([(x+6,v),(stop,v)],'#C6AA9B',.64)
            self.text(self.centre+(stop+4)*ZOOM,OFFSET+v*ZOOM,label,16,PRIOR)

    def column(self,index):
        self.prepare(index)
        self.hosiery()
        self.pleats()
        if not self.side:
            for s in self.signs:
                self.arm(s)
        self.bodice()
        if self.side:
            self.arm(1)
        self.head()
        if self.guides:
            self.structure()

    def spans(self):
        # Ink-centre comparisons at the raw drawing stations. Do not measure a
        # covered bone by extending a visible fabric edge across its occluder.
        data = {}
        for view, marks in READS.items():
            reg = self.register[view]
            errors = data[view] = {}
            side = view == 'profile'
            for name,(v,l,r) in marks.items():
                if name == 'neck':
                    edge = np.array(reg['neck'][1:3])
                    half = np.interp(v,edge[:,1],edge[:,0])
                    a,b = -half,half
                elif name in ('opening','outer sleeves','exposed skirt'):
                    line = reg['sleeve']['outer' if name=='outer sleeves' else 'inner']
                    ascending = line[line[:,1].argmin():]
                    half = np.interp(v,ascending[:,1],ascending[:,0])
                    a,b = -half,half
                elif name == 'skirt crest':
                    edge = reg['visible_hem'][:,0]
                    a,b = edge.min(),edge.max()
                else:
                    table = reg['leg']
                    lines = [smooth(table[:,[k,0]]) for k in (1,2)]
                    a,b = [np.interp(v,q[:,1],q[:,0]) for q in lines]
                    if not side:  # The visible calf reference is for image left.
                        a,b = -b,-a
                errors[name] = dict(span=b-a, span_delta=b-a-(r-l), edges=[a,b],
                                    edge_delta=[a-l,b-r])
        return data

    def page(self):
        self.text(53,54,'KITE   /   FLIGHT UNIFORM',43)
        self.text(1907,54,'03     FULL FIGURE     /     PAPER STUDY',24,MEASURE,'rm')
        self.text(55,106,'One registered ruler.   Front = X,   left-facing profile = -Z,   v increases downwards.',20,NOTE)
        self.text(1907,106,f'1 drawing unit = {ZOOM:g} px     /     Scale is not metric.',20,NOTE,'rm')
        self.pen.line((54*S,141*S,1905*S,141*S),fill=INK,width=2*S)
        for x,label in zip(CENTRES, ('01   /   FRONT','02   /   PROFILE','03   /   FRONT AXES','04   /   PROFILE AXES')):
            self.text(x,168,label,18,MEASURE,'mm')
        self.centre = 95
        self.line([(0,45),(0,FLOOR)],NOTE)
        for v in range(50,855,10):
            self.line([(-6 if v%50==0 else -3,v),(0,v)],NOTE,.7)
        for v in (135,216,276,324,409,462,502,575,608,626,785,829.5,FLOOR):
            h = OFFSET+v*ZOOM
            self.text(77,h,f'{v:g}',16,NOTE,'rm')
            color = INK if v==FLOOR else '#DEDCD6'
            self.pen.line((95*S,h*S,1906*S,h*S),fill=color,width=2*S if v==FLOOR else S)
        self.text(55,199,'v',19,NOTE)
        for i in range(4):
            self.column(i)
        self.text(56,1450,'PAPER CUT',19,INK)
        self.text(216,1450,'Head and eyes indicate registration only; detail follows the separate head drawing.',19,NOTE)
        self.text(56,1495,'FIT LIMITS',19,INK)
        self.text(216,1495,'Hidden thighs and joint centres are estimates. The two legs coincide in profile.',19,NOTE)
        for y,color,label in ((1450,MEASURE,'Measured reference span, not a bone width.'),
                              (1495,PRIOR,'Proposed joint chain. Grey rails are garment and leg controls.')):
            self.pen.line((1062*S,y*S,1122*S,y*S),fill=color,width=3*S)
            self.text(1141,y,label,19,NOTE)


def draw(figure, out):
    """Render four paper columns at one scale, plus their projected construction data."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out/'figure.png', out/'figure-register.json']
    if any(p.exists() for p in paths):
        raise FileExistsError('Use a fresh output directory for the figure study')
    plate = Study(figure)
    plate.page()
    data = dict(schema='kite.figure.paper/1', size_px=PAGE, centres_px=CENTRES,
                scale_px_per_drawing_unit=ZOOM, v_origin_px=OFFSET, floor_v=FLOOR,
                coordinates='Input joint X,v,Z. Draw (X,v) and (-Z,v). Projected rows: v,left,right.',
                reference_spans=READS, controls=plate.inputs, projection=plate.register,
                paper_minus_reference=plate.spans(),
                comparison='Ink centre paths, not thresholded pixels. Compare crest maxima at each crest row. Printed reference markers are independent of the drawing.',
                head='Registration only: eye line 135, frontal spacing 44.93; use the separate head study for features.',
                limits='Opaque cloth hides the thigh; joint centres, roll of the hem, shoe heel and head glyph are proposals.')
    paths[1].write_text(json.dumps(data,allow_nan=False,indent=2,default=lambda v:v.tolist())+'\n',encoding='utf8')
    plate.image.resize(PAGE, Image.Resampling.LANCZOS).save(paths[0])
    return paths[0]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('figure', type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    print(draw(json.loads(args.figure.read_text(encoding='utf-8-sig')), args.out))
