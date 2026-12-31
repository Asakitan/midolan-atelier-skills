"""Project one standing design into the sketchbook, not from a mesh or render."""
import numpy as np

from master import M, frame
from paper import Paper
from proportions import STANDING, shape
from profile_ink import ornaments
from tresses import hair
from visage import visage
import figure_leg
import figure_shirt
import figure_sleeve
import figure_skirt
import figure_hand


class HeadPens(Paper):
    """Keep the approved head strokes. Share IDs, clipping paths and layer order."""
    def __init__(self, page, project, ruler=None):
        if project.distance:
            raise ValueError('Painted portraits use the orthographic stations')
        origin=STANDING.sheet([0.,0.,0.])
        zoom=project.scale*STANDING.k
        if ruler is not None:
            origin=ruler.portrait(origin)
            zoom*=ruler.HEAD_SCALE
        super().__init__(page.phases,size=page.size,zoom=zoom,pivot=project(origin)[:2])
        self.records,self.defs,self.layers=page.records,page.defs,page.layers

    def _record(self, stage, layer, geometry, xy, color, pressure, width, *, until=None,fade=(),**kw):
        # The construction book has its own body scaffold. Keep only the
        # portrait's final marks, not its now redundant head-only guides.
        if until is not None and until<49:
            return
        if 85<=layer<=88:
            step=19
        elif layer < -200:
            step=10
        elif layer<0:
            step=16
        elif layer<40:
            step=17 if stage<37 else 18
        else:
            step=19 if stage<45 else 20
        super()._record(step,layer,geometry,xy,color,pressure,width,**kw)


def draw_head(page, project, *, ruler=None, locks=None):
    pattern=getattr(page,'cut',None)
    chart=getattr(pattern,'hymme16',ruler)
    p=getattr(page,'head_pens',HeadPens)(page,project,chart)
    band=M.band(project.yaw,project.pitch,0.)
    rot=frame(band)
    def standing(q,name='HairBack'):
        fitted=shape(q.reshape(-1,3),name).reshape(q.shape)
        if ruler is not None:
            fitted=ruler.portrait(fitted) if name=='Bangs' else ruler.hair(fitted)
            if locks:
                fitted=locks(name,fitted)
            fitted=chart.inverse(fitted)
        return STANDING.local(fitted)@rot.T
    ornaments(p,band,standing=True,recut=getattr(pattern,'portrait_recut',None))
    skin=visage(p,band,{'rest':True})
    if pattern:
        def project_bank(points, name):
            return STANDING.local(chart.inverse(points))@rot.T
        hair(p,band,skin,standing,dressed=pattern.paper_locks(project_bank),
             shell_projection=lambda q:standing(q,'HairShell'))
    else:
        temple=(lambda q:standing(q,'HairFront')) if locks else None
        hair(p,band,skin,standing,temple=temple)


def arm(p,view,side,stage,layer):
    # The inside of the bell must be behind the palm, its lip in front.
    figure_sleeve.draw_lining(p,view,side,stage,layer)
    figure_hand.draw(p,view,side,stage+1,layer+10)
    figure_sleeve.draw(p,view,side,stage+2,layer+20)


def dressed(page, project, extra):
    from profile_ink import envelope
    sides=sorted((-1,1),key=lambda sign:project([sign*55.,0.,510.])[2])
    for side in sides:
        if abs(project.yaw)==90 and side==sides[0] and not project.pitch:
            continue
        figure_leg.draw(page,project,side,11,-190+side*4,extra=extra)
        front=(side==sides[1] or abs(project.yaw)<8.)
        arm(page,project,side,12,(-120 if front else -177))
    figure_shirt.draw(page,project,0,11,-146)
    figure_skirt.draw(page,project,0,11,-135)
    a=np.linspace(0.,2*np.pi,37)
    neck=project(np.array([np.stack((r*np.sin(a),y-r*np.cos(a),np.full_like(a,z)),1)
                              for z,r,y in ((711,17,0),(681,13,1),(662,19,-1))]))
    n=envelope(neck)
    tint=page.wash(np.mean(neck[0,:,:2],0),np.mean(neck[-1,:,:2],0),
                   [(0.,'#844455'),(.62,'#c47b85'),(1.,'#ffd8ca')])
    page.fill(15,-152,n,tint,swatch='#bb7c86')
    page.ink(15,-151,n,'#70464d',1.15)
    figure_shirt.draw_collar(page,project,0,15,-88)
    draw_head(page,project)
