"""Six tipped lenses on the same gloved hand and continuous stocking curves."""
import numpy as np

import arm_plan
import figure_hand
import figure_leg
import figure_sleeve
from figure_details import Inset
from figure_structure import INK, TEAL, RED, PENCIL, GUIDE, edge, joint
from figure_camera import COLUMNS, HALF_WIDTH, WINDOWS, closeups
from foot_plan import ANKLE_CUT, EXTRA, rails
from hand_form import WRIST, digit_plan
from proportions import shape


STEPS = [
    ('定尺','两行六个视角','每行保持同一倍率。转动观察方向，手和脚本身不换姿势。'),
    ('掌弓','腕心到掌心','前臂从身体两侧垂下。穿过白袖的是腕轴，不是袖摆的中线。'),
    ('掌弓','指蹼与分节','按掌弓分出四条指轴。拇指另从掌侧斜出，沿自己的折点弯曲。'),
    ('手套','先铺袖内','袖口背面的弧在手后，近侧翻边稍后再盖。'),
    ('手套','指节与指尖','掌根连到指蹼，远侧指缘遇到近指就停笔。'),
    ('手套','袖缘覆腕','三图的衣袖在同一束口收紧。右图保留掌面关节线。'),
    ('足楔','跟尖基线','在地面按足跟和足尖的前后极值定长。转动基线，不缩短原来的脚。'),
    ('足楔','定足背与足弓','连接踝、跖部与前缘。看斜截面如何从踝下转向脚尖。'),
    ('白袜','侧面落地','脚跟与前掌落地。足弓留出低隙，不把袜底勾成鞋底。'),
    ('白袜','斜俯转面','由上往下看，前掌离镜头更近。保留几道横截面作对照。'),
    ('白袜','足背连到前缘','同一片白袜沿足背转下，前端起伏连成一条轮廓。'),
    ('校核','对照中指和足长','上排量中指蹼至尖的直线，下排量地面的跟尖纵尺。百分数按焦平面倍率折回。')
]


def _ratio(p,v,xyz,x,y,title,tone):
    # Do not measure the arc of a bent finger or the AABB of a turned foot.
    length = np.linalg.norm(xyz[1]-xyz[0])
    a,b = v(xyz)[:,:2]
    ratio = np.linalg.norm(b-a)/(v.scale*length)
    left = x-52.
    p.label(x-67,y,title,16,PENCIL,'right',start=11)
    p.rule(11,(left,y-6),(left+135,y-6),'#dcd2dc',2.1)
    p.rule(11,(left,y-6),(left+135*ratio,y-6),tone,2.25)
    p.rule(11,(left+135,y-10),(left+135,y-2),GUIDE,1.)
    p.label(x+96,y,f'{100*ratio:.1f}%',19,tone,style='numeral',start=11)


def _leader(p,step,source,x,text,tone):
    a,b = source[:2]
    end = x-8
    points = [(a,b),(end,b)]
    p.ink(step,58,points,'#fffdfb',3.2,(1.,),alpha=.92)
    p.ink(step,59,points,tone,1.1,(.41,.98,.72))
    joint(p,step,60,source,4.1,tone)
    p.label(x,b+5,text,16,tone,start=step)


def _hand(p,view,index,x,axes,web,sections):
    pane = Inset(p,x-HALF_WIDTH,WINDOWS[0][0],x+HALF_WIDTH,WINDOWS[0][1])
    # Only the palmar view keeps the transparent pin drawing. On the two
    # clean views retire all guides where the finished glove goes down.
    end = None if index==2 else 3
    wrist = view([arm_plan.spine(arm_plan.BINDING)[0],arm_plan.WRIST,arm_plan.PALM])
    arch = view(web)
    pane.ink(1,52,wrist,RED,2.1,(.6,.94,.75),until=end)
    rings = view(sections)
    palm = np.vstack([rings[:,0],arch,rings[::-1,24]])
    pane.fill(1,-3,palm,TEAL,alpha=.08)
    for ring in rings:
        edge(pane,1,-2,ring,TEAL,1.26)
    for ray in rings[:,:-1:12].transpose(1,0,2):
        pane.ink(1,-1,ray,TEAL,1.19,(.53,.94,.44),alpha=.72)
    pane.ink(1,52,arch,TEAL,1.54,(.3,.94,.66,.2),until=end)
    if index!=2:
        joint(pane,1,53,wrist[1],4.8,RED,until=end)
    joint(pane,1,53,wrist[2],4.8,RED,until=end)
    for i,path in enumerate(view(axes)):
        tone = RED if i==2 else TEAL
        origin = wrist[-1] if i else wrist[1]
        pane.ink(2,52,[origin,path[0]],tone,1.06,(1.,),
                 alpha=.69,dash=(3.,3.),until=end)
        pane.ink(2,52,path,tone,1.84,(.55,.93,.83,.4),alpha=.88,until=end)
        for point in path[1:3]:
            joint(pane,2,54,point,3.3,tone,until=end)
    figure_sleeve.draw_lining(pane,view,1,3,0)
    figure_hand.draw(pane,view,1,4,10)
    figure_sleeve.draw(pane,view,1,5,20)
    chord = axes[2,[0,-1]]
    if index==1:
        q = view(chord)
        pane.ink(11,56,q,RED,1.65,(1.,),dash=(4.,3.))
        for point in q:
            joint(pane,11,57,point,3.6,RED)
    if index==2:
        _leader(p,1,wrist[1],x+135,'腕心',RED)
        _leader(p,2,arch[0],x+110,'掌弓',TEAL)
    _ratio(p,view,chord,x,600,'指弦投影',RED)


def _foot(p,view,index,x,rows,ruler,extra):
    pane = Inset(p,x-HALF_WIDTH,WINDOWS[1][0],x+HALF_WIDTH,WINDOWS[1][1])
    # All views use the same flat reference rectangle and five stations.
    t = np.linspace(0.,1.,5)[:,None]
    spine = (1.-t)*ruler[0]+t*ruler[1]
    grid = view(spine[:,None,:]+np.array([[-19.,0.,0.],[19.,0.,0.]]))
    if index:
        for q in grid:
            pane.ink(6,-5,q,GUIDE,.94,(1.,),dash=(4.,4.),alpha=.58)
        for q in grid.transpose(1,0,2):
            pane.ink(6,-4,q,GUIDE,.94,(1.,),alpha=.68)
    if index==0:
        a,b = view(ruler)[:,:2]
        p.rule(6,(x-187,a[1]),(x+187,a[1]),GUIDE)
        bar = a[1]+27.
        for c in (a,b):
            p.rule(6,c,(c[0],bar+5),TEAL,1.26)
        p.rule(6,(a[0],bar),(b[0],bar),TEAL,1.27)
        p.label(x,bar+26,f'{np.linalg.norm(ruler[1]-ruler[0]):.2f} 格',18,TEAL,'center',start=6)
    # The high and low rails share a section but advance unequal distances
    # at the ankle. Keep that actual wedge, not an arbitrary screen triangle.
    start = np.argmin(abs(rows[:,:,2].mean(1)-ANKLE_CUT))
    n = rows.shape[1]
    upper,lower = rows[start:,0],rows[start:,n//2]
    end = None if index==1 else 7+index
    outline = figure_leg._outline(view(rows))
    pane.ink(7,-2,outline,PENCIL,1.24,(.55,.92,.71,.99,.45),until=7+index)
    wedge = view(np.vstack([upper,lower[::-1],upper[0]]))
    pane.fill(7,31,wedge,TEAL,alpha=.055,until=end)
    pane.ink(7,32,wedge,TEAL,1.27,(.51,.93,.68,.9,.49),alpha=.84,until=end)
    for j in (start,start+6,len(rows)-14,len(rows)-6):
        ring = view(np.vstack([rows[j],rows[j,:1]]))
        edge(pane,7,33 if index==1 else -1,ring,TEAL,1.25)
    figure_leg.draw(pane,view,1,8+index,0,extra=extra)
    if index==0:
        _leader(p,11,view(upper[7]),x+102,'足背',TEAL)
        contacts = np.flatnonzero(lower[:,2]<.02)
        for run in np.split(contacts,np.flatnonzero(np.diff(contacts)>1)+1):
            pane.ink(11,37,view(lower[run]),RED,3.7,(1.,))
    _ratio(p,view,ruler,x,1174,'足长投影',TEAL)


def make(page,extra=EXTRA):
    page.header('米多岚　／　手足透视','首列正投影　　其余视距　／　手 460 格　·　足 580 格')
    for x in (433.,847.):
        page.rule(0,(x,95),(x,612))
        page.rule(0,(x,651),(x,1185))
    page.rule(0,(36,631),(1244,631))
    plan = digit_plan()
    def mounted(q):
        points = arm_plan.mount_hand(q.reshape(-1,3),WRIST)
        return shape(np.asarray(points),'Hands').reshape(q.shape)
    axes = mounted(np.concatenate([plan.thumb[None],plan.joints]))
    web = mounted(plan.webs[:,:3])
    band = np.asarray(WRIST)[[2,6,-1]]
    theta = np.linspace(0.,2.*np.pi,49)
    # Minus Y starts on the thumb side, matching the first web.
    u = np.stack([np.sin(theta),-np.cos(theta)],axis=1)
    loop = np.repeat(band[:,None,[1,2,0]],len(theta),axis=1)
    loop[...,:2] += band[:,None,3:]*np.sign(u)*np.abs(u)**(2./2.35)
    sections = mounted(loop)
    rows = rails(extra)
    sole = rows[rows[...,2]<=ANKLE_CUT]
    mid = .5*(sole[:,0].min()+sole[:,0].max())
    heel,tip = sole[:,1].max(),sole[:,1].min()
    ruler = np.array([[mid,heel,0.],[mid,tip,0.]])
    for i,x in enumerate(COLUMNS):
        page.caption(x-69,i+1,('手背　正侧','指缘　俯 24°','掌面　仰 8°')[i])
        page.label(x-69,667,f'0{i+4}',20,RED,'right','numeral')
        page.label(x-52,668,('内侧　足弓','斜俯　30°','足背　俯 64°')[i],19,INK)
        hand,foot = closeups(i,arm_plan.PALM,(mid,.5*(heel+tip)))
        _hand(page,hand,i,x,axes,web,sections)
        _foot(page,foot,i,x,rows,ruler,extra)
    page.footnote('指弦取中指蹼至指尖，足长取跟尖纵距。百分数为投影长度与同倍率实长之比。',
                  '红色短线标出跟、掌接地段',11)
    return page
