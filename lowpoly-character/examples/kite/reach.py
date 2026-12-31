"""Prepare one L061 key from the construction packet, before applying it in Blender.

python -B reach.py PLAN.json --out NEW_FOLDER
Only the standing plan and the small construction packet enter the solve. The
paper plot describes joint estimates and the supplied registration, not pixels
of a finished character or evidence about the occluded anatomy.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DRAW = ROOT/'anime-character-drawing'
sys.path[:0] = [str(HERE), str(ROOT/'lowpoly-character/scripts'), str(DRAW/'scripts')]
from charfit.camera import rotation

SIDES = ('R','L')
NECK_V, FLOOR_V = 178., 861.


def controls(packet):
    if packet['schema'] != 'kite.reach/1' or packet['id'] != 'L061':
        raise ValueError('Supply the L061 construction packet')
    return {k:packet[k] for k in ('schema','id','size_px','origin_px','px_per_B','yaw_deg',
                                  'head_deg','seam','ankles','hem_span','hand_dir')}


def projected(stations, yaw):
    """Station coordinates, unlike mesh buffers, use paper v increasing downwards."""
    x,v,z = np.asarray(stations,float).T
    c,s = np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
    return np.column_stack((c*x+s*(z-11.), v, -s*x+c*(z-11.)))


def links(p):
    """Spatial arm chord lengths with the cloth seam deliberately excluded."""
    return np.linalg.norm(np.diff(p[[0,1,3,4]],axis=0),axis=1)


def analyse(figure, marks, arms, lower):
    yaw = marks['yaw_deg']
    report = {}
    for side,sign in (('R',-1),('L',1)):
        rest = np.array([figure['joint'][k] for k in
                         ('shoulder','elbow','seam','wrist','middle')],float)*[sign,1.,1.]
        arm = np.asarray(arms['stations'][side],float)
        leg = np.asarray(lower['stations'][side],float)
        if arm.shape!=(5,3) or leg.shape!=(3,3):
            raise ValueError('Expected S,E,seam,W,tip and hip,knee,ankle in unrotated x,v,z')
        front = projected(arm,yaw)
        origin = projected(rest,yaw)[0,:2]
        target = np.asarray(marks['seam'][side],float)
        limit = np.linalg.norm(np.diff(rest[:3],axis=0),axis=1).sum()
        distance = np.linalg.norm(target-origin)
        delta = front[2,:2]-target
        hand = front[4,:2]-front[3,:2]
        a = np.asarray(marks['hand_dir'][side],float)
        if np.linalg.norm(hand)<1.e-8 or not np.isclose(a@a,1.,atol=1.e-4):
            raise ValueError('Need a projected wrist-to-tip direction and a unit hand guide')
        turn = np.degrees(np.arctan2(a[0]*hand[1]-a[1]*hand[0],a@hand))
        report[side] = dict(arm_xvd=front,leg_xvd=projected(leg,yaw),
            fixed_shoulder_B=origin,neutral_seam_budget_B=limit,target_distance_B=distance,
            fixed_cut_shortfall_B=max(0.,distance-limit),shoulder_delta_B=arm[0]-rest[0],
            seam_shift_along_forearm_B=np.linalg.norm(arm[2]-arm[1])-np.linalg.norm(rest[2]-rest[1]),
            projected_seam_delta_B=delta, projected_seam_error_px=np.linalg.norm(delta)*marks['px_per_B'],
            wrist_tip_minus_hand_guide_deg=turn,neutral_arm_links_B=links(rest),
            arm_links_B=links(arm), arm_link_delta_B=links(arm)-links(rest))
    return report


def chart(report,marks,path):
    """Compare the frontal registration and its unmeasured depth on equal axes."""
    paper,ink,muted = '#F6F2EA','#172D3C','#526471'
    teal,gold,grid = '#067A75','#A66C18','#DFDBD4'
    palette = dict(R='#775277',L='#BA4F39')
    aa = 2
    size = (2112,1400)
    image = Image.new('RGB',tuple(aa*v for v in size),paper)
    draw = ImageDraw.Draw(image)
    def text(x,y,s,n=21,color=ink,anchor='lm'):
        draw.text((aa*x,aa*y),s,fill=color,anchor=anchor,font=ImageFont.load_default(size=aa*n))
    def line(points,col=ink,w=1.4):
        draw.line([tuple(a) for a in aa*np.asarray(points)],fill=col,width=round(w*aa),joint='curve')
    def dot(p,color,r,box=False,target=False):
        x,y = p
        shape = draw.rectangle if box else draw.ellipse
        shape(tuple(aa*np.array([x-r,y-r,x+r,y+r])),fill=None if target else paper,outline=color,width=2*aa)
    scale = 1.28
    y0 = 80.
    def front(q):
        return np.asarray(q)[...,:2]*scale+[505.,y0]
    def vec(point,axis,color):
        p = np.array(point)
        n = np.asarray(axis,float)
        n = n/np.linalg.norm(n)
        t = p+56*n
        ortho = np.array([-n[1],n[0]])
        line([p,t],color,2.4)
        line([t-10*n+5*ortho,t,t-10*n-5*ortho],color,2.4)
    text(48,51,'KITE    /    L061    +    OPEN REACH',40)
    text(2062,50,'ONE STATIC KEY    /    STATION PLOT',22,teal,'rm')
    text(50,105,'Single orthographic ruler. Paper v increases down. R and L follow the character. 1 B = %.4f source px.'%marks['px_per_B'],21,muted)
    line([(50,144),(2062,144)])
    text(50,181,'01    /    REGISTERED FRONT',21,teal)
    text(1008,181,'02    /    DEPTH PROPOSAL',21,teal)
    text(1466,181,'03    /    REACH BUDGET',21,teal)
    depth = np.concatenate([v[k][:,2] for v in report.values() for k in ('arm_xvd','leg_xvd')]+[np.zeros(1)])
    dx = 1200-scale*(depth.min()+depth.max())/2
    def profile(q):
        return np.asarray(q)[...,[2,1]]*scale+[dx,y0]
    for x in range(-300,301,100):
        col = front([x,0])[0]
        line([(col,247),(col,1182)],grid,1)
        text(col,230,f'{x:+d}' if x else '0',15,muted,'mm')
    for z in range(-200,301,50):
        col = dx+scale*z
        if 1020<col<1380:
            line([(col,247),(col,1182)],grid,1)
            text(col,230,f'{z:+d}' if z else '0',15,muted,'mm')
    for v in (NECK_V,250,350,450,550,650,750,FLOOR_V):
        y = y0+scale*v
        line([(89,y),(1402,y)],ink if v==FLOOR_V else grid)
        text(78,y,f'{v:.0f}',16,muted,'rm')
    for screen in (front,profile):
        arm = {s:screen(report[s]['arm_xvd']) for s in SIDES}
        leg = {s:screen(report[s]['leg_xvd']) for s in SIDES}
        neck = screen([0,NECK_V,0])
        if screen is profile:
            pitch = np.radians(marks['head_deg'][1])
            pivot = profile([0.,153.,0.])
            line([neck,pivot],muted)
            vec(pivot,[np.cos(pitch),np.sin(pitch)],muted)
            text(pivot[0]+65,pivot[1]-10,'pitch',15,muted)
        line([arm[s][0] for s in SIDES],muted,2)
        line([leg[s][0] for s in SIDES],muted,2)
        line([neck,(leg['R'][0]+leg['L'][0])/2],muted,1.9)
        dot(neck,ink,5)
        for s in SIDES:
            color = palette[s]
            for chain in (arm[s],leg[s]):
                line(chain,color,3.4)
                for p in chain:
                    dot(p,color,5)
            if screen is front:
                x,y = arm[s][0]
                text(x,y-33,s,21,color,'mm')
                target = front(marks['seam'][s])
                line([target,arm[s][2]],teal,2)
                dot(target,teal,10,target=True)
                dot(front(marks['ankles'][s]),teal,7,box=True,target=True)
                vec(arm[s][3]+[0,-30],marks['hand_dir'][s],gold)
    width = .5*marks['hem_span']*scale
    line([(505-width,1224),(505+width,1224)],teal,2)
    for x in (505-width,505+width):
        line([(x,1218),(x,1230)],teal,2)
    text(505,1251,'Hem span input: %.1f B  /  width only'%marks['hem_span'],18,teal,'mm')
    text(1200,1226,'+ depth toward camera',18,muted,'mm')
    text(1200,1250,'Not a measured profile',17,muted,'mm')
    line([(1438,170),(1438,1250)],grid)
    for s,x in zip(SIDES,(1873,2014)):
        text(x,237,s,23,palette[s],'mm')
    # Suppress negative zero on the sheet; JSON retains full floating residuals.
    def row(y,label,key,fmt='.2f'):
        text(1466,y,label,19,muted)
        for s,x in zip(SIDES,(1873,2014)):
            text(x,y,format(round(float(report[s][key]),2)+0.,fmt),21,palette[s],'mm')
    row(292,'Fixed shoulder to target  /  B','target_distance_B')
    row(341,'Neutral arm to cuff seam  /  B','neutral_seam_budget_B')
    row(390,'Fixed-cut shortfall  /  B','fixed_cut_shortfall_B')
    text(1466,444,'The budget above assumes the shoulder and sleeve cut',18)
    text(1466,475,'stay fixed. It is not the residual of the new pose.',18)
    line([(1466,512),(2062,512)],grid)
    text(1466,554,'04    /    SOLVED STATIONS',21,teal)
    row(609,'Elbow to seam change  /  B','seam_shift_along_forearm_B','+.2f')
    row(658,'Seam error  /  source px','projected_seam_error_px')
    row(707,'Hand direction delta  /  deg','wrist_tip_minus_hand_guide_deg','+.2f')
    text(1466,760,'3D link length change from standing  /  B',19)
    for i,label in enumerate(('Shoulder to elbow','Elbow to wrist','Wrist to predicted tip')):
        y = 805+44*i
        text(1466,y,label,19,muted)
        for s,x in zip(SIDES,(1873,2014)):
            text(x,y,f"{round(float(report[s]['arm_link_delta_B'][i]),4)+0.:+.4f}",19,palette[s],'mm')
    line([(1466,937),(2062,937)],grid)
    text(1466,981,'05    /    INTERPRETATION',21,teal)
    text(1466,1030,'Head pitch %+.1f deg, closed eyes. No neck translation.'%marks['head_deg'][1],19)
    text(1466,1070,'The wrist and hand tip are estimates, not source points.',19)
    text(1466,1110,'Direction compares wrist-to-tip with a broad guide.',19)
    text(1466,1150,'Each low stocking square is a surface proxy, not a joint.',19)
    text(1466,1190,'Check contact and occlusion on the assembled key.',19)
    line([(50,1286),(2062,1286)])
    text(50,1336,'TEAL    /    seam circles and stocking squares',19,teal)
    text(670,1336,'GOLD    /    parallel hand guides, not lengths',19,gold)
    text(2062,1336,'PURPLE + RED    /    projected joint chains, seam and tip',19,ink,'rm')
    image.resize(size,Image.Resampling.LANCZOS).save(path)


def solve(plan, packet):
    """Combine the two same-topology adapters without passing them study evidence."""
    from reach_arms import reach_arms
    from reach_lower import reach_lower
    marks = controls(packet)
    design = plan['design']
    figure = {k:design['figure'][k] for k in ('joint','leg','skirt','torso','frame')}
    arm_mesh, arms = reach_arms(figure,marks)
    leg_mesh, lower = reach_lower(figure,marks)
    if arm_mesh.keys() & leg_mesh.keys():
        raise ValueError('Overlapping cage assignments')
    cages = {**arm_mesh,**leg_mesh}
    for name,vertices in cages.items():
        p = np.asarray(vertices)
        if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
            raise ValueError('Invalid unrotated cage '+name)
    yaw,angles = marks['yaw_deg'],marks['head_deg']
    local = rotation(yaw).T@rotation(*angles)
    # As in posture.cervical, the upper endpoint of the existing throat
    # is the pivot. No observed head centre is available to fit a shift.
    cervical = dict(pivot_B=[0.,figure['frame']['eye']-153.,11.],shift_B=[0.,0.,0.])
    row = dict(arms=arms,lower=lower,anchors=marks,yaw=yaw,closed=True,aim=angles,
               head_local=local,cervical=cervical,
               registration=analyse(figure,marks,arms,lower))
    data = dict(schema='kite.postures/1', records={marks['id']:row},
                scope='One static open reach. Controls and station diagnostics only. '
                      'xvd = screen X, paper v down, forward depth from neck, all in B. '
                      'The fixed-cut shortfall assumes an immobile shoulder and original seam. '
                      'It is distinct from solved station error or an evaluated surface test.',
                plan={k:design[k] for k in ('calibration','figure')})
    return data,cages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new directory for this static pose')
    plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
    packet = json.loads((DRAW/'examples'/'reach_control.json').read_text(encoding='utf-8-sig'))
    data,cages = solve(plan,packet)
    row = data['records']['L061']
    encoded = json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,default=lambda a:a.tolist())
    args.out.mkdir(parents=True)
    chart(row['registration'],row['anchors'],args.out/'poses.png')
    (args.out/'joints.json').write_text(encoded+'\n',encoding='utf8')
    np.savez_compressed(args.out/'L061.npz',**cages)
    print('Inspect',args.out/'poses.png','before applying this static key.')


if __name__=='__main__':
    main()
