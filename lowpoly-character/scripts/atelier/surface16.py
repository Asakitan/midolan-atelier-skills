"""A flat ink edition of the same UV islands, in tissue and garment coordinates."""
from functools import partial

import hymme16
import ink_cape16
import ink_eyes16
import ink_glove16
import ink_hair16
import ink_horn16
import ink_linen16
import ink_skin16
import ink_skirt16
import ink_sleeve16
import waist16
import wing16


# Keep families explicit. Jaw, sclera and cornea must agree at the lid,
# and the needle line of the sleeve has to match the folded cuff.
FAMILIES = {
    ink_eyes16: ('EyeLeft','EyeRight','Lashes'),
    ink_skin16: ('Head','Neck','Ears'),
    ink_horn16: ('Horns',),
    ink_hair16: ('HairFront','HairBack','HairShell','HairSilk','Bangs'),
    ink_cape16: ('Collar','Jabot'),
    ink_linen16: ('Torso','Placket'),
    ink_sleeve16: ('Sleeves','Cuffs'),
    ink_glove16: ('Hands','Legs'),
    ink_skirt16: ('Skirt',),
}
CHARTS = ('Head','Ears','Lashes','Horns','Collar','Jabot','Placket','Sleeves','Cuffs')


def _brush(key,ink,undercoat,rgb,p,n,*fields):
    # The raised panel uses its own 3 columns only on the final pass.
    p=hymme16.register(key,p)
    if key in ('Torso','Placket','Skirt'):
        p=waist16.raw(wing16.register(key,p))
    if undercoat:
        rgb=undercoat(rgb,p,n,*fields[:1]) if key=='Torso' else undercoat(rgb,p,n)
    return ink.shade(key,rgb,p,n,*fields)


def separate(previous,charts):
    """Reuse local v015 value marks only where the final pigment reads them."""
    brushes={}
    charts=dict(charts)
    for ink,parts in FAMILIES.items():
        for key in parts:
            if key in CHARTS:
                charts[key]=ink.chart(key)
            wash=previous[key] if key in ('Hands','Legs','Torso','Placket') else None
            brushes[key]=partial(_brush,key,ink,wash)
    return brushes,charts


def ink_columns(ob, chart):
    """Lend the visible ink lanes more texels, without moving a single island edge."""
    import numpy as np
    from ruler14 import rise
    me = ob.data
    corners = me.uv_layers['UVMap'].data
    ids = np.array([loop.vertex_index for loop in me.loops])
    old = np.empty((len(chart),2))
    old[ids] = np.array([item.uv[:] for item in corners])
    touched = np.zeros(len(chart),bool)
    # The split at 6 and its adjacent 5/7 are fixed. Slide only 0..4
    # between the original meridians, fading back near the tip and root.
    src = np.arange(7.)
    # The upper canopy pens run between the central meridians, whereas
    # the hooked ends further down turn into the outer lane.
    lanes = {
        1: np.array([0.,.46,.90,3.,5.10,5.54,6.]),
        2: np.array([0.,.43,1.50,3.82,5.10,5.56,6.]),
        3: np.array([0.,.50,.96,2.24,4.94,5.50,6.]),
        4: np.array([0.,.40,2.55,4.80,5.20,5.60,6.]),
        6: np.array([0.,.40,.80,1.25,4.65,5.15,6.]),
    }
    # The low crescent shares the new 6 return, not the outer fan.
    lanes[18] = lanes[6]
    return_lane = np.array([0.,.40,.84,1.38,3.65,5.61,6.])
    for code in np.unique(chart[:,3]):
        if 13 <= abs(code) <= 17:
            dst = return_lane
        elif abs(code) in lanes:
            dst = lanes[abs(code)]
        else:
            continue
        # Exclude the separate root cap and terminal fan vertex.
        rows = np.flatnonzero(chart[:,3]==code)[8:-1].reshape(-1,8)
        rows = rows[:,[7,0,1,2,3,4,5]]
        if code < 0:
            rows = rows[:,::-1]
        v = chart[rows[:,0],1,None]
        # On 2 the pen crosses u=.23 near the narrowing tip; feed both
        # adjoining cells at that crossing, never the whole crown.
        if abs(code)==2:
            dst = dst + (lanes[4]-dst)*rise(v,.715,.83)
        t = src + (dst-src)*rise(v,.15,.39)*rise(v,1.,.94 if abs(code)==2 else .90)
        j = t[:,1:6].astype(int)
        i = np.arange(len(rows))[:,None]
        a,b = old[rows[i,j]],old[rows[i,j+1]]
        old[rows[:,1:6]] = a+(b-a)*(t[:,1:6]-j)[:,:,None]
        touched[rows[:,1:6]] = True
    for i in np.flatnonzero(touched[ids]):
        corners[int(i)].uv = old[ids[i]]


def paper_light():
    """Keep form lighting subordinate to drawn value groups, also in profile."""
    import bpy
    for name,tint in (('Midolan_Toon',(.944,.942,.955,1.)),
                      ('Midolan_Face',(.997,.991,.993,1.)),
                      ('Atelier_Hosiery',(.976,.973,.982,1.))):
        nodes=bpy.data.materials[name].node_tree.nodes
        shadow=next(node.color_ramp for node in nodes if node.type=='VALTORGB')
        shadow.elements[0].color=tint
