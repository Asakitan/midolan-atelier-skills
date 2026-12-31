"""Read display pressure from the exported skin, not Blender's vertex order."""
import numpy as np

from contour16 import SWATCH, WIDTH


def read_ink(m):
    errors, seams = [], {}
    points = splits = masked = pieces = 0
    split_err = orbit_mm = 0.
    for name, (index, _, p, *_) in m.parts.items():
        node = m.doc['nodes'][index]
        source = m.doc['meshes'][node['mesh']]['primitives']
        fields = [pr['attributes'].get('_INK') for pr in source]
        extra = node.get('extras', {})
        if name not in WIDTH:
            if any(j is not None for j in fields) or {'ink_width_grid','ink_color_linear'} & extra.keys():
                errors.append(f'{name}: unexpected display ink')
            continue

        family = ('Atelier_Hair' if name.startswith('Hair') or name=='Bangs' else
                  'Atelier_Skin' if name in ('Head','Neck','Ears') else
                  'Atelier_Cloth' if name in ('Cuffs','Hands','Legs','Jabot','Placket') else 'Midolan_Ink')
        s = np.array(list(bytes.fromhex(SWATCH[family])))/255.
        target = np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
        rgb = np.asarray(extra.get('ink_color_linear'))
        width = extra.get('ink_width_grid')
        if (rgb.shape!=(3,) or rgb.dtype.kind not in 'fiu' or not np.allclose(rgb,target,atol=1.e-6,rtol=0.)
                or type(width) not in (float,int) or not np.isclose(width,WIDTH[name],atol=1.e-6,rtol=0.)):
            errors.append(f'{name}: missing or incorrect linear ink RGB / width in grids')
            continue
        if any(j is None or m.doc['accessors'][j]['componentType']!=5126 or
               m.doc['accessors'][j]['type']!='SCALAR' for j in fields):
            errors.append(f'{name}: expected _INK float scalar on every primitive')
            continue
        w = np.concatenate([m.glb.array(j)[:,0] for j in fields]).astype(float)
        if len(w)!=len(p) or w.min()<0. or w.max()>1. or not np.ptp(w):
            errors.append(f'{name}: expected one varying pressure per point in [0,1]')
            continue

        # Blender splits corners at UV cuts, but copies the same bind position.
        xyz, first, weld = np.unique(p,axis=0,return_index=True,return_inverse=True)
        weld = weld.ravel()
        pieces += 1
        points += len(first)
        splits += len(p)-len(first)
        err = float(np.max(abs(w-w[first][weld])))
        split_err = max(split_err,err)
        if err>1.e-6:
            errors.append(f'{name}: split point pressure mismatch {err:g}')
        if name=='Head':
            # Walk orbits.socket from the two 72-valent poles through the
            # eighteen cup rings and the common lip, including every UV copy.
            faces = weld[m.triangles[name]]
            mask = np.bincount(faces.ravel(),minlength=len(first))==72
            for _ in range(19):
                mask[faces[mask[faces].any(axis=1)]] = True
            masked = int(mask.sum())
            orbit_mm = float((w[mask[weld]]*width*2.).max(initial=0.))
            if masked!=2738 or orbit_mm>1.e-6:
                errors.append(f'Head: {masked}/2738 guarded cup points; peak ink {orbit_mm:g} mm')
        if name in ('Sleeves','Cuffs'):
            seams[name] = dict(zip(map(tuple,xyz),w[first]*width*2.))

    # The 775 placket vertices include ten touching pleat pairs.
    if pieces!=len(WIDTH) or points!=34788:
        errors.append(f'Display hulls: {pieces}/{len(WIDTH)} meshes, {points}/34788 unique points')
    black, white = (seams.get(k,{}) for k in ('Sleeves','Cuffs'))
    stitch = black.keys() & white.keys()
    ends = [int(sum(sign*p[0]>0 for p in stitch)) for sign in (1,-1)]
    error_mm = max((max(abs(black[k]-white[k]),abs(black[k]-.72),abs(white[k]-.72))
                    for k in stitch),default=0.)
    if ends!=[40,40] or error_mm>1.e-5:
        errors.append(f'0.72 mm wrist ink: {ends} stitches; error {error_mm:g} mm')
    return dict(meshes=pieces,points=points,split_copies=splits,split_pressure_error=split_err,
                cup_points=masked,cup_peak_mm=orbit_mm,stitch_points_LR=ends,
                stitch_width_error_mm=float(error_mm)), errors
