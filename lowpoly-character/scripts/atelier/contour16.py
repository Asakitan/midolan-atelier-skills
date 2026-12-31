"""Surface-specific display pressure, in neutral 2 mm grids.

From I00 / I04 use ~1 grid on the main silhouettes. Allow the pen to
release sooner inside the cheek and at a hidden overlock. A front-facing
painted seam does not need a second geometric contour.
"""
import numpy as np

from hair_dye15 import chart

WIDTH = dict(Head=.93, Neck=.84, Ears=1., Horns=.64, HairShell=1.05,
             HairFront=1.12, HairBack=1.21, Bangs=.81, Torso=.84, Collar=.83,
             Jabot=.78, Placket=.53, Skirt=.56, Sleeves=.66, Cuffs=.95, Hands=.67, Legs=1.08)
SWATCH = dict(Midolan_Ink='0b0a0e', Atelier_Hair='14131b',
              Atelier_Skin='281821', Atelier_Cloth='19161d')


def _ribbon(name):
    from ruler14 import rise
    u, v, h, k = chart(name).T
    i = np.abs(k)
    outer = np.where(k > 0., u, 1.-u)
    lead = rise(v,.06,.39)
    tail = 1.-.89*rise(v,.928,1.)
    if name == 'Bangs':
        # Two central leaves pass behind their neighbours. Hold back only
        # their buried lips so a pointed crest never sprouts ink freckles.
        leaf = rise(v,.49,.73)*(.80+.13*outer)*(1.-.73*rise(v,.93,1.))
        hidden = ((k==-4)|(k==5))*rise(outer,.66,.96)*rise(v,.93,.82)
        wisp = (.13+.73*rise(h,.69,1.))*tail*rise(v,.13,.31)
        # Let the two painted forks meet the aperture before the shell
        # takes over. Keep the crest of the buried temple thread.
        leaf *= np.where((i==2)|(i==7),rise(v,.713,.80),1.)
        wisp *= np.minimum(1.,rise(h,.54,.98)*rise(v,.07,.38)+rise(v,.65,.90))
        # The painted strokes own the fringe. Fold back the hidden sides
        # of the four middle leaves; keep the rims of the two openings.
        face = rise(h,.04,.64)
        face = np.where((i==3)|(i==6),np.maximum(face,rise(outer,.33,.75)),face)
        # The third lip still closes a tiny slit in three-quarter profile.
        face = np.maximum(face,(k==-3)*rise(v,.875,.777))
        face = np.where((i>=3)&(i<=6),face*rise(v,1.,.965),1.)
        thread = .65*rise(h,.73,1.)*rise(v,.14,.31)*rise(v,.96,.73)
        return np.where(i<=8,leaf*(1.-hidden)*face,np.where(i>=10,thread,wisp))
    if name == 'HairFront':
        # Keep the return at the cheek and ear, not a second line along
        # its neighbour. A thin filament can still carry the profile crest.
        wing = (.17+.81*lead)*(.86+.14*outer)
        # The inner lip rolls underneath the curl beside the ear.
        wing *= 1.-(i==1)*rise(outer,.43,.04)*rise(v,.80,.887)*rise(v,.977,.944)
        wing *= 1.-(k==4)*rise(outer,.56,.957)*rise(v,.395,.588)*rise(v,.833,.742)
        # One firm cheek turn and a softer return under it. Let the collar
        # cut through the inside of the mantle without a broken double rim.
        frame = .02+.97*rise(v,.22,.51)
        frame *= np.where(i==6,1.-rise(outer,.44,.94)*rise(v,.81,.706),
                          1.-.52*outer*rise(v,.91,.56))
        jaw = (.19+.81*rise(v,.37,.64))*(.46+.45*outer)
        jaw *= 1.-.45*rise(outer,.60,.02)*rise(v,.78,.91)
        frame *= np.where(i==7,jaw,1.)
        frame *= 1.-.36*(i==8)*outer*rise(v,.68,.83)
        arch = (.42+.58*rise(v,.00,.14))*(.28+.72*outer)*rise(v,.90,.47)
        fine = .62*rise(h,.80,1.)*lead*(i>10)
        release = 1.-.31*rise(v,.95,1.)
        return release*np.select([i<=5,i<=8,i==11],[wing,frame,arch],fine)
    # The raised face of lock 1, then the outer lip of 2, form the long
    # profile below the horn. Leave the central parting to the atlas.
    spine = .875*rise(h,.01,.64)
    crown = spine*rise(v,.96,.85)
    ledge = .84*rise(outer,.22,.49)*rise(v,.61,.50)*rise(v,.02,.11)
    # The two broad interior panels carry the ink on their raised faces.
    # A second, almost weightless outline splits into dots when they move.
    inner = (i==2)*ledge
    sweep = (.14+.86*lead)*(.74+.19*outer+.06*np.sin(5.*v+.39*k))
    sweep = np.maximum(sweep,(i==7)*spine*rise(v,.49,.34)*rise(outer,.21,.49))
    # Delay the interior lips behind the ear; both outer curves stay visible.
    tucked = rise(outer,.45,.01)*rise(v,.47,.29)
    sweep *= 1.-.93*((i==7)|(i==8))*tucked
    # As the fourth leaves return, unload the internal crossing. The
    # exposed sides keep their weight until the silver waist overlap.
    lip = (i==4)*rise(v,.738,.814)*rise(v,.977,.945)
    tip = (k==4)*rise(v,.643,.71)*rise(v,.818,.767)
    sweep *= 1.-lip*rise(u,.48,.23)*rise(h,.70,.02)-tip*rise(u,.23,.5)*rise(h,-.70,0.)
    sweep *= 1.-(k==4)*rise(v,.74,.841)
    # A fold receding along the viewing axis can briefly reveal its own
    # raised rim. Unload the inward crest, not the lip in silhouette.
    sweep *= 1.-.89*(k==-8)*rise(h,.709,.99)*rise(v,.806,.862)*rise(v,.99,.916)
    sweep *= 1.-(k==6)*rise(v,.541,.60)*rise(v,.713,.658)*rise(u,.5,.77)*rise(h,-.7,0.)
    sweep *= 1.-.46*(k==6)*rise(v,.906,.944)*rise(h,-.70,0.)*(1.-.60*rise(h,0.,.7))
    hook = (.11+.54*rise(v,.37,.74))*(.69+.31*outer)
    # Unload only the root-side edge of the two shoulder overlaps.
    # Their raised faces, outside lips and flying tips keep full pressure.
    hook *= 1.-((i==13)|(i==14))*rise(outer,.62,.08)*rise(v,.88,.624)
    inset = (k==14)*rise(v,.49,.673)*rise(v,.927,.806)
    hook *= 1.-.72*inset*rise(h,-.02,-.68)*rise(outer,.3,.74)
    return tail*np.select([i==1,i<=3,(i>=13)&(i<=17)],[crown,inner,hook],sweep)


def _pressure(name, p):
    from ruler14 import rise
    x,y,z = p.T
    a = np.abs(x)
    if name in ('HairFront','HairBack','Bangs'):
        w = _ribbon(name)
        if name == 'HairFront':
            # The buried lip at the split must not double the painted arc.
            inner = rise(a,26.,21.)*rise(a,3.,8.)*rise(z,794.,799.)
            w *= 1.-inner*rise(z,812.,808.)*rise(y,-46.,-43.)
        return w
    if name == 'HairShell':
        # Release only the forward wall beneath the two visible peaks.
        hidden = rise(a,11.,6.)*rise(y,-9.,-15.)*rise(z,804.,810.)
        return (1.-hidden)*(.48+.49*rise(z,643.,780.)+.37*rise(a,63.,96.)*rise(z,743.,650.))
    if name == 'Head':
        return .81+.16*rise(z,722.,693.)+.03*rise(a,10.,36.)
    if name == 'Neck':
        return .92-.52*rise(z,684.,666.)
    if name == 'Ears':
        return (.61+.38*rise(a,45.,64.))*(1.-.09*rise(a,77.,84.))
    if name == 'Horns':
        from ink_horn16 import chart as sweep, rim
        return rim(sweep(name)[:,0])
    if name == 'Hands':
        return .80+.15*rise(z,398.,424.)-.14*rise(z,378.,360.)
    if name == 'Legs':
        # Keep the floor under the feet and the inside of the ankles light.
        calf = rise(z,45.,130.)*rise(z,303.,212.)
        return (.68+.17*rise(z,12.,67.)+.14*calf-.19*rise(a,19.,3.))*(.62+.38*rise(z,0.,3.))
    j = np.arange(len(z))
    if name == 'Sleeves':
        return np.interp(j//40%23,[0,3,10,17,21,22],[.19,.83,.90,.98,.8,.36/WIDTH[name]])
    if name == 'Cuffs':
        # Equal absolute thickness on the 40 shared seam points per arm.
        return np.interp(j//40%12,[0,2,7,9,10,11],[.36/WIDTH[name],.84,.98,.87,.48,.17])
    if name == 'Collar':
        return np.where(j<96,.74,.42+.49*rise((j-96)//80,2.,7.))
    if name == 'Jabot':
        return np.where(j<64,.09,np.interp((j-64)//28,[0,3,5,6,7],[.59,.97,.85,.48,.23]))
    if name == 'Placket':
        # A narrow rim on the convex face of each pleat. No false contour
        # on the studs, flat open edges or the hidden seam under the cape.
        from ink_linen16 import chart as panel
        u,v,group=panel(name).T
        fold=np.interp(u,[0.,.23,.55,.84,1.],[0.,.24,1.,.22,0.])
        fold*=np.interp(v,[0.,.2,.7,1.],[.08,.79,.96,.05])
        ridge=np.interp(abs(u),[0.,6.4,7.4],[.97,.24,0.])
        ridge*=np.interp(v,[0.,.18,.85,1.],[.06,1.,1.,.22])
        return np.where(group<6.,fold,np.where(group==6.,ridge,0.))
    if name == 'Torso':
        return .95-.58*rise(z,623.,652.)-.39*rise(z,594.,576.)
    if name == 'Skirt':
        return np.interp(j//80,[0,5,11,16,17,19],[.64,.7,.95,.91,.27,.13])
    raise KeyError(name)


def _weights(ob):
    slot = ob.vertex_groups['Contour'].index
    return np.array([next((g.weight for g in v.groups if g.group==slot),0.)
                     for v in ob.data.vertices],np.float32)


def _emission(ob):
    mat = ob.data.materials[1]
    return next(n.inputs['Color'] for n in mat.node_tree.nodes if n.type=='EMISSION')


def apply(scene):
    """Add the side placket nib to the existing display; never a skin influence."""
    import bpy
    from lowpoly import SCALE
    trim=scene.objects['Placket']
    trim.data.materials.append(bpy.data.materials['Atelier_Cloth'])
    rim=trim.modifiers.new('Outline','SOLIDIFY')
    rim.offset,rim.use_flip_normals,rim.use_rim=1.,True,False
    rim.material_offset=1
    rim.show_viewport=False
    for name,width in WIDTH.items():
        ob = scene.objects[name]
        shell = ob.modifiers['Outline']
        col = SWATCH[ob.data.materials[1].name]
        srgb = np.array(list(bytes.fromhex(col)))/255.
        linear = np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
        _emission(ob).default_value = (*linear,1.)
        p = np.array([v.co[:] for v in ob.data.vertices])/SCALE
        import hymme16
        import parting16
        fitted = hymme16.register(name,p)
        pressure = _pressure(name,fitted)
        if name in ('HairShell','HairFront'):
            pressure = parting16.pressure(name,fitted,pressure,chart(name) if name=='HairFront' else None)
        if name == 'Head':
            # Never widen or repopulate a masked orbital vertex.
            pressure = np.minimum(pressure,_weights(ob))
        groups = ob.vertex_groups
        active = groups.active_index if len(groups) else None
        group = groups.get('Contour') or groups.new(name='Contour')
        if active is not None:
            groups.active_index = active
        # Batch nearby values, except on the two pre-indexed sleeve/cuff
        # halves: rounding their shared 0.36 grid stitch independently splits it.
        levels = pressure if name in ('Sleeves','Cuffs') else np.rint(128.*pressure)/128.
        for level in np.unique(levels):
            if name=='Head' and not level:
                continue
            ids = np.flatnonzero(levels==level).tolist()
            group.add(ids,float(level),'REPLACE')
        shell.thickness = width*SCALE
        shell.vertex_group = group.name
        shell.thickness_vertex_group = 0.


def export_ink(ob):
    """Temporary export process only, before removing the display modifier."""
    from lowpoly import SCALE
    shell = ob.modifiers.get('Outline')
    if shell is None:
        return
    ob['ink_color_linear'] = list(_emission(ob).default_value[:3])
    ob['ink_width_grid'] = shell.thickness/SCALE
    attr = ob.data.attributes.new(name='_INK',type='FLOAT',domain='POINT')
    attr.data.foreach_set('value',_weights(ob))
