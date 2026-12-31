"""v016: the standing and gait books share the material pens of the atlas.

Apply colours before Paper records a mark. The live SVG, static sheet and
pressure log then agree; all the v015 construction passes remain untouched.
"""
import numpy as np

from figure import Board as Study
from figure_view import HeadPens as Portrait
from ink_eyes16 import ARCS, CROSS, CROSS_COLOR, FIBRES, GLINTS
from ink_horn16 import _cuts, rim
from ink_sleeve16 import armhole as cap_line
from occlusion import visible_strips
from ruler14 import rise

INK, FINE = '#151318', '#1e1c25'
WOOL, BLACK, SEAM = '#0d0c10', '#08080b', '#d4d1d6'
LINEN, PRESS = '#fffefd', '#eeedf0'
HAIR, BACK, CAST, SKIN = '#e1e1e3', '#e4e4e6', '#d5d5db', '#fdf3f2'


def iris_marks():
    """Pressure paths in chord coordinates; visage.eye projects and clips them."""
    def brush(x, y, width, pressure, tint):
        return dict(points=np.column_stack((x,y)), color='#'+bytes(tint).hex(),
                    width=width, pressure=pressure, opacity=1.)

    t = np.linspace(0., 1., 39)
    u, p = -np.cos(np.pi*t), np.sin(np.pi*t)
    zero = np.zeros_like(t)
    yield brush(zero, .932*u, 1.864, p, (11,11,15))
    yield brush(zero, -.105+.65*u, .916, p, (8,8,11))
    for a,b,r0,r1,width,tint in ARCS:
        theta = np.radians(a+t*(b-a))
        r = r0+t*(r1-r0)
        yield brush(r*np.cos(theta), r*np.sin(theta), 2*width, 4*t*(1.-t), tint)
    for angle,lean,r0,r1,width,tint in FIBRES:
        theta = np.radians(angle+lean*(1.-t)**2)
        r = r0+t*(r1-r0)
        yield brush(r*np.cos(theta), r*np.sin(theta), 2*width, (4*t*(1.-t))**.7, tint)
    for x,y,a,b,lean,tint in GLINTS:
        yield brush(x+b*lean*u, y+b*u, 2*a, p, tint)
    for axis,(length,half) in enumerate(CROSS):
        x,y = (length*u,zero) if axis==0 else (zero,length*u)
        yield brush(x, y, 2*half, p, CROSS_COLOR)


def _inside(sample, polygon):
    """Even-odd crossings against the closed, projected pen outline."""
    x,y = sample.T[:,:,None]
    a,b = polygon[:-1].T
    c,d = polygon[1:].T
    cross = (b > y) != (d > y)
    side = (d-b)*(x-a) - (c-a)*(y-b)
    return np.logical_xor.reduce(cross & ((side < 0)==(d>b)),axis=1)


class HeadPens(Portrait):
    """Use the old pen swatches as role keys, not image colour thresholds."""
    from paper_fringe16 import fringe_light
    iris_marks = staticmethod(iris_marks)
    _wash = {'#d8cfdf':'#c5c4ce', '#e5dfeb':BACK, '#eeeaf3':BACK, '#fffaf3':SKIN,
             '#ad7687':SKIN, '#fffdfa':LINEN, '#100d1b':BLACK, '#926571':'#fff9f7'}
    _fills = {
        '#dbadb6':'#f6dfdf', '#f6d6d9':'#ffeded',
        '#e5dfeb':BACK, '#eeeaf3':HAIR, '#b6a8c3':CAST, '#9d8eac':CAST,
        '#82758f':'#c5c4ce', '#c5b8d0':HAIR, '#ae3644':'#8d2530',
        '#272032':INK, '#5e3043':INK,
    }
    _inks = {
        '#7a4c58':(INK,1.23), '#9f5262':(INK,1.57), '#87404e':(INK,.82),
        '#352d40':(INK,1.51), '#62536e':(INK,1.92), '#443b4c':(INK,1.18),
        '#884d63':(INK,1.), '#483451':(FINE,1.38), '#3a2133':('#151019',1.16),
        '#6c2840':('#4f1826',1.), '#ffb6a1':('#ea8c88',1.), '#ce8183':('#e1a5ad',.84),
        '#6d3846':(INK,1.6), '#3e222f':(INK,1.26), '#ac5b60':('#d8979b',.75),
    }

    def __init__(self, page, project, ruler=None):
        super().__init__(page, project, ruler)
        self._far = None
        self._sweeps = []
        self._lids = []

    def horn_strokes(self, volume, horn, cut, tip):
        """Lift the four atlas paths onto the projected swept cells.

        Draw the *whole* far horn first. Its engraving must not resurface
        above the nearer horn in profile.
        """
        if self._far is None:
            self._far = volume, horn, cut, tip
            return
        self._horn(*self._far,-281,horn)
        self._horn(volume,horn,cut,tip,-278,None)

    def _horn(self, volume, horn, cut, tip, layer, near):
        super().fill(32,layer,horn,WOOL)
        rows,cols = volume.shape[:2]
        a = np.linspace(-np.pi,np.pi,271)
        u = cols*a/(2.*np.pi)
        j = np.floor(u).astype(int)
        rings = volume[:,j%cols]+(u-j)[None,:,None]*(volume[:,(j+1)%cols]-volume[:,j%cols])
        def project(s):
            v = s*rows
            i,k = v.astype(int), np.arange(len(a))
            return rings[i,k]+(v-i)[:,None]*(rings[i+1,k]-rings[i,k])

        paths,pens = [],[]
        for s,half,pressure in _cuts(a,np.cos(a)):
            q = project(s)
            band = (project(s+half)-project(s-half))[:,:2]
            tangent = np.gradient(q[:,:2],axis=0)
            d = tangent/np.linalg.norm(tangent,axis=1,keepdims=True).clip(1e-8)
            width = np.abs(d[:,0]*band[:,1]-d[:,1]*band[:,0])
            paths.append(q)
            pens.append(pressure*(.16+.84*np.minimum(1.,width/3.55)))
        for q,pen,runs in zip(paths,pens,visible_strips(volume,paths)):
            for run in runs:
                first = np.argmin(np.linalg.norm(q[:,:2]-run[0],axis=1))
                p = pen[first:first+len(run)]
                ds = np.linalg.norm(np.diff(run,axis=0),axis=1)
                if near is not None:
                    hidden = _inside(run[:-1],near)
                    if hidden.any():
                        # A fragment shorter than nine nib widths on the
                        # disappearing far horn reads as a stray sparkle.
                        p = p*rise(ds[~hidden].sum()/3.55,9.5,15.)
                if p[:-1]@ds > 2.:
                    super().ink(32,layer+1,run,'#f8f8f9',3.55,p,clip=cut)
        # The swept point can turn back over a different ring in projection.
        # Transfer pressure from its projected arc, not the head-space Y axis.
        cloud=np.vstack((volume[:,:,:2].reshape(-1,2),tip))
        delta=horn[:,None,:2]-cloud
        stations=np.argmin(np.einsum('ijk,ijk->ij',delta,delta),axis=1)//cols
        pen=rim(stations/rows)
        super().ink(32,layer+2,horn,BLACK,2.42,
                    .5*pen+.25*(np.roll(pen,1)+np.roll(pen,-1)))

    def fringe_cast(self, line, rings, basis, skin, bang):
        from master import complexion
        # Sample by arc, then recover depth from the nearest sweep stations.
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        s = np.linspace(0.,arc[-1],max(9,int(arc[-1]/2.)))
        edge = np.column_stack([np.interp(s,arc,col) for col in line.T])
        points = rings.reshape(-1,3)
        d = edge[:,None]-points[:,:2]
        w = (16.+np.sum(d*d,axis=2))**-2.
        depth = (w@points[:,2])/w.sum(axis=1)
        x,y,z = (np.column_stack((edge,depth))@basis).T
        gap = z-complexion(x,y)
        # Drawing axes: right, down, near. Release the tip over the lash.
        from cast16 import KEY
        direction = (basis @ [-KEY[0],KEY[1],-1.])[:2]
        delta = np.gradient(edge,axis=0)
        n = np.column_stack((delta[:,1],-delta[:,0]))
        n *= np.sign(np.sum(n*edge))
        n /= np.linalg.norm(n,axis=1,keepdims=True).clip(1e-8)
        power = rise(gap,0.,10.)*(.32+.68*rise(gap,3.,40.))
        power *= rise(y,-124.,-52.)*rise(abs(x),193.,162.)*rise(n@direction,-.16,.16)
        power *= rise(y,53.,24.)*(.62+.38*rise(abs(x),6.,54.)) if bang else .32
        if self._lids:
            rim = edge[:,None]-np.concatenate(self._lids)
            power *= rise(np.sqrt(np.sum(rim*rim,axis=2).min(1)),2.,15.)
        shift = power[:,None]*(.16*n+.84*direction)
        pressure = np.sum(shift*n,axis=1)
        # Opaque passes ordered by tone: a second leaf never darkens a first.
        ends = np.flatnonzero(np.diff(np.r_[False,pressure>.012,False]))
        for i,j in ends.reshape(-1,2):
            if j-i<3:
                continue
            cut = slice(max(i-1,0),j+1)
            a = edge[cut]
            for layer,tint,width in ((3.30,'#f4dde2',20.),(3.31,'#e4bfca',12.6)):
                b = a+width*shift[cut]
                self.ink(35,layer,.5*(a+b),tint,width,pressure[cut],
                         outline=np.vstack((a,b[::-1])),clip=skin)

    def _outside(self, points):
        """Lift the roots only inside silver; keep the outside profile closed.

        Probe one drawing unit along the outward normal. Even-odd crossings
        against earlier sweeps tell us which knots still touch paper.
        """
        path = np.asarray(points)[:,:2]
        tangent = np.gradient(path,axis=0)
        normal = np.column_stack((tangent[:,1], -tangent[:,0]))
        normal *= np.sign(np.sum(normal*path))
        sample = path + normal/np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-8)
        outer = np.ones(len(path),bool)
        for old in self._sweeps:
            outer &= ~_inside(sample,old)
        self._sweeps.append(path)
        return .82*outer

    def wash(self, a, b, stops, radial=False):
        tone = stops[0][1]
        if tone in self._wash:
            return self._wash[tone]
        return super().wash(a,b,stops,radial)

    def fill(self, stage, layer, points, color, **kw):
        if layer==15 and 'until' not in kw and len(points):
            self._lids.append(np.asarray(points)[:,:2])
        # Strobing glints and the old toothed fringe shadow.
        if color in ('#aa9ab8','#eeebf1','#f8f5fa','#fbf9ff','#9586a1'):
            return
        if color == '#b6a8c3' and stage == 45:
            return
        if kw.get('swatch') in ('#ff8c8f','#e48275','#fff8e9','#fa968e'):
            return
        if kw.get('swatch') == '#fa7f90':
            kw['alpha'] = .18
        color = self._fills.get(color,color)
        if color.startswith('#'):
            kw.pop('swatch',None)
        super().fill(stage,layer,points,color,**kw)

    def ink(self, stage, layer, points, color, width=1.4, pressure=(.05,.84,1.,.08), **kw):
        # Iris marks carry their own projected stroke outline. Never taper twice.
        if kw.get('outline') is None and kw.get('until') is None:
            if color not in self._inks or (color=='#352d40' and stage==48):
                return
            if color in ('#62536e','#352d40') and len(pressure)==len(points):
                pressure = np.clip((np.asarray(pressure)-.05)/.88,0.,1.)**.62
            if color=='#62536e' or (color=='#352d40' and stage in (43,45,46)):
                pressure = np.maximum(pressure,self._outside(points))
            elif color == '#443b4c' or (color=='#352d40' and layer==-249):
                self._sweeps.append(np.asarray(points)[:,:2])
            color,mul = self._inks[color]
            width *= mul
        super().ink(stage,layer,points,color,width,pressure,**kw)


class Board(Study):
    portrait_scale=1.3
    head_pens = HeadPens
    _wash = {'#1d1921':WOOL, '#484248':WOOL, '#1b1821':WOOL,
             '#1a1721':'#100f13', '#15121a':'#0c0b0e', '#5a5358':'#121115',
             '#d7c7dc':LINEN, '#9d879f':LINEN, '#302433':'#d8d4df', '#efcdd0':SKIN}
    _fills = {
        '#1b1821':BLACK, '#2b282c':WOOL, '#484248':'#141318',
        '#272032':INK, '#5f595e':'#262329', '#14121c':BLACK, '#bdafb9':WOOL,
        '#fffdfc':LINEN, '#f5eef5':LINEN, '#d7c7dc':PRESS,
        '#9d879f':'#d8d7db', '#716477':'#f4f2f5', '#cbb7d2':'#e1dfe6',
    }
    _inks = {
        '#b198ae':LINEN, '#ded2da':LINEN, '#cbbdc4':SEAM, '#dbcbd2':'#a5a2a9',
        '#dfcdd8':'#5f5b64', '#c3afc8':'#a9a5ac',
        '#a887a4':'#b2a9b6', '#b89aad':'#a59da9', '#caa2b4':'#c6b9c1',
        '#a57c94':'#aca1ac', '#c5b0ce':'#d2cad5', '#98728f':'#aaa3b1',
        '#fffdf9':LINEN, '#ffffff':LINEN, '#fffdfc':LINEN, '#493b4b':LINEN,
        '#a1959c':'#403c44', '#171519':BLACK, '#d7c7dc':SEAM,
    }

    def wash(self, a, b, stops, radial=False):
        tone = stops[0][1]
        if tone in self._wash:
            return self._wash[tone]
        # Only a narrow cast under the hem or in the cuff, then flat white.
        if tone in ('#baa6bf', '#bba6c0', '#a28cac'):
            split,light = (.082,'#f4f0f4') if tone=='#baa6bf' else (.56,'#fff9f8')
            stops = [(0.,'#e1dfe6'),(split*.61,'#efedf1'),(split,light),(1.,light)]
        return super().wash(a,b,stops,radial)

    def armhole(self, stage, base, face, v, angle, side, k, clip):
        """Project the atlas bias seam on the visible, posed sleeve chart."""
        a = np.linspace(-1.39,1.37,97)
        t,height,width = cap_line(a)
        def project(row):
            i = np.searchsorted(v,row)-1
            s = (row-v[i])/(v[i+1]-v[i])
            left = np.interp(row,v,angle[:,0])
            right = np.interp(row,v,angle[:,-1])
            f = ((side*a-left)%(2.*np.pi))/(right-left)
            j = np.clip(f,0.,1.)*(face.shape[1]-1)
            lo = np.minimum(j.astype(int),face.shape[1]-2)
            def across(ix):
                return face[ix,lo]+(j-lo)[:,None]*(face[ix,lo+1]-face[ix,lo])
            return (1.-s[:,None])*across(i)+s[:,None]*across(i+1), f<=1.

        q,visible = project(t)
        dt = width/(2.*height)
        band = project(t+dt)[0]-project(t-dt)[0]
        ids = np.flatnonzero(visible)
        for run in np.split(ids, np.flatnonzero(np.diff(ids)>1)+1):
            if len(run)<3:
                continue
            # Measure perpendicular to the curve, not along the sleeve.
            d = np.gradient(q[run],axis=0)
            u = d/np.linalg.norm(d,axis=1,keepdims=True).clip(1e-8)
            full = 1.3*k*k*1.24
            pressure = np.abs(u[:,0]*band[run,1]-u[:,1]*band[run,0])/full
            super().ink(stage,base+1.42,q[run],SEAM,full,pressure,clip=clip)

    def fill(self, stage, layer, points, color, **kw):
        if 11 <= stage <= 15:
            color = self._fills.get(color,color)
            if color.startswith('#'):
                kw.pop('swatch',None)
            elif stage in (11,13):
                kw['swatch'] = '#fff9f8' if stage==13 else '#f4f0f4'
        super().fill(stage,layer,points,color,**kw)

    def ink(self, stage, layer, points, color, width=1.4, pressure=(.05,.84,1.,.08), **kw):
        if stage in (11,15) and not (color=='#9d879f' and width>3.):
            width *= (self.portrait_scale/1.3)**(.82 if color=='#774750' else .46)
        if 11 <= stage <= 15:
            if color == '#b198ae':
                pressure = (.49,.89,.78,.81,.61)
                width *= 1.15
            if color == '#dbcbd2':
                # Just above the black contour, still clipped to sewn cloth.
                layer += 1.65
                width *= 1.45
                kw['alpha'] = .9
            if color == '#9d879f':
                color = '#e2dfe5' if width>3. else '#bfbdc4' if stage==14 else '#88828a'
            else:
                color = self._inks.get(color,INK)
            width *= .96 if width<=1.1 else .83
        super().ink(stage,layer,points,color,width,pressure,**kw)
