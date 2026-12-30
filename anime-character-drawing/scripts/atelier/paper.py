"""Ordered, reproducible pressure strokes and fills. No input images or fonts.

The static SVG and the replay use the same paths. Paint order within each
layer is independent of the time at which the artist worked on that layer.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _xy(points):
    return ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)


def _d(points):
    return 'M' + _xy(points) + 'Z'


def stroke_outline(xy, width):
    """Offset a centre line by its true normal. Width may vary at every knot."""
    delta = np.gradient(xy, axis=0)
    tangent = delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(1.e-8)
    offset = np.column_stack([-tangent[:, 1], tangent[:, 0]]) * (.5*width[:, None])
    return np.vstack([xy+offset, (xy-offset)[::-1]])


class Paper:
    def __init__(self, phases, *, size=1280, zoom=1.46, pivot=(625, 572)):
        self.size, self.zoom, self.pivot = size, zoom, np.array(pivot)
        self.phases = phases
        self.defs, self.layers, self.records = [], defaultdict(list), []

    def xy(self, points):
        return np.asarray(points, float)[..., :2]*self.zoom+self.pivot

    def reference(self, tag, attrs, contents):
        key = f'd{len(self.defs)}'
        self.defs.append(f'<{tag} id="{key}" {attrs}>{contents}</{tag}>')
        return f'url(#{key})'

    def clip(self, points):
        return self.reference('clipPath', '', f'<path d="{_d(self.xy(points))}"/>')

    def wash(self, a, b, stops, radial=False):
        """Local linear span or rotated ellipse in drawing units."""
        data = []
        for frac, color, *alpha in stops:
            data.append(f'<stop offset="{frac:.5f}" stop-color="{color}" stop-opacity="{alpha[0] if alpha else 1}"/>')
        x, y = self.xy(a)
        if radial:
            rx, ry, *angle = b
            theta = angle[0] if angle else 0.
            c, s = np.cos(theta)*self.zoom, np.sin(theta)*self.zoom
            kind = 'radialGradient'
            coord = (f'cx="0" cy="0" r="1" gradientTransform="matrix('
                     f'{rx*c:.4f} {rx*s:.4f} {-ry*s:.4f} {ry*c:.4f} {x:.3f} {y:.3f})"')
        else:
            x2, y2 = self.xy(b)
            coord = f'x1="{x:.3f}" x2="{x2:.3f}" y1="{y:.3f}" y2="{y2:.3f}"'
            kind = 'linearGradient'
        return self.reference(kind, f'gradientUnits="userSpaceOnUse" {coord}', ''.join(data))

    def _record(self, stage, layer, geometry, xy, color, pressure, width,
                *, alpha=1., clip=None, until=None, fade=(), swatch=None):
        if alpha <= 0:
            return
        seq = len(self.records)
        id_ = f'm{seq}'
        mode = 'stroke' if width else 'fill'
        alpha = min(1., float(alpha))
        stroke = dict(id=id_, stage=int(stage), xy=xy.round(2).tolist(),
                      p=np.asarray(pressure).round(4).tolist(), width=round(float(width), 3),
                      color=swatch or color, kind=mode, opacity=round(alpha, 3))
        data = f'<path id="{id_}" {geometry} opacity="{alpha:.4f}"/>'
        if clip is not None:
            for ref in ([clip] if isinstance(clip, str) else clip):
                data = f'<g clip-path="{ref}">{data}</g>'
        if width:
            arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            stroke['s'] = arc.round(3).tolist()
        self.records.append(stroke)
        self.layers[layer].append((stage, until, tuple(fade), data))

    def fill(self, stage, layer, points, color, *, center=None, **kwargs):
        xy = self.xy(points)
        if len(xy) < 3 or np.any(xy.max(0)<0) or np.any(xy.min(0)>self.size):
            return
        pos = np.atleast_2d(xy.mean(0) if center is None else self.xy(center))
        self._record(stage, layer, f'd="{_d(xy)}" fill="{color}"', pos, color, [1.], 0., **kwargs)

    def ink(self, stage, layer, points, color, width=1.4, pressure=(.05,.84,1.,.08),
            *, dash=None, outline=None, **kwargs):
        xy = self.xy(points)
        pad = width*self.zoom*.5
        if len(xy) < 2 or np.any(xy.max(0)<-pad) or np.any(xy.min(0)>self.size+pad):
            return
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if arc[-1] < .005:
            return
        width = float(width)*self.zoom
        p = np.atleast_1d(pressure)
        if len(p) != len(xy):
            # A two-point guide still needs interior samples for a tapered tip.
            if len(xy) < len(p):
                grid = np.linspace(0., arc[-1], max(12, len(p)))
                xy = np.column_stack([np.interp(grid, arc, col) for col in xy.T])
                arc = grid
            p = np.interp(arc/arc[-1], np.linspace(0.,1.,len(p)), p)
        p = np.clip(p, 0, 1)
        if outline is not None:
            geom = f'd="{_d(self.xy(outline))}" fill="{color}"'
        elif dash is not None or np.ptp(p) < .001:
            trace = '' if dash is None else ' stroke-dasharray="'+' '.join(f'{d*self.zoom:.2f}' for d in dash)+'"'
            geom = (f'd="M{_xy(xy)}" stroke="{color}" stroke-width="{max(.001,width*p.mean()):.3f}"'
                    f' stroke-linejoin="round" stroke-linecap="round" fill="none"{trace}')
        else:
            geom = f'd="{_d(stroke_outline(xy, width*p))}" fill="{color}"'
        self._record(stage, layer, geom, xy, color, p, width, **kwargs)

    def svg(self, stage=None, live=False):
        last = len(self.phases)-1 if stage is None else stage
        size = self.size
        body = [f'<svg xmlns="http://www.w3.org/2000/svg" id="art" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
                '<defs>', *self.defs, '</defs>', '<rect width="100%" height="100%" fill="#fffdfb"/>']
        for layer in sorted(self.layers):
            previous = None
            for first, end, fade, element in self.layers[layer]:
                if not live and (first > last or end is not None and last > end):
                    continue
                if live:
                    attr = '' if end is None else f' data-to="{end}"'
                    if fade:
                        attr += ' data-fade="' + ','.join(f'{a}:{b}' for a,b in fade) + '"'
                else:
                    alpha = next((b for a,b in reversed(fade) if a<=last), 1)
                    attr = f' opacity="{alpha}"' if alpha != 1 else ''
                if previous != attr:
                    if previous is not None:
                        body.append('</g>')
                    body.append(f'<g{attr}>')
                    previous = attr
                body.append(element)
            if previous is not None:
                body.append('</g>')
        return ''.join(body) + '</svg>'

    def log(self, title, pose, focus):
        seq = sorted(self.records, key=lambda op:op['stage'])
        count = [0]*len(self.phases)
        for op in seq:
            count[op['stage']] += 1
        stages = [dict(section=section,title=name,note=note,count=c)
                  for (section,name,note), c in zip(self.phases, count)]
        return dict(title=title, pose=pose, focus=focus, stages=stages, marks=seq)

    def export(self, folder, stem, book, *, scale=1, replay=True):
        folder.mkdir(parents=True, exist_ok=True)
        svg = self.svg()
        (folder / (stem+'.svg')).write_text(svg, encoding='utf8')
        png(svg, folder / (stem+'.png'), self.size, scale)
        if replay:
            template = Path(__file__).with_name('folio.html').read_text(encoding='utf8')
            raw = json.dumps(book, ensure_ascii=False, separators=(',',':'), allow_nan=False)
            # Mark attributes, gradient definitions and clips are in the SVG;
            # the companion log describes the actual brush trajectory, not fills.
            (folder/(stem+'.json')).write_text(raw, encoding='utf8')
            doc = template.replace('<!--ART-->', self.svg(live=True)).replace('/*BOOK*/null', raw.replace('<', r'\u003c'))
            (folder/(stem+'.html')).write_text(doc, encoding='utf8')


def png(svg, dest, size, scale, *, bounds=None):
    """Rasterize this vector drawing directly; no photograph or image editing."""
    import skia
    left,top,width,height=bounds or (0.,0.,size,size)
    # MemoryStream borrows this buffer until the DOM has finished parsing it.
    raw = svg.encode('utf8')
    stream = skia.MemoryStream(raw)
    doc = skia.SVGDOM.MakeFromStream(stream)
    if doc is None:
        raise ValueError('Invalid drawing')
    surface = skia.Surface(round(width*scale),round(height*scale))
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    canvas.scale(scale,scale)
    canvas.translate(-left,-top)
    doc.render(canvas)
    surface.makeImageSnapshot().save(str(dest), skia.kPNG)
