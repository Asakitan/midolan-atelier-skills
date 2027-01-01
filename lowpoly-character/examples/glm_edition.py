"""GLM-v002b identity check for the shape, garment and motion readers.

This marker only separates the known editions. It is not a general content
identifier or a guarantee about animation tracks, shader or pose quality.
"""
import numpy as np


GLM_UNIT = .002
GLM_ORIGIN = np.array([0., 716., 0.])  # 724 U to the drawing datum, less 8 U.


def verify_glm(scene, parts):
    """Use the actual world-space rest mesh, not a file name or a thumbnail."""
    doc = scene.source.doc
    mesh = {scene.nodes[k][0]['name']: piece for k, piece in parts.items()}
    required = {'head.Face', 'head.Eye.L', 'head.Eye.R', 'head.Contour', 'Hair.Hairline',
                'Hair.Mantle.L', 'Tail.FoxBrush', 'Tail.Ink', 'Legs.Welt.L', 'Legs.Welt.R'}
    clips = {'Idle', 'Walk', 'Run', 'Turn', 'Heart', 'Tails', 'Eyes', 'Arrival'}
    if (len(mesh) != len(parts) or len(parts) != 349 or not required.issubset(mesh)
            or len(doc.get('skins', [])) != 1 or len(doc['skins'][0]['joints']) != 292
            or len(mesh['head.Face'][1]) != 12214 or sum(len(t) for p, t in parts.values()) != 310852
            or len(doc.get('animations', [])) != len(clips)
            or {a.get('name') for a in doc['animations']} != clips):
        raise ValueError('Expected the GLM-v002b production mesh and eight takes')
    # v002 also satisfies the budget and the face contract. The ribbon-side
    # lock was recessed in depth in v002b, leaving its frontal projection intact.
    x, y, z = (mesh['Hair.Mantle.L'][0] / GLM_UNIT - GLM_ORIGIN).T
    patch = z[(47 < x) & (x < 56) & (42 < y) & (y < 50)]
    if not len(patch) or not np.isclose(patch.min(), 11.04996, atol=.001, rtol=0.):
        raise ValueError('Expected the recessed left lock of GLM-v002b, not v002')
