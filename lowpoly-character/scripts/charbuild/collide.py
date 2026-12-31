"""Blender: intersect evaluated surfaces, not the bind pose or bounding boxes."""
import numpy as np


class Surface:
    """World coordinates, including modifiers. Original IDs need stable topology."""
    def __init__(self, obj, depsgraph):
        from mathutils.bvhtree import BVHTree
        item=obj.evaluated_get(depsgraph)
        me=item.data
        v=np.empty(len(me.vertices)*3,np.float32)
        me.vertices.foreach_get('co',v)
        m=np.array(item.matrix_world)
        self.p=v.reshape(-1,3)@m[:3,:3].T+m[:3,3]
        f=np.empty(len(me.loop_triangles)*3,np.int32)
        me.loop_triangles.foreach_get("vertices",f)
        self.f=f.reshape(-1,3)
        if not f.size or not np.isfinite(self.p).all():
            raise ValueError('Need finite triangle geometry')
        self.tree=BVHTree.FromPolygons(self.p.tolist(),self.f.tolist(),all_triangles=True)

    def hits(self, other):
        """Intersecting triangle id pairs. Not a containment or clearance test.

        For self hits, omit adjacent triangles and count an unordered pair once.
        Exact coplanar contact and subframe sweeps need independent checks.
        """
        pairs=np.asarray(self.tree.overlap(other.tree),int).reshape(-1,2)
        if self is other:
            adjacent=np.any(self.f[pairs[:,0],:,None]==self.f[pairs[:,1],None,:],axis=(1,2))
            return pairs[(pairs[:,0]<pairs[:,1]) & ~adjacent]
        return pairs

    def first_ring(self, other, sides):
        """For a regular sweep with ring IDs first, first possibly attached station."""
        hit=self.hits(other)
        return int(self.f[hit[:,0]].min()//sides) if len(hit) else None

    def paired_contact(self, hits, correspondences, tolerance):
        """Return a boolean per self-hit: does this pair contain a designed meeting?

        Only use on a pose with known coincident edges, e.g. a full blink.
        The test categorizes candidates; independently inspect the facing and
        opening of neighbouring triangles. It does not erase intersections.
        """
        if not np.isfinite(tolerance) or tolerance<0:
            raise ValueError('Supply a tolerance in world units')
        allow=set()
        for a,b in correspondences:
            if a!=b and np.linalg.norm(self.p[a]-self.p[b])<=tolerance:
                allow.add((a,b))
                allow.add((b,a))
        return np.array([any((i,j) in allow for i in self.f[x] for j in self.f[y])
                         for x,y in hits],bool)
