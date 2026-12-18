"""
Planar straight-line graph (PSLG) assembly and Triangle meshing (copied from IM/imqd/pslg.py, now IM/imdq/pslg.py; mesh backend via trimesh.py).

Curves are added as polylines (complex coordinates). build() merges coincident
vertices, splits segments at T-junctions, removes duplicates and refines straight
segments according to a size function h(r) that only depends on the radius, so that
the two periodic sector edges receive identical vertices. The mesh is generated with
Shewchuk's Triangle (python package 'triangle'), with -Y so that no Steiner points
are inserted on the exterior boundary (periodic edges and sliding-band circle keep
the vertices given here).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class PSLG:
    def __init__(self, h_of_r, tol: float = 1e-9):
        self.h_of_r = h_of_r
        self.tol = tol
        self._lines = []  # (points complex array, refine flag)
        self.seeds = []   # (x, y, max_area)

    def add(self, pts, closed: bool = False, refine: bool = True):
        pts = np.asarray(pts, complex)
        if closed and abs(pts[0] - pts[-1]) > self.tol:
            pts = np.r_[pts, pts[:1]]
        if len(pts) >= 2:
            self._lines.append((pts, refine))

    def add_seed(self, z, max_area):
        self.seeds.append((z.real, z.imag, max_area))

    # ------------------------------------------------------------------
    def build(self):
        tol = self.tol
        allp = np.concatenate([l[0] for l in self._lines])
        xy = np.c_[allp.real, allp.imag]
        # --- merge vertices (union-find on close pairs) ---
        tree = cKDTree(xy)
        parent = np.arange(len(xy))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in tree.query_pairs(tol * 10):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        roots = np.array([find(i) for i in range(len(xy))])
        uniq, inv = np.unique(roots, return_inverse=True)
        V = xy[uniq]
        # --- edges ---
        edges, flags = [], []
        off = 0
        for pts, refine in self._lines:
            ids = inv[off:off + len(pts)]
            off += len(pts)
            for a, b in zip(ids[:-1], ids[1:]):
                if a != b:
                    edges.append((a, b))
                    flags.append(refine)
        # --- split at T-junctions / collinear overlaps ---
        vtree = cKDTree(V)
        new_edges, new_flags = [], []
        for (a, b), fl in zip(edges, flags):
            pa, pb = V[a], V[b]
            d = pb - pa
            L = np.hypot(*d)
            cand = vtree.query_ball_point((pa + pb) / 2, L / 2 + 10 * tol)
            ts = []
            for c in cand:
                if c in (a, b):
                    continue
                w = V[c] - pa
                t = (w @ d) / L ** 2
                if 1e-9 < t < 1 - 1e-9:
                    dist = abs(d[0] * w[1] - d[1] * w[0]) / L
                    if dist < 10 * tol:
                        ts.append((t, c))
            chain = [a] + [c for _, c in sorted(ts)] + [b]
            for u, v in zip(chain[:-1], chain[1:]):
                new_edges.append((u, v))
                new_flags.append(fl)
        # --- dedupe (keep refine=False if any copy says so) ---
        ed = {}
        for (u, v), fl in zip(new_edges, new_flags):
            key = (min(u, v), max(u, v))
            ed[key] = ed.get(key, True) and fl
        # --- refine straight segments with h(r) ---
        Vl = [tuple(v) for v in V]
        segs = []
        for (u, v), fl in ed.items():
            pa, pb = np.array(Vl[u]), np.array(Vl[v])
            L = np.hypot(*(pb - pa))
            if fl:
                # integrate 1/h along the segment for graded subdivision
                s = np.linspace(0, 1, 33)
                pts = pa[None, :] + s[:, None] * (pb - pa)[None, :]
                h = self.h_of_r(np.hypot(pts[:, 0], pts[:, 1]))
                cum = np.r_[0, np.cumsum(0.5 * (1 / h[1:] + 1 / h[:-1]) * np.diff(s) * L)]
                nseg = max(1, int(np.ceil(cum[-1] - 0.25)))
            else:
                nseg = 1
            if nseg == 1:
                segs.append((u, v))
                continue
            targets = np.linspace(0, cum[-1], nseg + 1)[1:-1]
            ss = np.interp(targets, cum, s)
            chain = [u]
            for t in ss:
                Vl.append(tuple(pa + t * (pb - pa)))
                chain.append(len(Vl) - 1)
            chain.append(v)
            segs += list(zip(chain[:-1], chain[1:]))
        return np.array(Vl), np.array(segs, int)

    def mesh(self, q: float = 28.0, max_area: float = None):
        from .trimesh import triangulate
        V, S = self.build()
        data = dict(vertices=V, segments=S)
        opts = f"pq{q:g}Y"
        if self.seeds:
            data["regions"] = np.array([[x, y, 0, a] for x, y, a in self.seeds])
            opts += "a"
        if max_area is not None:
            opts += f"a{max_area:.15f}"
        out = triangulate(data, opts)
        return out["vertices"], out["triangles"].astype(int)
