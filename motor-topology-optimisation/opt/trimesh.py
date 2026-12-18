"""
Shewchuk's Triangle: the python package 'triangle' when it is installed (Arrhenius: pip install triangle),
otherwise a ctypes binding to a shared library built from triangle.c (TRIANGLE_LIB, default libtriangle.so next to
this file or in $TRIANGLE_LIB):
    gcc -O2 -fPIC -shared -DTRILIBRARY -DANSI_DECLARATORS -DREAL=double -DVOID=void -o libtriangle.so triangle.c -lm
Only what pslg.mesh needs: vertices, segments, regions (x, y, attribute, max area); returns vertices, triangles.
"""
import ctypes as C
import os
import numpy as np

try:
    import triangle as _tr
except ImportError:
    _tr = None


class _IO(C.Structure):
    _fields_ = [("pointlist", C.POINTER(C.c_double)), ("pointattributelist", C.POINTER(C.c_double)),
                ("pointmarkerlist", C.POINTER(C.c_int)), ("numberofpoints", C.c_int),
                ("numberofpointattributes", C.c_int),
                ("trianglelist", C.POINTER(C.c_int)), ("triangleattributelist", C.POINTER(C.c_double)),
                ("trianglearealist", C.POINTER(C.c_double)), ("neighborlist", C.POINTER(C.c_int)),
                ("numberoftriangles", C.c_int), ("numberofcorners", C.c_int),
                ("numberoftriangleattributes", C.c_int),
                ("segmentlist", C.POINTER(C.c_int)), ("segmentmarkerlist", C.POINTER(C.c_int)),
                ("numberofsegments", C.c_int),
                ("holelist", C.POINTER(C.c_double)), ("numberofholes", C.c_int),
                ("regionlist", C.POINTER(C.c_double)), ("numberofregions", C.c_int),
                ("edgelist", C.POINTER(C.c_int)), ("edgemarkerlist", C.POINTER(C.c_int)),
                ("normlist", C.POINTER(C.c_double)), ("numberofedges", C.c_int)]


_lib = None


def _load():
    global _lib
    if _lib is None:
        cands = [os.environ.get("TRIANGLE_LIB", ""), os.path.join(os.path.dirname(__file__), "libtriangle.so")]
        for p in cands:
            if p and os.path.isfile(p):
                _lib = C.CDLL(p)
                break
        if _lib is None:
            raise ImportError("neither the python package 'triangle' nor libtriangle.so (TRIANGLE_LIB) found")
        _lib.triangulate.argtypes = [C.c_char_p, C.POINTER(_IO), C.POINTER(_IO), C.POINTER(_IO)]
    return _lib


def triangulate(data, opts):
    if _tr is not None:
        return _tr.triangulate(data, opts)
    lib = _load()
    V = np.ascontiguousarray(data["vertices"], float).ravel()
    S = np.ascontiguousarray(data["segments"], np.int32).ravel()
    keep = []
    inp, out = _IO(), _IO()
    inp.pointlist = V.ctypes.data_as(C.POINTER(C.c_double)); inp.numberofpoints = len(V) // 2
    inp.segmentlist = S.ctypes.data_as(C.POINTER(C.c_int)); inp.numberofsegments = len(S) // 2
    keep += [V, S]
    if "regions" in data:
        R = np.ascontiguousarray(data["regions"], float).ravel()
        inp.regionlist = R.ctypes.data_as(C.POINTER(C.c_double)); inp.numberofregions = len(R) // 4
        keep.append(R)
    sw = ("z" + opts.replace("z", "") + "Q").encode()          # zero-based indices, quiet
    lib.triangulate(sw, C.byref(inp), C.byref(out), None)
    n, t = out.numberofpoints, out.numberoftriangles
    verts = np.ctypeslib.as_array(out.pointlist, shape=(n * 2,)).reshape(n, 2).copy()
    tris = np.ctypeslib.as_array(out.trianglelist, shape=(t * 3,)).reshape(t, 3).copy()
    res = dict(vertices=verts, triangles=tris)
    if out.numberoftriangleattributes:
        res["triangle_attributes"] = np.ctypeslib.as_array(
            out.triangleattributelist, shape=(t * out.numberoftriangleattributes,)).copy()
    return res
