# -*- coding: utf-8 -*-
"""Probe of the installed pyleecan (Arrhenius): hole classes, their parameters, default geometry and magnetisation.
python -m topo.pyleecan_probe topo/out/pyleecan_probe.json"""
import json
import sys
import traceback

import numpy as np


def main(out):
    import pyleecan
    from pyleecan import Classes
    res = dict(version=getattr(pyleecan, "__version__", "?"), holes={})
    import pkgutil
    names = sorted(m.name for m in pkgutil.iter_modules(Classes.__path__) if m.name.startswith("HoleM") or m.name == "HoleUD")
    from pyleecan.Classes.LamHole import LamHole
    for n in names:
        d = dict()
        try:
            mod = __import__("pyleecan.Classes." + n, fromlist=[n])
            C = getattr(mod, n)
            h = C()
            d["props"] = {k: (v if isinstance(v, (int, float, str, type(None))) else type(v).__name__)
                          for k, v in h.as_dict().items() if not k.startswith("__")}
            d["doc"] = (C.__doc__ or "")[:400]
            d["methods"] = [m for m in dir(h) if not m.startswith("_") and callable(getattr(h, m))][:80]
            try:
                lam = LamHole(Rint=0.0325, Rext=0.0809, is_internal=True, is_stator=False, L1=0.116, hole=[h])
                h.parent = lam
                surfs = h.build_geometry()
                d["surfaces"] = []
                for s in surfs:
                    try:
                        pts = np.array(s.discretize(20)) if hasattr(s, "discretize") else None
                    except Exception:
                        pts = None
                    d["surfaces"].append(dict(label=getattr(s, "label", "?"), cls=type(s).__name__,
                                              n=None if pts is None else int(len(pts)),
                                              pts=None if pts is None else [[float(z.real), float(z.imag)] for z in pts[::4]]))
                try:
                    md = h.comp_magnetization_dict()
                    d["magnetization"] = {k: str(v)[:200] for k, v in md.items()}
                except Exception as e:
                    d["magnetization_err"] = repr(e)[:300]
            except Exception:
                d["geom_err"] = traceback.format_exc()[-800:]
        except Exception:
            d["err"] = traceback.format_exc()[-800:]
        res["holes"][n] = d
    json.dump(res, open(out, "w"), indent=1)
    print("written", out, len(res["holes"]), "classes, pyleecan", res["version"])


if __name__ == "__main__":
    main(sys.argv[1])
