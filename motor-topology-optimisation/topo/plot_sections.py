"""Cross-sections (one pole, stator + rotor) of designs from the D5.5 searches (Section 7).

python3 topo/plot_sections.py out.png
Designs: v2B (reference), FE-in-the-loop warm (shortest L, lowest WLTC), VAE-assisted warm (shortest L after FE
verification), and a latent-search candidate (v3f) for Section 7.2.
"""
import json
import sys
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)
from opt.geom import stator_variant, _region_poly, pockets_from_json, MM   # noqa: E402

GEOM = join(ROOT, "jmag", "kth_design", "ODYSSEV_Gmix_N33_11t8p_L116_NO25_geometry.json")
OUT = join(HERE, "out")
R_R, R_I, POLE = 80.898036, 32.5, 22.5


def stator_polys(G):
    d0 = G["alignment"]["d_axis_pole0_deg"]
    rot = np.exp(-1j * np.radians(d0))
    out = {}
    for s in G["sketches"]:
        if s["name"] in ("Stator", "Coil"):
            out[s["name"]] = [_region_poly(s, r, rot, n_arc=32) / MM for r in s["regions"]]
    return out


def pick(recs, f, tol=(0.05, 0.002, 0.01)):
    for r in recs:
        if all(abs(a - b) <= t for a, b, t in zip(r["f"], f, tol)):
            return r
    raise KeyError(f)


def load():
    D = []
    g2b = join(ROOT, "jmag", "kth_design", "KTH_IPMSM_v2B_geometry.json")
    G = json.load(open(g2b))
    D.append(dict(lab="(a) v2B, reference", sub="$L$ 93.5 mm, $m_\\mathrm{PM}$ 1.04 kg, $E_\\mathrm{WLTC}$ 8.33 Wh/km",
                  pk=pockets_from_json(G), G=G))
    V = json.load(open(join(OUT, "topo_search_fe_warm", "verify.json")))
    for f, lab in [((84.84, 1.048, 8.19), "(b) FE in the loop, shortest $L$"),
                   ((118.8, 1.39, 6.74), "(c) FE in the loop, lowest $E_\\mathrm{WLTC}$")]:
        r = [v for v in V if all(abs(a - b) < t for a, b, t in zip(v["ev"]["f"], f, (0.1, 0.005, 0.01)))][0]
        s = r["search"]
        D.append(dict(lab=lab, sub="$L$ %.1f mm, $m_\\mathrm{PM}$ %.2f kg, $E_\\mathrm{WLTC}$ %.2f Wh/km" % tuple(r["ev"]["f"]),
                      pk=s["pockets"], G=stator_variant(GEOM, s["w_t"], s["d_s"])))
    g = json.load(open(join(OUT, "gens", "topo_search_v3e", "VU_gen_040.json")))
    r = pick(g["recs"], (84.523, 1.097, 7.601))
    D.append(dict(lab="(d) VAE-assisted, shortest $L$ (FE-verified)",
                  sub="$L$ 86.8 mm, $m_\\mathrm{PM}$ 1.13 kg, $E_\\mathrm{WLTC}$ 8.36 Wh/km",
                  pk=r["pockets"], G=stator_variant(GEOM, r["w_t"], r["d_s"])))
    return D


def draw(ax, d):
    from matplotlib.patches import Polygon, Wedge
    G = d["G"]
    SP = stator_polys(G)
    a0, a1 = -POLE - 0.0, POLE
    # stator core (clip to the pole by drawing only its regions; they span the modelled sector)
    for P in SP.get("Stator", []):
        ax.add_patch(Polygon(np.c_[P.real, P.imag], closed=True, fc="#c9ced6", ec="#6b7280", lw=0.3))
    for P in SP.get("Coil", []):
        ax.add_patch(Polygon(np.c_[P.real, P.imag], closed=True, fc="#d9a066", ec="#8a5a2b", lw=0.3))
    ax.add_patch(Wedge((0, 0), R_R, a0, a1, width=R_R - R_I, fc="#c9ced6", ec="#6b7280", lw=0.3))
    for kind, P, ang in d["pk"]:
        P = np.asarray([complex(*p) for p in P]) if not np.iscomplexobj(P) else P
        if kind == "magnet":
            ax.add_patch(Polygon(np.c_[P.real, P.imag], closed=True, fc="#3b6fb6", ec="#1f3f6e", lw=0.3))
            c = P.mean()
            u = 2.2 * np.exp(1j * float(ang))
            ax.annotate("", xy=(c.real + u.real, c.imag + u.imag), xytext=(c.real - u.real, c.imag - u.imag),
                        arrowprops=dict(arrowstyle="->", color="white", lw=0.6))
        else:
            ax.add_patch(Polygon(np.c_[P.real, P.imag], closed=True, fc="white", ec="#6b7280", lw=0.3))
    th = np.radians(np.linspace(-POLE, POLE, 50))
    ax.set_xlim(30, 119)
    ax.set_ylim(-46, 46)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(d["lab"] + "\n" + d["sub"], fontsize=8)


def clip_stator(ax):
    pass


def latent():
    g = json.load(open(join(OUT, "gens", "topo_search_v3f", "gen_030.json")))
    R = sorted([r for r in g["recs"] if "pockets" in r], key=lambda r: r["cv"])
    seen, D = set(), []
    for r in R:
        k = (round(r["f"][0], 1), round(r["f"][1], 3))
        if k in seen:
            continue
        seen.add(k)
        D.append(dict(lab="(%s) latent search candidate" % "ab"[len(D)],
                      sub="%d pockets per pole, $m_\\mathrm{PM}$ %.2f kg, $\\sigma$ %.0f MPa; torque not met" % (
                          len(r["pockets"]), r["f"][1], r["sigma"]),
                      pk=r["pockets"], G=stator_variant(GEOM, r["w_t"], r["d_s"])))
        if len(D) == 2:
            break
    return D


def mask(ax):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    th = np.radians(np.linspace(-POLE, POLE, 80))
    sector = np.r_[0 + 0j, 130 * np.exp(1j * th)]
    big = np.array([-50 - 200j, 300 - 200j, 300 + 200j, -50 + 200j])
    verts = np.r_[np.c_[big.real, big.imag], [[big[0].real, big[0].imag]],
                  np.c_[sector.real, sector.imag][::-1], [[0, 0]]]
    codes = [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY] + [Path.MOVETO] + \
            [Path.LINETO] * (len(sector) - 1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc="white", ec="none", zorder=5))


def figure(D, png, ncol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nrow = int(np.ceil(len(D) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow))
    for ax, d in zip(np.ravel(axs), D):
        draw(ax, d)
        mask(ax)
        ax.set_ylim(-44, 44)
    fig.tight_layout()
    fig.savefig(png, dpi=220, bbox_inches="tight")
    print(png)


def main(prefix):
    figure(load(), prefix + "_ch7_designs.png", 2)
    figure(latent(), prefix + "_ch7_latent.png", 2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else join(OUT, "sections"))
