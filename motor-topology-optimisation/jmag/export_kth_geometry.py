# -*- coding: utf-8 -*-
"""
Export the KTH ODYSSEV WP5 machine (pyleecan JSON) to a JMAG-ready geometry/winding JSON.

Runs in the odyssev_wp5_pmsm environment (needs pyleecan), NOT inside JMAG:
  ..\\odyssev_wp5_pmsm\\.venv\\Scripts\\python.exe export_kth_geometry.py <machine.json> [--poles 1] [--out kth_design]

Writes  <out>/<name>_geometry.json  (+ a preview PNG). The JMAG scripts (Step1...) only read this JSON,
so JMAG's own Python does not need pyleecan.

Contents (lengths in mm, angles in degrees, mechanical unless stated):
  machine   : slots, poles, radii, air gap, stack length, turns, paths, resistance
  sketches  : Rotor (core + magnets + flux-barrier voids), Stator (core), Coil (2 layers per slot);
              each = de-duplicated edge list (lines / CCW arcs) + regions (name, kind, inside point, edge ids)
  magnets   : inside point + magnetization direction (global, from pyleecan magnetization_dict_offset)
  coils     : slot, layer, phase (U/V/W), sign (+1 = current in +z for positive phase current), turns
  alignment : U-phase magnetic axis, d-axis of the first pole, initial rotor angle that aligns d with U
"""
import argparse
import json
import os
import sys
from os.path import dirname, abspath, join, basename, splitext, exists
import numpy as np

HERE = dirname(abspath(__file__))
# make the odyssev_wp5_pmsm src folder importable (numpy_compat, paths) when run from the sibling folder
for cand in (join(HERE, "..", "src"), join(HERE, "..", "odyssev_wp5_pmsm", "src"), join(HERE, "..", "odyssev_wp5_pmsm")):
    if exists(join(cand, "numpy_compat.py")):
        sys.path.insert(0, abspath(cand))
        break
try:
    import numpy_compat  # noqa: F401  (pyleecan on numpy 2)
except ImportError:
    pass

PHASES = ["U", "V", "W"]          # pyleecan phase A, B, C (B at +120 deg el. -> U,V,W is a CCW sequence)
TOL = 1e-7                        # m, edge de-duplication


def _pt(z):
    return [round(float(np.real(z)) * 1e3, 6), round(float(np.imag(z)) * 1e3, 6)]


def _edge(line):
    """pyleecan line -> dict (mm). Arcs are returned counter-clockwise (JMAG CreateArc(cx,cy,x1,y1,x2,y2))."""
    name = line.__class__.__name__
    b, e = line.get_begin(), line.get_end()
    if name == "Segment":
        return dict(type="line", p1=_pt(b), p2=_pt(e))
    c, m = line.get_center(), line.get_middle()
    a = lambda z: np.angle(z - c) % (2 * np.pi)
    ab, am, ae = a(b), a(m), a(e)
    ccw = ((am - ab) % (2 * np.pi)) < ((ae - ab) % (2 * np.pi))
    if not ccw:
        b, e = e, b
    return dict(type="arc", c=_pt(c), p1=_pt(b), p2=_pt(e), r=round(float(abs(b - c)) * 1e3, 6))


def _key(ed):
    pts = sorted([tuple(np.round(ed["p1"], 4)), tuple(np.round(ed["p2"], 4))])
    return (ed["type"],) + tuple(pts) + ((tuple(np.round(ed["c"], 4)),) if ed["type"] == "arc" else ())


class Sketch:
    def __init__(self, name):
        self.name, self.edges, self.regions, self._idx = name, [], [], {}

    def add_surface(self, surf, name, kind, **extra):
        ids = []
        for line in surf.get_lines():
            ed = _edge(line)
            k = _key(ed)
            if k not in self._idx:
                self._idx[k] = len(self.edges)
                self.edges.append(ed)
            ids.append(self._idx[k])
        pin = _inside_point(surf)
        reg = dict(name=name, kind=kind, inside=_pt(pin), edges=ids, area_mm2=round(surf.comp_surface() * 1e6, 4))
        reg.update(extra)
        self.regions.append(reg)
        return reg

    def as_dict(self):
        return dict(name=self.name, edges=self.edges, regions=self.regions)


def _inside_point(surf):
    """A point strictly inside the surface (point_ref if inside, else the centroid of a fine polygon)."""
    from matplotlib.path import Path
    poly = np.asarray(surf.discretize(60), complex)
    path = Path(np.c_[poly.real, poly.imag])
    for z in (surf.point_ref, np.mean(poly)):
        if path.contains_point((z.real, z.imag)):
            return z
    # fall back: scan a small grid inside the bounding box
    xs = np.linspace(poly.real.min(), poly.real.max(), 41)[1:-1]
    ys = np.linspace(poly.imag.min(), poly.imag.max(), 41)[1:-1]
    for x in xs:
        for y in ys:
            if path.contains_point((x, y)):
                return x + 1j * y
    raise RuntimeError("no inside point for " + surf.label)


def _phase_axis(W, p, Zs):
    """Magnetic axis (deg mech, within the first pole pair) of each phase for current in +z = positive turns.
    MMF F(theta) = -integral J dtheta (CCW contour) -> axis where the fundamental of F peaks."""
    th = (np.arange(Zs) + 0.5) * 2 * np.pi / Zs
    axes = []
    for q in range(W.shape[-1]):
        n = W[..., q].sum(axis=(0, 1))                       # turns per slot (both layers)
        Fp = 1j * np.sum(n * np.exp(-1j * p * th)) / p        # F_p = j J_p / p   (times a constant)
        th_e = (-np.angle(Fp)) % (2 * np.pi)                  # p*theta where F is maximal
        axes.append(np.degrees(th_e) / p)
    return axes


def main(machine_json, out_dir, poles_modelled=1, design_csv=None):
    from pyleecan.Functions.load import load
    from pyleecan.Functions.labels import decode_label
    m = load(machine_json)
    st, ro, w = m.stator, m.rotor, m.stator.winding
    Zs, p = st.get_Zs(), st.get_pole_pair_number()
    poles = 2 * p
    if poles % poles_modelled:
        raise ValueError("poles_modelled must divide the pole number")
    sym = poles // poles_modelled
    W = w.get_connection_mat(Zs)                               # [Nrad, Ntan, Zs, qs]

    rotor_sk, stator_sk, coil_sk = Sketch("Rotor"), Sketch("Stator"), Sketch("Coil")
    magnets, coils = [], []

    for surf in ro.build_geometry(sym=sym):
        lab = decode_label(surf.label)
        st_type = lab["surf_type"]
        if "Lamination" in st_type:
            rotor_sk.add_surface(surf, "RotorCore", "core")
        elif "HoleMag" in st_type:
            hole = ro.hole[lab["R_id"]]
            mag_id = lab["T_id"]
            pole = lab["S_id"]
            z = surf.point_ref
            alpha_p = 2 * np.pi / hole.Zh
            mag0 = (np.floor_divide(np.angle(z) % (2 * np.pi), alpha_p) + 0.5) * alpha_p
            ang = mag0 + hole.comp_magnetization_dict()["magnet_%d" % mag_id] + (np.pi if pole % 2 else 0.0)
            mobj = hole.get_magnet_by_id(mag_id)
            name = "Magnet_P%d_%s_%d" % (pole, hole.name, mag_id)
            reg = rotor_sk.add_surface(surf, name, "magnet", pole=pole, hole=hole.name, magnet_id=mag_id,
                                       mag_angle_deg=round(float(np.degrees(ang)) % 360, 4),
                                       material=mobj.mat_type.name)
            magnets.append(reg)
        elif "HoleVoid" in st_type:
            rotor_sk.add_surface(surf, "Void_P%d_R%d_T%d" % (lab["S_id"], lab["R_id"], lab["T_id"]), "void")

    for surf in st.build_geometry(sym=sym):
        lab = decode_label(surf.label)
        if "Lamination" in lab["surf_type"]:
            stator_sk.add_surface(surf, "StatorCore", "core")
        elif "Wind" in lab["surf_type"]:
            r, t, z = lab["R_id"], lab["T_id"], lab["S_id"]
            col = W[r, t, z, :]
            q = int(np.argmax(np.abs(col)))
            ph, sgn, nt = PHASES[q], int(np.sign(col[q])), int(abs(col[q]))
            reg = coil_sk.add_surface(surf, "%s_S%02d_L%d" % (ph, z + 1, r + 1), "coil",
                                      slot=z + 1, layer=r + 1, phase=ph, sign=sgn, turns=nt)
            coils.append(reg)

    axes = _phase_axis(W, p, Zs)
    d0 = np.degrees(np.pi / p / 2)                             # d-axis of pole 0 (pyleecan: pole centred at pi/Zh)
    ipr = ((axes[0] - d0) % (360.0 / p))
    if ipr > 180.0 / p:
        ipr -= 360.0 / p

    Rs = {}
    if design_csv and exists(design_csv):
        import csv
        for row in csv.reader(open(design_csv)):
            if len(row) >= 3:
                Rs[row[1]] = row[2]
    R_phase = float(Rs.get("R_s[Ohm]", "nan"))
    if R_phase != R_phase:                                     # no Design_parameters.csv: winding_model at 120 C
        try:
            import winding_model as wmod
            r = wmod.resistance(m, 120.0, 0.030)
            R_phase = float(r["R"])
            Rs.setdefault("R_s_eW[Ohm]", float(r["R_ew"]))
        except Exception as e:
            print("  R_phase not available (%s)" % e)
    mag = m.rotor.hole[0].magnet_dict["magnet_0"].mat_type.mag

    Ns = int(round(w.Ntcoil * Zs * w.Nlayer / 2 / w.qs / w.Npcp))
    machine = dict(
        name=m.name, source=basename(machine_json),
        Zs=Zs, poles=poles, p=p, qs=w.qs,
        stator_Rext=st.Rext * 1e3, stator_Rint=st.Rint * 1e3,
        rotor_Rext=ro.Rext * 1e3, rotor_Rint=ro.Rint * 1e3, airgap=(st.Rint - ro.Rext) * 1e3,
        L_stack=st.L1 * 1e3, Kf_lam=st.Kf1,
        Nlayer=w.Nlayer, coil_pitch=w.coil_pitch, Ntcoil=w.Ntcoil, Npcp=w.Npcp,
        N_series_per_phase=Ns, coils_per_phase=Zs * w.Nlayer // 2 // w.qs,
        R_phase_120C=R_phase, R_path_120C=R_phase * w.Npcp if R_phase == R_phase else None,
        R_endwinding_share=float(Rs.get("R_s_eW[Ohm]", "nan")),
        steel=st.mat_type.name, steel_density=st.mat_type.struct.rho, lam_thickness_mm=st.mat_type.mag.Wlam * 1e3,
        magnet=dict(name=m.rotor.hole[0].magnet_dict["magnet_0"].mat_type.name, Br=mag.Brm20,
                    mur=mag.mur_lin, temperature_C=70,
                    rho=m.rotor.hole[0].magnet_dict["magnet_0"].mat_type.struct.rho),
    )
    BH = np.asarray(st.mat_type.mag.BH_curve.get_data(), float)
    model = dict(poles_modelled=poles_modelled, sector_deg=360.0 / sym,
                 slots_modelled=Zs // sym, periodicity="anti-periodic" if poles_modelled % 2 else "periodic")
    alignment = dict(phase_axes_deg_mech=dict(zip(PHASES, [round(float(a), 4) for a in axes])),
                     d_axis_pole0_deg=d0, ipr_align_d_to_U_deg=round(float(ipr), 4),
                     note="with InitialRotationAngle = ipr the d-axis of pole 0 is on the U axis at t=0; "
                          "i_U = I sin(wt + gamma + 90 deg), gamma = atan2(Iq, Id)")
    # sector boundary points (for the periodic boundary condition): middle of the radial edges at 0 deg
    r_mid = lambda a, b: [round((a + b) / 2, 6), 0.0]
    boundary = dict(rotor_edge_at_0=r_mid(ro.Rint * 1e3, ro.Rext * 1e3),
                    stator_edge_at_0=r_mid(st.Rint * 1e3, st.Rext * 1e3))
    out = dict(machine=machine, model=model, alignment=alignment, boundary=boundary,
               sketches=[rotor_sk.as_dict(), stator_sk.as_dict(), coil_sk.as_dict()],
               magnets=[dict(name=r["name"], inside=r["inside"], mag_angle_deg=r["mag_angle_deg"]) for r in magnets],
               coils=[dict((k, r[k]) for k in ("name", "inside", "slot", "layer", "phase", "sign", "turns", "area_mm2"))
                      for r in coils],
               steel_BH=dict(H_A_per_m=BH[:, 0].round(4).tolist(), B_T=BH[:, 1].round(6).tolist()))
    os.makedirs(out_dir, exist_ok=True)
    tag = "_%dpole" % poles_modelled if poles_modelled != 1 else ""
    fn = join(out_dir, "%s%s_geometry.json" % (m.name, tag))
    json.dump(out, open(fn, "w"), indent=1)
    print("written", fn)
    print("  rotor: %d edges, %d regions | stator: %d edges | coil: %d edges, %d regions"
          % (len(rotor_sk.edges), len(rotor_sk.regions), len(stator_sk.edges), len(coil_sk.edges), len(coil_sk.regions)))
    print("  phase axes", alignment["phase_axes_deg_mech"], " ipr =", alignment["ipr_align_d_to_U_deg"])
    preview(out, fn.replace(".json", ".png"))
    return fn


def preview(g, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc
    fig, ax = plt.subplots(figsize=(9, 9))
    colors = dict(Rotor="0.3", Stator="0.3", Coil="g")
    for sk in g["sketches"]:
        for ed in sk["edges"]:
            if ed["type"] == "line":
                ax.plot([ed["p1"][0], ed["p2"][0]], [ed["p1"][1], ed["p2"][1]], color=colors[sk["name"]], lw=0.8)
            else:
                c = ed["c"]
                a1 = np.degrees(np.arctan2(ed["p1"][1] - c[1], ed["p1"][0] - c[0]))
                a2 = np.degrees(np.arctan2(ed["p2"][1] - c[1], ed["p2"][0] - c[0]))
                ax.add_patch(Arc(c, 2 * ed["r"], 2 * ed["r"], theta1=a1, theta2=a2, color=colors[sk["name"]], lw=0.8))
    pc = dict(U="tab:red", V="tab:orange", W="tab:blue")
    for c in g["coils"]:
        ax.text(*c["inside"], ("+" if c["sign"] > 0 else "-") + c["phase"], color=pc[c["phase"]],
                ha="center", va="center", fontsize=7)
    for mg in g["magnets"]:
        x, y = mg["inside"]
        a = np.radians(mg["mag_angle_deg"])
        ax.annotate("", xy=(x + 3 * np.cos(a), y + 3 * np.sin(a)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color="tab:purple"))
    for sk in g["sketches"]:
        for r in sk["regions"]:
            if r["kind"] == "void":
                ax.plot(*r["inside"], ".", color="c", ms=3)
    a_u = np.radians(g["alignment"]["phase_axes_deg_mech"]["U"])
    R = g["machine"]["stator_Rext"]
    ax.plot([0, R * np.cos(a_u)], [0, R * np.sin(a_u)], "r--", lw=0.8, label="U axis")
    a_d = np.radians(g["alignment"]["d_axis_pole0_deg"])
    ax.plot([0, R * np.cos(a_d)], [0, R * np.sin(a_d)], "m:", lw=0.8, label="d axis (pole 1, drawn)")
    ax.set_aspect("equal")
    ax.set_xlim(-2, R + 2)
    ax.set_ylim(-2, R * np.sin(np.radians(g["model"]["sector_deg"])) + 2 if g["model"]["sector_deg"] < 90 else R + 2)
    ax.legend(loc="upper right")
    m = g["machine"]
    ax.set_title("%s  |  %d slots / %d poles, %d poles modelled  |  arrows: magnetization"
                 % (m["name"], m["Zs"], m["poles"], g["model"]["poles_modelled"]), fontsize=9)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    print("  preview", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("machine", help="pyleecan machine JSON (e.g. ODYSSEV_Gmix_N33_11t8p_L116_NO25.json)")
    ap.add_argument("--poles", type=int, default=1, help="poles in the JMAG model (1 = one pole, anti-periodic)")
    ap.add_argument("--design", default=None, help="Design_parameters.csv (R_s); default: next to the machine JSON")
    ap.add_argument("--out", default=join(HERE, "kth_design"))
    a = ap.parse_args()
    dcsv = a.design or join(dirname(abspath(a.machine)), "Design_parameters.csv")
    main(a.machine, a.out, a.poles, dcsv)
