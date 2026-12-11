"""
    @Description: Draws a top-down map of the case top in the TABLE frame (cm from the
                  near-right corner): the robot base and its frame, the area the policy
                  cannot reach with a vertical gripper, and every scenario in scenarios/
                  (start = square turned by the cube yaw, target = ring, arrow between).
                  Print it and use it to mark the positions on the real case.

                  The map is drawn as seen from above and behind the robot: the robot is
                  at the bottom, its +x (table x) points up the page, its +y (table y)
                  points to the left.

    @Usage:  python make_table_map.py                 # writes scenarios/table_map.png
             python make_table_map.py --out map.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

import scenario
import scene
from robot import MujocoRobot

# Reference categorical palette, fixed order (slot 1..4); text stays in text inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CASE_FILL, CASE_EDGE = "#f3f3f3", "#191919"


def unreachable_mask(step_cm=1.0):
    """Grid over the case top; True where the TCP can't reach the cube (vertical gripper,
    yaw 0 and 45 deg) or the approach height above it."""
    m = scene.build_model()
    d = mujoco.MjData(m)
    scene.reset(m, d)
    r = MujocoRobot(m, d)
    lx, ly = scene.TABLE_SIZE[0] * 200, scene.TABLE_SIZE[1] * 200
    xs, ys = np.arange(0, lx + 1e-9, step_cm), np.arange(0, ly + 1e-9, step_cm)
    zg, za = scene.TABLE_TOP_Z + scene.BLOCK_HALF, scene.TABLE_TOP_Z + 0.15
    bad = np.zeros((len(xs), len(ys)), bool)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            p = scene.table_to_base(x, y)
            qa, ea = r.solve_ik(np.r_[p, za], 0.0, scene.HOME_Q)
            _, e0 = r.solve_ik(np.r_[p, zg], 0.0, qa)
            _, e45 = r.solve_ik(np.r_[p, zg], np.pi / 4, qa)
            bad[i, j] = max(ea, e0, e45) > 2e-3
    return xs, ys, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(scenario.SCENARIO_DIR / "table_map.png"))
    args = ap.parse_args()

    lx, ly = scene.TABLE_SIZE[0] * 200, scene.TABLE_SIZE[1] * 200  # 47, 78 cm
    base_t = scene.base_to_table(0.0, 0.0)                          # robot base in table cm
    # Page coordinates: u = -y_T (robot's left is page-left), v = x_T (forward is up).
    P = lambda x, y: (-y, x)

    fig, ax = plt.subplots(figsize=(10, 9.2))
    ax.set_aspect("equal")
    ax.set_xlim(-ly - 12, 22)
    ax.set_ylim(base_t[0] - 22, lx + 34)
    ax.axis("off")

    # Case top with a 10 cm grid and edge rulers.
    ax.add_patch(Rectangle(P(0, ly), ly, lx, fc=CASE_FILL, ec=CASE_EDGE, lw=1.5, zorder=1))
    for x in np.arange(10, lx, 10):
        ax.plot([P(x, 0)[0], P(x, ly)[0]], [x, x], color=GRID, lw=0.8, zorder=1.1)
    for y in np.arange(10, ly, 10):
        ax.plot([-y, -y], [0, lx], color=GRID, lw=0.8, zorder=1.1)
    for x in list(np.arange(0, lx, 10)) + [lx]:
        ax.text(-ly - 1.2, x, f"{x:.0f}", ha="right", va="center", fontsize=8, color=TEXT2)
    for y in list(np.arange(10, ly, 10)) + [ly]:
        ax.text(-y, -6.0, f"{y:.0f}", ha="center", va="top", fontsize=8, color=TEXT2)
    ax.text(-ly - 4.5, -6.0, "cm", ha="right", va="top", fontsize=8, color=TEXT2)

    # Unreachable area (vertical gripper), hatched.
    xs, ys, bad = unreachable_mask()
    step = xs[1] - xs[0]
    for i, j in zip(*np.nonzero(bad)):
        ax.add_patch(Rectangle(P(xs[i] - step / 2, ys[j] + step / 2), step, step, fc="none",
                               ec=TEXT2, lw=0, hatch="////", zorder=1.2))

    # Platform outline (estimated) and robot base.
    px0 = scene.base_to_table(scene.PLATFORM_CENTER[0] - scene.PLATFORM_SIZE[0],
                              scene.PLATFORM_CENTER[1] + scene.PLATFORM_SIZE[1])
    ax.add_patch(Rectangle(P(px0[0], px0[1]), scene.PLATFORM_SIZE[1] * 200, scene.PLATFORM_SIZE[0] * 200,
                           fc="none", ec=TEXT2, lw=1, ls="--", zorder=1))
    ptop = (scene.PLATFORM_CENTER[0] + scene.PLATFORM_SIZE[0]) * 100 - scene.TABLE_ORIGIN[0] * 100
    ax.text(*P(ptop - 1.5, px0[1] - 1.5), "platform\n(footprint estimated)", fontsize=8,
            color=TEXT2, va="top", ha="left")
    bu, bv = P(*base_t)
    ax.add_patch(Circle((bu, bv), 5.5, fc="#ffffff", ec=TEXT, lw=1.5, zorder=3))
    arrow = dict(arrowstyle="-|>", mutation_scale=14, lw=1.8, color=TEXT, zorder=4)
    ax.add_patch(FancyArrowPatch((bu, bv), (bu, bv + 13), **arrow))
    ax.add_patch(FancyArrowPatch((bu, bv), (bu - 13, bv), **arrow))
    ax.text(bu + 1, bv + 13, "x", fontsize=11, color=TEXT, fontweight="bold", va="center")
    ax.text(bu - 13, bv - 2.2, "y", fontsize=11, color=TEXT, fontweight="bold", ha="center")
    ax.text(bu + 7, bv - 1, "robot base (0, 0, 0)\nbase frame, metres\nz up, origin 30 cm above floor",
            fontsize=8.5, color=TEXT, va="top")

    # Table frame at the near-right corner.
    ax.add_patch(FancyArrowPatch(P(0, 0), P(9, 0), **{**arrow, "color": "#c0392b"}))
    ax.add_patch(FancyArrowPatch(P(0, 0), P(0, 9), **{**arrow, "color": "#c0392b"}))
    ax.text(*P(9.5, -1.0), "x", fontsize=11, color="#c0392b", fontweight="bold", va="bottom")
    ax.text(*P(1.5, 10.5), "y", fontsize=11, color="#c0392b", fontweight="bold", ha="center", va="bottom")
    ax.add_patch(Circle(P(0, 0), 0.9, fc="#c0392b", ec="none", zorder=5))
    ax.text(*P(-2.6, -1.0), "table origin (0, 0)\nnear-right corner", fontsize=8.5, color=TEXT,
            ha="left", va="top")

    # Scenarios.
    names = scenario.available()
    handles = []
    for k, name in enumerate(names):
        sc = scenario.load(name)
        c = SERIES[k % len(SERIES)]
        tag = f"S{k + 1}"
        (sx, sy), (tx, ty) = sc.start_cm, sc.target_cm
        su, sv = P(sx, sy)
        tu, tv = P(tx, ty)
        ax.add_patch(FancyArrowPatch((su, sv), (tu, tv), arrowstyle="-|>", mutation_scale=16, lw=2,
                                     color=c, shrinkA=9, shrinkB=9, zorder=6))
        # start: 4 cm square turned by the cube yaw (P is a pure 90 deg rotation, so angles keep their sense)
        a = np.radians(sc.start_yaw_deg)
        sq = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = np.array([P(*(np.array([sx, sy]) + R @ q)) for q in sq])
        ax.add_patch(Polygon(pts, closed=True, fc=c, ec="#ffffff", lw=2, zorder=7))
        ax.add_patch(Circle((tu, tv), 3.0, fc="#ffffff", ec=c, lw=2.5, zorder=7))
        ax.add_patch(Circle((tu, tv), 0.7, fc=c, ec="none", zorder=7))
        ax.text(su, sv + 3.3, f"{tag} start\n({sx:g}, {sy:g})", ha="center", va="bottom",
                fontsize=8.5, color=TEXT, zorder=8,
                bbox=dict(fc="#ffffff", ec="none", alpha=0.85, pad=0.6))
        ax.text(tu, tv - 3.6, f"{tag} target\n({tx:g}, {ty:g})", ha="center", va="top",
                fontsize=8.5, color=TEXT, zorder=8,
                bbox=dict(fc="#ffffff", ec="none", alpha=0.85, pad=0.6))
        yaw = f", cube at {sc.start_yaw_deg:g}°" if sc.start_yaw_deg else ""
        handles.append(plt.Line2D([], [], color=c, marker="s", lw=2, ms=8,
                                  label=f"{tag}  {name}: ({sx:g}, {sy:g}) → ({tx:g}, {ty:g}){yaw}"))
    handles.append(Rectangle((0, 0), 1, 1, fc="none", ec=TEXT2, hatch="////",
                             label="not reachable with a vertical gripper"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8.5,
              frameon=False, title="Scenarios (table cm)   ■ start   ○ target", title_fontsize=9,
              alignment="left")

    o = scene.TABLE_ORIGIN
    ax.set_title("Case top seen from above, in table coordinates (cm)", fontsize=13, color=TEXT,
                 loc="left", pad=12)
    fig.text(0.02, 0.025,
             f"Table → base frame:  x_base = x_table/100 {o[0]:+.2f} m,   y_base = y_table/100 {o[1]:+.2f} m,"
             f"   case top z_base = {scene.TABLE_TOP_Z:+.2f} m.   Case is {lx:.0f} × {ly:.0f} cm.\n"
             "Caveat: the case position relative to the robot is estimated from the 2026-12-08 recording"
             " (about ±1.5 cm).\nBefore trusting it, put the TCP on two marked corners and compare.",
             fontsize=8.5, color=TEXT2, va="bottom")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.10)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
