"""
LetterG Velocity Analysis
=========================
COMSOL 2D export — full pipeline:
  1. Load data
  2. Visualise velocity field (speed contour + quiver + streamlines)
  3. Find zero-velocity points (strictly 0 < x < 100 µm, 0 < y < 120 µm)
  4. Order them as a contour using a greedy nearest-neighbour chain
  5. Export ordered points to CSV
  6. Plot all results

Requirements: numpy, matplotlib
    pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

# ── 0. Configuration ──────────────────────────────────────────────────────────
INPUT_FILE = "LetterM.txt"          # path to COMSOL export
OUT_VEL = "velocity_field.png"
OUT_ZERO = "zero_velocity_points.png"
OUT_CONTOUR = "zero_contour_ordered.png"
OUT_CSV = "zero_contour_ordered.csv"

DARK_BG = "#0f0f1a"


def sort_boundary_points(boundary_points, start_index=None, neighbor_search_size=50):
    points = np.asarray(boundary_points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("boundary_points must have shape (n_points, 2)")

    n_points = len(points)
    if n_points <= 1:
        return points.copy()

    if start_index is None:
        current = int(np.argmin(points[:, 0] + points[:, 1]))
    else:
        current = int(start_index)
        if current < 0 or current >= n_points:
            raise IndexError("start_index is out of bounds")

    visited = np.zeros(n_points, dtype=bool)
    order = np.empty(n_points, dtype=int)
    order[0] = current
    visited[current] = True

    for i in range(1, n_points):
        remaining_indices = np.flatnonzero(~visited)
        remaining_points = points[remaining_indices]
        distances = np.linalg.norm(remaining_points - points[current], axis=1)
        next_index = int(remaining_indices[np.argmin(distances)])

        order[i] = next_index
        visited[next_index] = True
        current = next_index

    return points[order]


def main():
    # ─────────────────────────────────────────────────────────────────────────
    # 1. LOAD DATA
    # ─────────────────────────────────────────────────────────────────────────
    # Columns: x, y, phie_neg, eta_neg, cR, u, v, p
    data = np.loadtxt(INPUT_FILE, comments="%")

    x = data[:, 0]   # µm
    y = data[:, 1]   # µm
    u = data[:, 5]   # velocity x-component  (m/s)
    v = data[:, 6]   # velocity y-component  (m/s)
    p = data[:, 7]   # pressure (Pa)
    speed = np.sqrt(u**2 + v**2)

    print(f"Loaded {len(x)} nodes")
    print(f"Domain  x: [{x.min():.2f}, {x.max():.2f}] µm   "
          f"y: [{y.min():.2f}, {y.max():.2f}] µm")
    print(f"Speed range: {speed.min():.4e} – {speed.max():.4e} m/s")

    triang = tri.Triangulation(x, y)

    # ─────────────────────────────────────────────────────────────────────────
    # 2. VELOCITY FIELD VISUALISATION
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[1/3] Plotting velocity field …")

    norm_speed = Normalize(vmin=speed.min(), vmax=speed.max())

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        ax.set_facecolor(DARK_BG)

    # — Panel A: speed contour + quiver ———————————————————————————————————————
    ax = axes[0]
    cf = ax.tricontourf(triang, speed, levels=64, cmap="plasma")
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("Speed |v|  (m/s)", color="white", fontsize=11)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    stride = max(1, len(x) // 800)
    idx = np.arange(0, len(x), stride)
    ax.quiver(x[idx], y[idx], u[idx], v[idx], speed[idx],
              cmap="plasma", norm=norm_speed,
              scale=None, scale_units="xy",
              width=0.003, headwidth=3, headlength=4, alpha=0.8)

    ax.set_title("Velocity Field — Speed + Direction", color="white", fontsize=13, pad=10)
    ax.set_xlabel("x  (µm)", color="white")
    ax.set_ylabel("y  (µm)", color="white")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#555")

    # — Panel B: streamlines ————————————————————————————————————————————————
    ax2 = axes[1]
    xi = np.linspace(x.min(), x.max(), 300)
    yi = np.linspace(y.min(), y.max(), 300)
    XI, YI = np.meshgrid(xi, yi)

    interp_u = tri.LinearTriInterpolator(triang, u)
    interp_v = tri.LinearTriInterpolator(triang, v)
    UI = interp_u(XI, YI).filled(0.0)
    VI = interp_v(XI, YI).filled(0.0)
    SPEED_I = np.sqrt(UI**2 + VI**2)

    ax2.tricontourf(triang, speed, levels=64, cmap="plasma", zorder=0)
    ax2.streamplot(xi, yi, UI, VI,
                   color=SPEED_I, cmap="plasma", norm=norm_speed,
                   linewidth=1.2, density=1.8, arrowsize=1.2, zorder=1)
    cb2 = fig.colorbar(ScalarMappable(norm=norm_speed, cmap="plasma"), ax=ax2, pad=0.02)
    cb2.set_label("Speed |v|  (m/s)", color="white", fontsize=11)
    cb2.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white")

    ax2.set_title("Velocity Streamlines", color="white", fontsize=13, pad=10)
    ax2.set_xlabel("x  (µm)", color="white")
    ax2.set_ylabel("y  (µm)", color="white")
    ax2.tick_params(colors="white")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#555")

    fig.suptitle("LetterG — 2-D Velocity Field  (COMSOL export)",
                 color="white", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_VEL, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved → {OUT_VEL}")

    # ─────────────────────────────────────────────────────────────────────────
    # 3. FIND ZERO-VELOCITY POINTS  (strictly interior: 0 < x < 100, 0 < y < 120)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[2/3] Finding zero-velocity points …")

    tol = 0.01   # µm tolerance to exclude domain boundary walls
    zero_mask = (
        (speed == 0.0) &
        (x > tol) & (x < 100.0 - tol) &
        (y > tol) & (y < 120.0 - tol)
    )

    xi_z, yi_z = x[zero_mask], y[zero_mask]
    xc, yc = xi_z.mean(), yi_z.mean()

    print(f"  Zero-velocity interior points : {zero_mask.sum()}")
    print(f"  x range : {xi_z.min():.3f} – {xi_z.max():.3f} µm")
    print(f"  y range : {yi_z.min():.3f} – {yi_z.max():.3f} µm")
    print(f"  Centroid: ({xc:.3f}, {yc:.3f}) µm")

    # — Plot zero-velocity locations ———————————————————————————————————————————
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor(DARK_BG)

    ax = axes[0]
    ax.set_facecolor(DARK_BG)
    cf = ax.tricontourf(triang, speed, levels=64, cmap="plasma")
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("Speed |v|  (m/s)", color="white", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")
    ax.scatter(xi_z, yi_z, c="red", s=12, zorder=6,
               label=f"Zero-v interior ({zero_mask.sum()} pts)")
    ax.scatter(xc, yc, c="yellow", s=180, marker="*", zorder=7,
               label=f"Centroid ({xc:.1f}, {yc:.1f}) µm")
    pad = 5
    rect = Rectangle((xi_z.min() - pad, yi_z.min() - pad),
                     xi_z.max() - xi_z.min() + 2 * pad,
                     yi_z.max() - yi_z.min() + 2 * pad,
                     linewidth=1.5, edgecolor="lime",
                     facecolor="none", linestyle="--", zorder=8)
    ax.add_patch(rect)
    ax.set_title("Full Domain — Interior Zero-Velocity Points\n(0 < x < 100)",
                 color="white", fontsize=12)
    ax.set_xlabel("x  (µm)", color="white")
    ax.set_ylabel("y  (µm)", color="white")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#555")
    ax.legend(fontsize=9, framealpha=0.3, facecolor="#111", labelcolor="white")

    ax2 = axes[1]
    ax2.set_facecolor(DARK_BG)
    xl, xr = xi_z.min() - pad, xi_z.max() + pad
    yb, yt = yi_z.min() - pad, yi_z.max() + pad
    zoom_mask = (x >= xl) & (x <= xr) & (y >= yb) & (y <= yt)
    trz = tri.Triangulation(x[zoom_mask], y[zoom_mask])
    cf2 = ax2.tricontourf(trz, speed[zoom_mask], levels=48, cmap="plasma")
    cb2 = fig.colorbar(cf2, ax=ax2, pad=0.02)
    cb2.set_label("Speed |v|  (m/s)", color="white", fontsize=10)
    cb2.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white")
    stride2 = max(1, zoom_mask.sum() // 400)
    idx2 = np.where(zoom_mask)[0][::stride2]
    ax2.quiver(x[idx2], y[idx2], u[idx2], v[idx2], speed[idx2],
               cmap="plasma", scale=None, scale_units="xy",
               width=0.004, headwidth=3, alpha=0.75)
    ax2.scatter(xi_z, yi_z, c="red", s=18, zorder=6,
                label="Zero-velocity zone")
    ax2.scatter(xc, yc, c="yellow", s=200, marker="*", zorder=7,
                label=f"Centroid\n({xc:.1f}, {yc:.1f}) µm")
    ax2.set_xlim(xl, xr)
    ax2.set_ylim(yb, yt)
    ax2.set_title("Zoom — Interior Zero-Velocity Region",
                  color="white", fontsize=12)
    ax2.set_xlabel("x  (µm)", color="white")
    ax2.set_ylabel("y  (µm)", color="white")
    ax2.tick_params(colors="white")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#555")
    ax2.legend(fontsize=9, framealpha=0.3, facecolor="#111", labelcolor="white")

    fig.suptitle("LetterG — Zero-Velocity Points (COMSOL export)",
                 color="white", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_ZERO, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved → {OUT_ZERO}")

    # ─────────────────────────────────────────────────────────────────────────
    # 4. ORDER POINTS ALONG CONTOUR (greedy nearest-neighbour chain)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[3/3] Ordering contour points …")

    pts = np.column_stack([xi_z, yi_z])
    ordered = sort_boundary_points(pts)
    n_pts = len(ordered)

    # Cumulative arc length
    dists = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(dists)])
    arc_norm = arc / arc[-1]

    gap = np.linalg.norm(ordered[-1] - ordered[0])
    print(f"  Points ordered : {n_pts}")
    print(f"  Mean step      : {dists.mean():.4f} µm   Max step: {dists.max():.4f} µm")
    print(f"  Total arc length: {arc[-1]:.2f} µm")
    print(f"  Closure gap    : {gap:.4f} µm")

    # ─────────────────────────────────────────────────────────────────────────
    # 5. EXPORT CSV
    # ─────────────────────────────────────────────────────────────────────────
    rows = np.column_stack([np.arange(1, n_pts + 1), ordered, arc])
    np.savetxt(OUT_CSV, rows,
               delimiter=",",
               header="index,x_um,y_um,arc_length_um",
               comments="",
               fmt=["%d", "%.6f", "%.6f", "%.6f"])
    print(f"  Saved → {OUT_CSV}")

    # ─────────────────────────────────────────────────────────────────────────
    # 6. PLOT ORDERED CONTOUR
    # ─────────────────────────────────────────────────────────────────────────
    cmap_seq = plt.get_cmap("rainbow")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor(DARK_BG)

    # — Panel A: full domain ————————————————————————————————————————————————
    ax = axes[0]
    ax.set_facecolor(DARK_BG)
    ax.tricontourf(triang, speed, levels=64, cmap="Greys", alpha=0.4)
    ax.scatter(ordered[:, 0], ordered[:, 1],
               c=arc_norm, cmap=cmap_seq, s=10, zorder=6)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap_seq),
                      ax=ax, pad=0.02)
    cb.set_label("Contour progress  (0 → 1)", color="white", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")
    ax.scatter(*ordered[0], c="lime", s=120, marker="^", zorder=8, label="Start (pt 1)")
    ax.scatter(*ordered[-1], c="red", s=120, marker="v", zorder=8, label=f"End (pt {n_pts})")
    ax.scatter(*ordered[n_pts // 2], c="yellow", s=100, marker="D", zorder=8,
               label=f"Mid (pt {n_pts // 2})")
    ax.set_title("Ordered Zero-Velocity Contour\n(colour = sequence position)",
                 color="white", fontsize=12)
    ax.set_xlabel("x  (µm)", color="white")
    ax.set_ylabel("y  (µm)", color="white")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#555")
    ax.legend(fontsize=9, framealpha=0.3, facecolor="#111", labelcolor="white")

    # — Panel B: zoomed with index labels every 50 pts ————————————————————
    ax2 = axes[1]
    ax2.set_facecolor(DARK_BG)
    pad = 5
    xl, xr = ordered[:, 0].min() - pad, ordered[:, 0].max() + pad
    yb, yt = ordered[:, 1].min() - pad, ordered[:, 1].max() + pad
    zoom_mask2 = (x >= xl) & (x <= xr) & (y >= yb) & (y <= yt)
    trz2 = tri.Triangulation(x[zoom_mask2], y[zoom_mask2])
    ax2.tricontourf(trz2, speed[zoom_mask2], levels=48, cmap="Greys", alpha=0.4)
    ax2.plot(ordered[:, 0], ordered[:, 1], c="white", lw=0.6, alpha=0.4, zorder=5)
    ax2.scatter(ordered[:, 0], ordered[:, 1],
                c=arc_norm, cmap=cmap_seq, s=14, zorder=6)
    cb2 = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap_seq),
                       ax=ax2, pad=0.02)
    cb2.set_label("Contour progress  (0 → 1)", color="white", fontsize=10)
    cb2.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white")
    for i in range(0, n_pts, 50):
        ax2.annotate(str(i + 1), (ordered[i, 0], ordered[i, 1]),
                     color="white", fontsize=7, ha="center",
                     xytext=(0, 6), textcoords="offset points")
    ax2.scatter(*ordered[0], c="lime", s=140, marker="^", zorder=8, label="Start")
    ax2.scatter(*ordered[-1], c="red", s=140, marker="v", zorder=8, label="End")
    ax2.set_xlim(xl, xr)
    ax2.set_ylim(yb, yt)
    ax2.set_title("Zoomed — Sequence Labels (every 50 pts)",
                  color="white", fontsize=12)
    ax2.set_xlabel("x  (µm)", color="white")
    ax2.set_ylabel("y  (µm)", color="white")
    ax2.tick_params(colors="white")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#555")
    ax2.legend(fontsize=9, framealpha=0.3, facecolor="#111", labelcolor="white")

    fig.suptitle(f"Zero-Velocity Contour — {n_pts} Points in Sequence  (0 < x < 100 µm)",
                 color="white", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_CONTOUR, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved → {OUT_CONTOUR}")

    print("\n✓ All done.")
    print(f"  Outputs: {OUT_VEL}, {OUT_ZERO}, {OUT_CONTOUR}, {OUT_CSV}")


if __name__ == "__main__":
    main()
