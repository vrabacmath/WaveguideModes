"""Reconstruct an interface field using interface_field.cxx exports and a mode CSV.

From build/:
    python ../src/plot_tessellated_interface_field.py ../run_data_directory/<run_folder>
    python ../src/plot_tessellated_interface_field.py interface_singular_vector_radius_10.csv --no-show
    python ../src/plot_tessellated_interface_field.py mode.csv --repeats 21
    python ../src/plot_tessellated_interface_field.py --patches

One coefficient block per transverse cell; the tangential translates follow
u(r+a1)=exp(i*theta)u(r). Exported grids use coordinates along a1 and its normal.
--repeats controls the displayed width; it does not enlarge the capacitance matrix.
Local transverse windows remain truncated. Use matching version-4 field exports
and mode vectors from the same geometry, frequency and Bloch phase.
A run folder uses the saved vector for the largest patch radius of the exported mode.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt


import numpy as np

from neumann_modes import decode_nm

plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "mathtext.fontset": "cm",
        "axes.linewidth": 1.2,
    })

@dataclass
class Window:
    tangent: np.ndarray
    normal: np.ndarray
    basis: np.ndarray  # [disk*modes + angular_basis, y, x], complex
    sources: list
    disks: list
    a1: tuple = (1.0, 0.0)
    theta: float = 0.0


def read_table(path, columns):
    with Path(path).open() as stream:
        reader = csv.DictReader(line for line in stream
                               if line.strip() and not line.lstrip().startswith("#"))
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected columns {','.join(columns)}")
        try:
            rows = [{name: float(row[name]) for name in columns} for row in reader]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: malformed numeric row") from exc
    if not rows or not all(np.isfinite(list(row.values())).all() for row in rows):
        raise ValueError(f"{path}: expected nonempty, finite numeric data")
    return rows


def integer(value, name):
    if not np.isfinite(value) or value != int(value):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def load_exports(prefix):
    names = ("format_version", "window_radius", "patch_radius", "fringe", "template_count",
             "nm", "n_rad", "m_ang", "modes", "omega0", "beta", "a1_x", "a1_y",
             "up_a2_x", "up_a2_y", "down_a2_x", "down_a2_y", "theta")
    try:
        rows = read_table(f"{prefix}_parameters.csv", names)
    except ValueError as exc:
        raise ValueError(f"{exc}. Regenerate with the updated interface_field exporter; "
                         "periodic reconstruction requires version-4 exports.") from exc
    if len(rows) != 1:
        raise ValueError("Expected exactly one parameter row")
    params = rows[0]
    for key in names[:9]:
        params[key] = integer(params[key], key)
    n, m = decode_nm(params["nm"])
    R = params["window_radius"] + params["fringe"]
    if (params["format_version"] != 4 or params["window_radius"] < 0 or params["fringe"] < 0
            or params["template_count"] != 2 * R + 2 or params["n_rad"] != n
            or params["m_ang"] != m or params["modes"] != (1 if m == 0 else 2)):
        raise ValueError("Inconsistent interface template parameters")
    if np.hypot(params["a1_x"], params["a1_y"]) <= 0:
        raise ValueError("Expected a nonzero interface period")
    metadata = read_table(f"{prefix}_windows.csv",
                          ("window_index", "source_y", "source_count", "basis_count"))
    if sorted(row["window_index"] for row in metadata) != list(range(2 * R + 2)):
        raise ValueError("Window metadata must contain each template once")
    windows = {}
    for row in metadata:
        k = integer(row["window_index"], "window_index")
        count = integer(row["basis_count"], "basis_count")
        if row["source_y"] != R - k or count != row["source_count"] * params["modes"]:
            raise ValueError(f"Window {k}: inconsistent source layout")
        base = f"{prefix}_patch_{k}"
        # Older version-4 exports used the same square axis in both directions.
        strip = Path(f"{base}_tangent_axis.csv").exists()
        axes = [np.loadtxt(f"{base}_{name}.csv", delimiter=",", ndmin=1)
                for name in (("tangent_axis", "normal_axis") if strip else ("axis", "axis"))]
        for axis in axes:
            if (axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all()
                    or np.any(np.diff(axis) <= 0)):
                raise ValueError(f"{base}: expected finite, increasing coordinate axes")
        tangent, normal = axes
        if strip and not np.allclose(tangent[[0, -1]],
                np.array([-.5, .5]) * np.hypot(params["a1_x"], params["a1_y"]), rtol=1e-10, atol=1e-12):
            raise ValueError(f"{base}: tangential grid must span exactly one a1 period")
        sources = read_table(f"{base}_sources.csv",
                             ("disk", "mesh_index", "basis_start", "radius", "center_x", "center_y", "source_speed"))
        sources.sort(key=lambda source: source["disk"])
        disks = read_table(f"{base}_disks.csv", ("radius", "center_x", "center_y", "v_b"))
        if len(sources) != row["source_count"]:
            raise ValueError(f"{base}: source count mismatch")
        for a, source in enumerate(sources):
            mesh_index = integer(source["mesh_index"], "mesh_index")
            if (source["disk"] != a or source["basis_start"] != a * params["modes"]
                    or not 0 <= mesh_index < len(disks) or source["radius"] <= 0
                    or source["source_speed"] <= 0):
                raise ValueError(f"{base}: invalid source-disk mapping")
            disk = disks[mesh_index]
            if not np.allclose([source[t] for t in ("radius", "center_x", "center_y", "source_speed")],
                               [disk[t] for t in ("radius", "center_x", "center_y", "v_b")],
                               rtol=1e-10, atol=1e-12):
                raise ValueError(f"{base}: source geometry mismatch")
        fields = []
        for s in range(count):
            real = np.loadtxt(f"{base}_basis_{s}_real.csv", delimiter=",", ndmin=2)
            imag = np.loadtxt(f"{base}_basis_{s}_imag.csv", delimiter=",", ndmin=2)
            if real.shape != (normal.size, tangent.size) or imag.shape != real.shape:
                raise ValueError(f"{base}, basis {s}: grid shape does not match axis")
            if np.isinf(real).any() or np.isinf(imag).any():
                raise ValueError(f"{base}, basis {s}: field contains infinities")
            fields.append(real + 1j * imag)
        windows[k] = Window(tangent, normal, np.array(fields), sources, disks, (params["a1_x"], params["a1_y"]), params["theta"])
    return params, windows


def load_eigenvector(path, params, windows):
    # Check optional run metadata when present, before combining unrelated runs.
    with Path(path).open() as stream:
        for line in stream:
            if line.lstrip().startswith("#"):
                for item in line.lstrip()[1:].split(","):
                    key, separator, value = item.partition("=")
                    key = key.strip()
                    if separator and key in ("nm", "n_rad", "m_ang", "omega0", "beta", "theta", "format_version"):
                        if not np.isclose(float(value), params[key], rtol=1e-10, atol=1e-12):
                            raise ValueError(f"Eigenvector {key} does not match the field templates")
    columns = ("dof", "cell_x", "cell_y", "template_id", "origin_x", "origin_y",
               "disk", "basis", "source_speed", "real", "imag")
    rows = read_table(path, columns)
    sites, seen, dofs = {}, set(), set()
    R, modes = params["window_radius"] + params["fringe"], params["modes"]
    for row in rows:
        for key in ("dof", "cell_x", "cell_y", "template_id", "disk", "basis"):
            row[key] = integer(row[key], key)
        x, y = row["cell_x"], row["cell_y"]
        k = int(np.clip(R - y, 0, 2 * R + 1))
        if row["template_id"] != k:
            raise ValueError(f"Wrong template for cell {(x, y)}")
        a, s = row["disk"], row["basis"]
        window = windows[k]
        if not 0 <= a < len(window.sources) or not 0 <= s < modes:
            raise ValueError(f"Invalid disk/basis at cell {(x, y)}")
        origin = np.array([x * params["a1_x"], x * params["a1_y"]])
        side, height = ("up", y) if y >= 0 else ("down", -y - 1)
        origin += height * np.array([params[f"{side}_a2_x"], params[f"{side}_a2_y"]])
        if not np.allclose(origin, [row["origin_x"], row["origin_y"]], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Inconsistent cell origin at {(x, y)}")
        if not np.isclose(row["source_speed"], window.sources[a]["source_speed"], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Source speed mismatch at cell {(x, y)}, disk {a}")
        key = (x, y, a, s)
        if key in seen or row["dof"] in dofs or row["dof"] < 0:
            raise ValueError("Duplicate coefficient or invalid DOF index")
        seen.add(key)
        dofs.add(row["dof"])
        if (x, y) not in sites:
            sites[x, y] = dict(cell_x=x, cell_y=y, x=origin[0], y=origin[1], window_index=k,
                               coefficients=np.zeros(len(window.basis), dtype=complex))
        sites[x, y]["coefficients"][a * modes + s] = row["source_speed"] * complex(row["real"], row["imag"])
    radius = max(abs(y) for x, y in sites)
    expected = {(0, y) for y in range(-radius, radius + 1)}
    if set(sites) != expected or len(seen) != sum(len(site["coefficients"]) for site in sites.values()):
        raise ValueError("Expected the complete transverse strip eigenvector, including zero coefficients")
    if dofs != set(range(len(rows))):
        raise ValueError("DOF indices must run from 0 through the vector length minus one")
    sites = [sites[key] for key in sorted(sites)]
    if not any(np.any(site["coefficients"]) for site in sites):
        raise ValueError("The entire eigenvector is zero")
    return sites, radius


def interpolate(tangent, normal, field, x, y):
    """Interpolate over finite neighbors. A stencil with no usable weight stays masked."""
    def brackets(axis, coords):
        lo = np.clip(np.searchsorted(axis, coords, side="right") - 1, 0, len(axis) - 2)
        fraction = np.clip((coords - axis[lo]) / (axis[lo + 1] - axis[lo]), 0, 1)
        # Exact nodes should not acquire NaNs from a zero-weight adjacent sample.
        fraction[np.abs(fraction) < 1e-12] = 0
        fraction[np.abs(fraction - 1) < 1e-12] = 1
        return lo, fraction

    if np.ndim(x) == np.ndim(y) == 1:
        x, y = np.meshgrid(x, y)
    ix, fx = brackets(tangent, x)
    iy, fy = brackets(normal, y)
    result = np.zeros(np.shape(x), dtype=complex)
    usable_weight = np.zeros(result.shape)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            weight = wy * wx
            values = field[iy + dy, ix + dx]
            finite = np.isfinite(values)
            usable_weight += np.where(finite, weight, 0)
            result += np.where(finite, values, 0) * weight
    usable = usable_weight > 0
    np.divide(result, usable_weight, out=result, where=usable)
    result[~usable] = complex(np.nan, np.nan)
    return result


def global_disks(sites, windows):
    return [(site["x"] + disk["center_x"], site["y"] + disk["center_y"], disk["radius"])
            for site in sites for disk in windows[site["window_index"]].sources]


def display_extent(sites, windows, period, repeats=None):
    disks = np.asarray(global_disks(sites, windows))
    if repeats is None:
        half = np.max(np.abs(disks[:, :2]) + disks[:, 2, None]) + period / 2
        return (-half, half, -half, half)
    if integer(repeats, "repeats") <= 0:
        raise ValueError("--repeats must be a positive integer")
    tangent = np.asarray(windows[sites[0]["window_index"]].a1) / period
    normal = np.array([-tangent[1], tangent[0]])
    centers = disks[:, :2] @ normal
    lo = np.min(centers - disks[:, 2]) - period / 2
    hi = np.max(centers + disks[:, 2]) + period / 2
    half = repeats * period / 2
    corners = np.array([s * tangent + n * normal for s in (-half, half) for n in (lo, hi)])
    return (corners[:, 0].min(), corners[:, 0].max(), corners[:, 1].min(), corners[:, 1].max())


def assemble_field(sites, windows, extent, spacing=None):
    if spacing is None:
        spacing = min(np.diff(axis).min() for w in windows.values() for axis in (w.tangent, w.normal))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be finite and positive")
    xmin, xmax, ymin, ymax = extent
    if not np.isfinite(extent).all() or xmin >= xmax or ymin >= ymax:
        raise ValueError("Extent requires finite xmin < xmax and ymin < ymax")
    nx = int(np.ceil((xmax - xmin) / spacing - 1e-12)) + 1
    ny = int(np.ceil((ymax - ymin) / spacing - 1e-12)) + 1
    if nx * ny > 16_000_000:
        raise ValueError("Grid exceeds 16 million points; increase --spacing or restrict --extent")
    x, y = np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)
    field = np.zeros((ny, nx), dtype=complex)
    coverage = np.zeros((ny, nx), dtype=np.int32)
    invalid = np.zeros((ny, nx), dtype=bool)
    for site in sites:
        window = windows[site["window_index"]]
        amplitudes = site["coefficients"]
        period = np.linalg.norm(window.a1)
        tx, ty = np.asarray(window.a1) / period
        dx, dy = x[None, :] - site["x"], y[:, None] - site["y"]
        tangent, normal = tx * dx + ty * dy, -ty * dx + tx * dy
        image = np.floor(tangent / period + 0.5)
        # Cancellation near the wrapped endpoints can put a point just outside the grid.
        tolerance = 8 * np.finfo(float).eps * np.maximum(period, np.abs(tangent))
        tangent -= image * period
        inside = ((tangent >= window.tangent[0] - tolerance) & (tangent <= window.tangent[-1] + tolerance)
                  & (normal >= window.normal[0]) & (normal <= window.normal[-1]))
        coverage += inside
        active = np.flatnonzero(amplitudes != 0)
        if not active.size:
            continue
        local = sum(amplitudes[s] * window.basis[s] for s in active)
        values = interpolate(window.tangent, window.normal, local, tangent, normal) * np.exp(1j * window.theta * image)
        finite = np.isfinite(values)
        field += np.where(inside & finite, values, 0)
        invalid |= inside & ~finite
    field[invalid | (coverage == 0)] = complex(np.nan, np.nan)
    return x, y, field, coverage


def displayed_sites(sites, windows, extent):
    xmin, xmax, ymin, ymax = extent
    corners = np.array([[xmin, ymin], [xmin, ymax], [xmax, ymin], [xmax, ymax]])
    result = []
    for site in sites:
        window = windows[site["window_index"]]
        a1 = np.asarray(window.a1)
        projections = (corners - [site["x"], site["y"]]) @ a1 / (a1 @ a1)
        margin = max(np.linalg.norm([d["center_x"], d["center_y"]]) + d["radius"]
                     for d in window.sources) / np.linalg.norm(a1)
        for n in range(int(np.floor(projections.min() - margin)), int(np.ceil(projections.max() + margin)) + 1):
            result.append(dict(site, x=site["x"] + n * a1[0], y=site["y"] + n * a1[1]))
    return result


def eigenvector_block_norms(sites, windows):
    """One raw eigenvector norm per disk, in global_disks order (undo speed scaling)."""
    norms = []
    for site in sites:
        sources = windows[site["window_index"]].sources
        blocks = site["coefficients"].reshape(len(sources), -1)
        norms.extend(np.linalg.norm(blocks, axis=1)
                     / np.array([disk["source_speed"] for disk in sources]))
    return np.asarray(norms)


def mode_extent(x, y, field, disks, block_norms, period, fraction=0.995):
    """Crop around the mode and keep every plot limit inside the sampled grid."""
    def half_width(coords, weights):
        if not np.any(weights > 0):
            return 0
        distances = np.abs(coords)
        order = np.argsort(distances)
        cumulative = np.cumsum((weights / weights.max())[order])
        index = np.searchsorted(cumulative, fraction * cumulative[-1])
        return distances[order[index]] + period

    magnitude = np.where(np.isfinite(field), np.abs(field), 0)
    intensity = (magnitude / magnitude.max())**2 if magnitude.max() else magnitude
    hx = max(3 * period, half_width(x, intensity.sum(axis=0)))
    hy = max(2 * period, half_width(y, intensity.sum(axis=1)))
    if block_norms is not None and np.any(block_norms > 0):
        centers = np.asarray(disks)
        weights = (block_norms / block_norms.max())**2
        hx = max(hx, half_width(centers[:, 0], weights))
        hy = max(hy, half_width(centers[:, 1], weights))
    return (max(-hx, x[0]), min(hx, x[-1]), max(-hy, y[0]), min(hy, y[-1]))


def plot_field(x, y, field, disks, title, block_norms=None, extent=None):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    values = field[np.isfinite(field)]
    if not values.size:
        raise ValueError("No finite samples in the viewport; check masks and grid spacing")
    vmax = max(float(np.abs(values).max()), 1e-15)
    limit = max(float(np.abs(values.real).max()), 1e-15)
    panels = 3 if block_norms is not None else 2
    xmin, xmax, ymin, ymax = extent or (x[0], x[-1], y[0], y[-1])
    height = np.clip(5 * (ymax - ymin) / (xmax - xmin) + 1.2, 3.5, 7)
    fig, axes = plt.subplots(1, panels, figsize=(6 * panels, height), layout="constrained")
    def colorbar(image, ax, label=None):
        divider = make_axes_locatable(ax)
        bar_ax = divider.append_axes("bottom", size="5%", pad=0.65)
        fig.colorbar(image, cax=bar_ax, orientation="horizontal", label=label or "")

    axes[0].set_facecolor("black")
    if block_norms is not None:
        axes[2].set_facecolor("black")
        centers = np.asarray(disks)
        colors = axes[2].scatter(centers[:, 0], centers[:, 1], c=block_norms,
                                 s=18, cmap="magma", edgecolors="none",
                                 vmin=0, vmax=max(float(block_norms.max()), 1e-15))
        colorbar(colors, axes[2])#, label=r"$\|a_{\mathrm{cell,disk}}\|_2$")
        axes[2].set(xlabel="x", ylabel="y", title="Eigenvector block norms (enlarged markers)", aspect="equal",
                    xlim=(xmin, xmax), ylim=(ymin, ymax))
    for ax, component, label, cmap, scale in zip(
            axes, (np.maximum(np.abs(field), vmax * 1e-6), field.real),
            (r"$|u|$", r"$\mathrm{Re}\,u$"), ("magma", "RdBu_r"),
            (dict(norm=LogNorm(vmin=vmax * 1e-6, vmax=vmax)), dict(vmin=-limit, vmax=limit))):
        palette = plt.get_cmap(cmap)
        background = "black" if label == r"$|u|$" else palette(0.5)
        ax.set_facecolor(background)
        palette = palette.with_extremes(bad=background,
                                        under="black" if label == r"$|u|$" else palette(0))
        image = ax.pcolormesh(x, y, component, shading="nearest", cmap=palette, rasterized=True, **scale)
        colorbar(image, ax)
        ax.add_collection(PatchCollection([Circle((dx, dy), r) for dx, dy, r in disks],
                                          facecolor="none", edgecolor="0.6", linewidth=0.35))
        ax.set(xlabel="x", ylabel="y", title=label, aspect="equal",
               xlim=(xmin, xmax), ylim=(ymin, ymax))
    # fig.suptitle(title)
    return fig


def save_window_gallery(params, windows, output, dpi):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{output}.pdf") as pdf:
        for k, window in sorted(windows.items()):
            a1 = np.asarray(window.a1)
            period = np.linalg.norm(a1)
            tx, ty = a1 / period
            disks = []
            for d in window.disks:
                x, y = tx*d["center_x"] + ty*d["center_y"], -ty*d["center_x"] + tx*d["center_y"]
                for n in range(int(np.floor((window.tangent[0]-x)/period)), int(np.ceil((window.tangent[-1]-x)/period))+1):
                    disks.append((x+n*period, y, d["radius"]))
            for s, field in enumerate(window.basis):
                disk, angular_basis = divmod(s, params["modes"])
                angular = params["m_ang"] * (1 if angular_basis == 0 else -1)
                fig = plot_field(window.tangent, window.normal, field, disks,
                                 f"Template {k}, source disk {disk}, angular order {angular:+d} (unit trace)")
                try:
                    fig.savefig(f"{output}_patch_{k}_basis_{s}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
                    pdf.savefig(fig, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
                finally:
                    plt.close(fig)
    print(f"[wrote] {output}.pdf and individual basis PNGs")


def find_export_prefix(directory):
    suffix = "_parameters.csv"
    exports = sorted(path for path in directory.glob(f"tessellated_interface*{suffix}") if path.is_file())
    if len(exports) != 1:
        raise ValueError(f"{directory}: expected one field export, found {len(exports)}. "
                         "Use --prefix to select the field export.")
    return exports[0].with_name(exports[0].name.removesuffix(suffix))


def find_run_eigenvector(directory, nm):
    stem = f"interface_singular_vector_radius_{nm}_"
    vectors = {}
    for path in directory.glob(f"{stem}*.csv"):
        radius = path.stem.removeprefix(stem)
        if radius.isdecimal() and path.is_file():
            vectors[path] = int(radius)
    if not vectors:
        raise ValueError(f"{directory}: no singular-vector CSV for nm={nm}")
    return max(vectors, key=vectors.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?", help="interface_field run folder or singular-vector CSV")
    parser.add_argument("--prefix", type=Path, help="interface_field export prefix (detected for a run folder)")
    parser.add_argument("--output", type=Path, help="output prefix for PNG/PDF/NPZ")
    parser.add_argument("--repeats", "-N", type=int, help="display width in x lattice periods (actual coefficients are always used)")
    parser.add_argument("--spacing", type=float, help="maximum grid step; default: finest local step")
    parser.add_argument("--extent", nargs=4, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    parser.add_argument("--full-domain", action="store_true", help="show the full source patch instead of automatically cropping")
    parser.add_argument("--crop-fraction", type=float, default=0.995,
                        help="mass retained per coordinate for auto crop (default: 0.995); uses |u|² and block norms²")
    parser.add_argument("--patches", action="store_true", help="plot all unweighted template bases without a mode vector")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.dpi <= 0 or (args.repeats is not None and args.repeats <= 0):
        parser.error("--dpi and --repeats must be positive")
    if sum((args.extent is not None, args.repeats is not None, args.full_domain)) > 1:
        parser.error("choose --extent, --repeats, or --full-domain")
    if not 0 < args.crop_fraction <= 1:
        parser.error("--crop-fraction must be in (0, 1]")
    directory = args.source if args.source is not None and args.source.is_dir() else None
    eigenvector = args.source if directory is None else None
    if args.patches and (eigenvector or args.spacing is not None or args.extent is not None or args.repeats is not None or args.full_domain):
        parser.error("--patches uses the native template grids; omit the eigenvector and viewport options")
    if not args.patches and args.source is None:
        parser.error("provide a run folder or eigenvector CSV, or use --patches")
    if args.no_show or args.patches:
        import matplotlib
        matplotlib.use("Agg")
    try:
        prefix = args.prefix
        if prefix is None:
            prefix = find_export_prefix(directory) if directory is not None else Path("tessellated_interface")
        elif directory is not None and prefix.parent == Path("."):
            prefix = directory / prefix
        params, windows = load_exports(prefix)
        if args.patches:
            output = args.output or Path(f"{prefix}_windows")
            output.parent.mkdir(parents=True, exist_ok=True)
            save_window_gallery(params, windows, output, args.dpi)
            return
        if directory is not None:
            eigenvector = find_run_eigenvector(directory, params["nm"])
        output = args.output or eigenvector.with_name(eigenvector.stem + "_field")
        sites, radius = load_eigenvector(eigenvector, params, windows)
        output.parent.mkdir(parents=True, exist_ok=True)
        extent = args.extent or display_extent(sites, windows, np.hypot(params["a1_x"], params["a1_y"]), args.repeats)
        x, y, field, coverage = assemble_field(sites, windows, extent, args.spacing)
        uncovered = np.count_nonzero(coverage == 0)
        masked = np.count_nonzero((coverage > 0) & ~np.isfinite(field))
        if uncovered or masked:
            print(f"Blank samples in output grid: {uncovered} outside template coverage, "
                  f"{masked} covered with unavailable field samples")
        replicas = displayed_sites(sites, windows, extent)
        disks = global_disks(replicas, windows)
        block_norms = eigenvector_block_norms(replicas, windows)
        viewport = extent
        if args.extent is None and args.repeats is None and not args.full_domain:
            viewport = mode_extent(x, y, field, disks, block_norms, np.hypot(params["a1_x"], params["a1_y"]), args.crop_fraction)
        print("Plot extent (xmin xmax ymin ymax): " + " ".join(f"{value:.6g}" for value in viewport))
        fig = plot_field(x, y, field, disks,
                         f"nm={params['nm']}, {2 * radius + 1} transverse cells, theta={params['theta']:.4g}",
                         block_norms, extent=viewport)
        starts = np.cumsum([0] + [len(site["coefficients"]) for site in sites])
        np.savez_compressed(f"{output}.npz", x=x, y=y, u=field, coverage=coverage,
                            cells=np.array([(s["cell_x"], s["cell_y"]) for s in sites]),
                            coefficient_offsets=starts, coefficients=np.concatenate([s["coefficients"] for s in sites]),
                            coefficients_include_source_speed=True, basis_prefix=str(prefix.resolve()),
                            eigenvector=str(eigenvector.resolve()), plot_extent=np.asarray(viewport))
        for suffix in ("png", "pdf"):
            fig.savefig(f"{output}.{suffix}", dpi=args.dpi, bbox_inches="tight", pad_inches=0.15)
        print(f"[wrote] {output}.{{png,pdf,npz}}; grid {len(x)} × {len(y)}; actual coefficients at {len(sites)} cells")
        import matplotlib.pyplot as plt
        if not args.no_show:
            plt.show()
        plt.close(fig)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
