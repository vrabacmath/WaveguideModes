"""Plot multipole, capacitance, and interface data together by Neumann mode.

Run from the repository root:
    python src/plot_crystal_matrix_bands.py
Or from build:
    python ../src/plot_crystal_matrix_bands.py
Read whichever band CSVs are available in a run folder and save the plot there:
    python src/plot_crystal_matrix_bands.py run_data_directory/<run_folder>
Use capacitance predictions from a separate run:
    python src/plot_crystal_matrix_bands.py --capacitance path/to/dirac_capacitance_bands_leading.csv

Inputs: multipoleA_m_gamma_k_m_hex*.csv, dirac_capacitance_bands_leading.csv,
and interface_band_<index>.csv, all on the M-Gamma-K-M path.
Structured run folders use bulk_bands.csv and/or interface_bands.csv, with
optional run.log metadata and path_ticks.csv labels.
Set phase_display=pi in run.log to display phase in units of pi, or
interface_sigma_max to set the residual cutoff for magenta minima. All minima are shown.
"""

from pathlib import Path
import argparse
from collections import defaultdict
from dataclasses import dataclass
import csv
import re
from io import StringIO
import warnings

from neumann_modes import band_nm

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator, ScalarFormatter
import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path.cwd()
RUN_DIR = None
OVERLAY_CAPACITANCE = True
CAPACITANCE_FILE = "dirac_capacitance_bands_leading.csv"

SIGMA_THRESHOLD = 0.02   # keep sigma_min minima below this as band points (lower = crisper)
NEUMANN_ZEROS = {10: 3.831705970207512, 11: 1.841183781340660,
                 12: 3.054236928227140, 13: 4.201188941210528,
                 14: 5.317553126083994, 15: 6.415616375700240,
                 20: 7.0155866698156188,
                 21: 5.331442773525032}  # Selected gallery modes, keyed by nm


def high_symmetry_ticks(s, middle_label=r"$X$"):
    """Recover the four segment endpoints from the repeated CSV rows."""
    unique_s = np.unique(np.round(s, 9))
    if unique_s.size < 4:
        return unique_s, [r"$M$"] * unique_s.size
    points_per_segment = (unique_s.size + 2) // 3
    endpoint_indices = [0, points_per_segment - 1, 2 * (points_per_segment - 1),
                        3 * (points_per_segment - 1)]
    endpoint_indices = [min(i, unique_s.size - 1) for i in endpoint_indices]
    return unique_s[endpoint_indices], [r"$M$", r"$\Gamma$", middle_label, r"$M$"]


def resolve_data_path(relative_path):
    relative_path = Path(relative_path)
    if relative_path.is_absolute():
        return relative_path
    if RUN_DIR is not None:
        return RUN_DIR / relative_path
    candidates = [DATA_ROOT / relative_path,
                  DATA_ROOT / "build" / relative_path,
                  SCRIPT_ROOT / "build" / relative_path]
    return next((path for path in candidates if path.is_file()), candidates[-1])


def resolve_output_path(filename):
    return (RUN_DIR if RUN_DIR is not None else DATA_ROOT) / filename


def load_csv(relative_path, min_columns):
    path = resolve_data_path(relative_path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{path} is missing or empty")

    # Read one snapshot: a running sweep can leave its last row half-written.
    contents = path.read_text()
    if contents and not contents.endswith("\n"):
        contents = contents.rpartition("\n")[0]
        warnings.warn(f"{path}: ignoring the unfinished final row; the sweep may still be writing",
                      stacklevel=2)
    if not contents.strip():
        raise ValueError(f"{path}: no complete rows yet; wait for the sweep to write more data")
    try:
        data = np.loadtxt(StringIO(contents), delimiter=",")
    except ValueError as exc:
        raise ValueError(f"{path}: malformed CSV among completed rows: {exc}") from exc
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < min_columns:
        raise ValueError(f"Expected at least {min_columns} columns in {path}, found {data.shape}")
    return data


def extract_bands(data, sigma_threshold=SIGMA_THRESHOLD):
    """Turn a (k-point, omega) sigma_min grid into band points: at each k-point, the local minima
    of sigma_min(omega) below `sigma_threshold` are band crossings. Returns (s, omega, sigma) of
    those minima. No band-sorting is attempted -- the dense set
    of minima already reads as lines, and that avoids fragile branch-tracking across k."""
    s, omega, sigma = data[:, 0], data[:, 1], data[:, 2]
    s_round = np.round(s, 9)
    bs, bw, bsig = [], [], []
    for sv in np.unique(s_round):
        m = s_round == sv
        ww, ss = omega[m], sigma[m]
        order = np.argsort(ww)
        ww, ss = ww[order], ss[order]
        for i in range(1, len(ss) - 1):
            if ss[i] <= ss[i - 1] and ss[i] <= ss[i + 1] and ss[i] < sigma_threshold:
                bs.append(sv); bw.append(ww[i]); bsig.append(ss[i])
    return np.array(bs), np.array(bw), np.array(bsig)


def read_band_csv(path, columns):
    """Skip unavailable or unreadable inputs so the other series can still plot."""
    try:
        data = load_csv(path, columns)
    except (OSError, ValueError) as exc:
        print(f"[skipped] {exc}")
        return None
    data = data[np.isfinite(data[:, :3]).all(axis=1)]
    if not data.size:
        print(f"[skipped] {path}: no finite band rows")
        return None
    return data


def discover_scans(pattern, filename_pattern):
    roots = [RUN_DIR] if RUN_DIR is not None else [DATA_ROOT, DATA_ROOT / "build", SCRIPT_ROOT / "build"]
    scans = {}
    for root in dict.fromkeys(roots):
        for path in sorted(root.glob(pattern)):
            match = re.fullmatch(filename_pattern, path.name)
            if match and path.name not in scans:
                data = read_band_csv(path, 6)
                if data is not None:
                    scans[path.name] = (int(match[1]) if match[1] else None, data)
    return scans.values()


def load_plot_data():
    multipole, capacitance, interface = defaultdict(list), {}, defaultdict(list)
    for nm, data in discover_scans("multipoleA_m_gamma_k_m_hex*.csv",
                                   r"multipoleA_m_gamma_k_m_hex(?:_?(\d+))?\.csv"):
        multipole[nm].append(data)

    if OVERLAY_CAPACITANCE:
        path = resolve_data_path(CAPACITANCE_FILE)
        if path.is_file() or Path(CAPACITANCE_FILE).is_absolute():
            data = read_band_csv(path, 7)
            if data is not None:
                by_mode = defaultdict(list)
                for value in np.unique(data[:, 0]):
                    try:
                        nm = band_nm(value)
                    except ValueError:
                        print(f"[skipped] {path}: invalid mode label {value}")
                        continue
                    by_mode[nm].append(data[data[:, 0] == value, 1:3])
                capacitance = {nm: np.concatenate(rows) for nm, rows in by_mode.items()}

    # Interface filenames use the scan mode_index, which can differ from
    # the frequency family. Prefer the bands that actually cover the scan.
    reference_ranges = defaultdict(list)
    for nm, scans in multipole.items():
        if nm in (None, 0):
            continue
        for scan in scans:
            reference_ranges[nm].append((scan[:, 1].min(), scan[:, 1].max()))
    for nm, rows in capacitance.items():
        reference_ranges[nm].append((rows[:, 1].min(), rows[:, 1].max()))

    for file_nm, data in discover_scans("interface_band_*.csv", r"interface_band_(\d+)\.csv"):
        center = np.median(data[:, 1])
        covering_modes = [(abs(center - (lo + hi) / 2), nm)
                          for nm, ranges in reference_ranges.items()
                          for lo, hi in ranges if lo <= center <= hi]
        nm = file_nm
        if covering_modes:
            nm = min(covering_modes)[1]
        else:
            nearest = min(NEUMANN_ZEROS, key=lambda mode: abs(center - NEUMANN_ZEROS[mode]))
            if abs(center - NEUMANN_ZEROS[nearest]) <= 0.01 * NEUMANN_ZEROS[nearest]:
                nm = nearest
        if nm != file_nm:
            print(f"[interface] file index {file_nm} plotted with nm={nm} based on frequency")
        interface[nm].append(data)
    return multipole, capacitance, interface


def frequency_limits(cap, interface_scans, bulk_frequencies):
    if cap is not None:
        # Zoom to the capacitance band, extending the view for interface samples.
        frequencies = [cap[:, 1], *(scan[:, 1] for scan in interface_scans)]
    else:
        frequencies = [*bulk_frequencies, *(scan[:, 1] for scan in interface_scans)]
    lo = min(values.min() for values in frequencies)
    hi = max(values.max() for values in frequencies)
    if cap is not None:
        # Keep at least one multipole point in view when the predictions and minima are offset.
        for values in bulk_frequencies:
            distance = np.maximum(lo - values, values - hi)
            nearest = values[distance.argmin()]
            lo, hi = min(lo, nearest), max(hi, nearest)
    pad = max(0.08 * (hi - lo), 1e-6 * max(abs(lo), abs(hi), 1))
    return lo - pad, hi + pad


@dataclass
class BandSeries:
    kind: str
    phase: np.ndarray
    omega: np.ndarray
    label: str | None = None
    upper: np.ndarray | None = None
    sigma: np.ndarray | None = None


@dataclass
class BandPanel:
    title: str
    series: list[BandSeries]
    ticks: list[tuple[float, str]]
    omega0: float | None
    limits: tuple[float, float] | None = None
    x_label: str = "Bloch path"
    residual_label: str = r"$\sigma_{\min}(C-zE)$"
    residual_guide: float | None = None


def read_legacy_panels(directory):
    """Read separate multipole, capacitance and interface scan CSVs."""
    multipole, capacitance, interface = load_plot_data()
    modes = sorted(multipole.keys() | capacitance.keys() | interface.keys(),
                   key=lambda nm: (nm is None, nm or 0))
    cap_directory = resolve_data_path(CAPACITANCE_FILE).parent
    references = defaultdict(set)
    for row in read_run_rows(cap_directory, "dirac_capacitance_sources.csv"):
        references[band_nm(float(row["nm"]))].add(float(row["omega0"]))
    ticks = read_path_ticks(directory, "s")

    panels = []
    for nm in modes:
        bulk_scans = multipole.get(nm, [])
        interface_scans = interface.get(nm, [])
        cap = capacitance.get(nm)
        reference = references[nm]
        omega0 = next(iter(reference)) if cap is not None and len(reference) == 1 else None
        series, bulk_frequencies = [], []
        for index, scan in enumerate(bulk_scans):
            phase, omega, sigma = extract_bands(scan)
            label = "Multipole minima"
            if not phase.size:
                phase, omega, sigma = scan[:, :3].T
                label = "Multipole scan samples"
            bulk_frequencies.append(omega)
            series.append(BandSeries("multipole", phase, omega, label if index == 0 else None,
                                     sigma=None if interface_scans else positive_residuals(sigma)))
        if cap is not None:
            series.append(BandSeries("capacitance", cap[:, 0], cap[:, 1], "Capacitance"))
        if interface_scans:
            phase, omega, sigma = np.concatenate(interface_scans)[:, :3].T
            series.append(BandSeries("scan", phase, omega, "Interface scan samples",
                                     sigma=positive_residuals(sigma)))

        mode_ticks = ticks
        if not mode_ticks and (cap is not None or bulk_scans):
            # The legacy bulk filenames identify the M-Gamma-K-M path.
            paths = [scan[:, 0] for scan in bulk_scans]
            if cap is not None:
                paths.append(cap[:, 0])
            path = max(paths, key=lambda values: (np.ptp(values), np.unique(values).size))
            mode_ticks = list(zip(*high_symmetry_ticks(path, r"$K$")))
        title = "Multipole scan" if nm is None else f"Mode {nm}"
        residual_label = r"$\sigma_{\min}(C-zE)$" if interface_scans else r"Multipole $\sigma_{\min}$"
        panels.append(BandPanel(title, series, mode_ticks, omega0,
                                limits=frequency_limits(cap, interface_scans, bulk_frequencies),
                                residual_label=residual_label))
    return panels


def read_run_rows(directory, name):
    path = directory / name
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if None not in row.values()]


def set_frequency_axis(ax, omega0):
    if omega0 is None:
        ax.set_ylabel(r"Frequency $\omega$")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        return
    formatter = ScalarFormatter(useOffset=False, useMathText=True)
    formatter.set_powerlimits((-3, 4))
    ax.yaxis.set_major_formatter(formatter)
    ax.set_ylabel(r"Frequency shift $\omega-\omega_0$")


def read_path_ticks(directory, coordinate, scale=1.):
    return [(float(row[coordinate]) / scale, r"$\Gamma$" if row["label"] == "Gamma" else row["label"])
            for row in read_run_rows(directory, "path_ticks.csv") if row.get(coordinate)]


BULK_COLOR = "#457a97"
SCATTER_STYLES = {
    "multipole": dict(s=12, color=BULK_COLOR, zorder=1),
    "capacitance": dict(s=30, marker="o", facecolors="none", edgecolors=BULK_COLOR, linewidths=1, zorder=3),
    "scan": dict(s=26, marker="x", color="#687583", linewidths=1, zorder=4),
    "in_gap": dict(s=48, marker="x", color="#a21975", linewidths=1.5, zorder=4),
    "minimum": dict(s=30, marker="x", color="#687583", linewidths=1.5, zorder=4),
}
RESIDUAL_SIZES = {"multipole": 12, "scan": 20, "in_gap": 36, "minimum": 22.5}


def render_band_panels(panels, output):
    """Draw frequency and residual panels from either input format."""
    if not panels:
        print(f"No usable band CSVs found in {output.parent}")
        return None
    with_residual = [any(series.sigma is not None for series in panel.series) for panel in panels]
    heights = [height for present in with_residual for height in ([3, 1.15] if present else [3])]
    fig = plt.figure(figsize=(8.4, sum(heights) * 1.1 + 1.15), layout="constrained")
    grid = fig.add_gridspec(len(heights), 1, height_ratios=heights)
    index = 0
    for panel, present in zip(panels, with_residual):
        ax = fig.add_subplot(grid[index, 0])
        residual = fig.add_subplot(grid[index + 1, 0], sharex=ax) if present else None
        index += 2 if present else 1
        origin = panel.omega0 if panel.omega0 is not None else 0.
        for series in panel.series:
            phase, omega = series.phase, series.omega - origin
            if series.upper is not None:
                upper = series.upper - origin
                ax.fill_between(phase, omega, upper, color="#bbd6e8", alpha=.75, label=series.label)
                ax.plot(phase, upper, color=BULK_COLOR, lw=1.1)
                ax.plot(phase, omega, color=BULK_COLOR, lw=1.1)
            elif series.kind == "line":
                ax.plot(phase, omega, color=BULK_COLOR, lw=1.1, label=series.label)
            else:
                style = SCATTER_STYLES[series.kind]
                ax.scatter(phase, omega, label=series.label, **style)
                if series.sigma is not None:
                    residual.scatter(phase, series.sigma, color=style["color"],
                                     marker=style.get("marker"), s=RESIDUAL_SIZES[series.kind])
        if panel.limits is not None:
            lo, hi = panel.limits
            # ax.set_ylim(lo - origin, hi - origin)
        if residual is not None and panel.residual_guide is not None:
            residual.axhline(panel.residual_guide, color="#83939e", lw=1, ls="--")
        style_band_panel(ax, residual, panel.omega0, panel.title, panel.ticks,
                         panel.x_label, panel.residual_label)
    fig.savefig(output, dpi=250)
    print(f"[wrote] {output}")
    return fig


def positive_residuals(sigma):
    # The log axis cannot show zero. Put zero markers below the smallest positive sample.
    lowest = np.min(sigma[sigma > 0], initial=np.inf)
    floor = lowest / 10 if np.isfinite(lowest) else 1e-16
    return np.where(sigma > 0, sigma, floor)


def style_band_panel(ax, residual, omega0, title, ticks, x_label, residual_label):
    set_frequency_axis(ax, omega0)
    if omega0 is not None:
        title += "\n" + rf"$\omega_0={omega0:.10g}$"
    bottom = ax
    if residual is not None:
        ax.tick_params(axis="x", labelbottom=False)
        residual.set_yscale("log")
        residual.set_ylabel(residual_label)
        lo, hi = residual.get_ylim()
        if lo > 0 and hi / lo < 2:
            residual.yaxis.set_major_locator(MaxNLocator(nbins=4))
            residual.yaxis.set_major_formatter(FormatStrFormatter("%.4g"))
            residual.yaxis.set_minor_locator(NullLocator())
        bottom = residual
    for panel in {ax, bottom}:
        panel.spines[["top", "right"]].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#dbe2e7", linewidth=.7)
    has_legend = bool(ax.get_legend_handles_labels()[0])
    ax.set_title(title, loc="left", fontsize=14, pad=30 if has_legend else 6)
    if has_legend:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), ncol=3, fontsize=8.5, frameon=False)
    if ticks:
        bottom.set_xticks(*zip(*ticks))
    bottom.set_xlabel(x_label)


def covers_period(axis, nominal_count, expected_count):
    """Allow both endpoint conventions and extra samples on a full-period mesh."""
    if len(axis) < expected_count or len(axis) < 2:
        return False
    turns = np.unique(np.round(np.asarray(axis) / (2 * np.pi), 10) % 1)
    gaps = np.diff(np.r_[turns, turns[0] + 1])
    repeats_endpoint = np.isclose(axis[-1] - axis[0], 2 * np.pi, atol=1e-9, rtol=0)
    return len(turns) >= 2 and max(gaps) <= 1 / max(2, nominal_count - int(repeats_endpoint)) + 1e-9


def resolved_band_edge(grid, upper):
    """Allow one neighboring grid step of frequency variation at the sampled extremum."""
    edge = grid.max() if upper else grid.min()
    at_edge = grid == edge
    margin = max(np.max(np.abs(np.roll(grid, step, axis=axis)[at_edge] - edge))
                 for axis in (0, 1) for step in (-1, 1))
    return edge + margin if upper else edge - margin


def sampled_gap_bounds(rows, minima, metadata):
    """Classify against every band's full 2D frequency range on both crystals."""
    bounds = np.full((len(minima), 2), np.nan)
    sides = {row["side"] for row in rows}
    if len(sides) < 2 and not (metadata.get("equivalent_bulk") == "1" and sides == {"upper"}):
        return bounds

    kt = int(metadata.get("k_points", 0))
    kn = int(metadata.get("transverse_points", 0))
    surfaces = defaultdict(dict)
    for row in rows:
        if row.get("transverse_phase"):
            transverse = float(row["transverse_phase"])
        elif kn and row.get("transverse_index"):
            transverse = 2 * np.pi * int(row["transverse_index"]) / kn
        else:
            return bounds
        # Dot products in reciprocal coordinates can differ by roundoff across a row.
        point = (round(float(row["theta"]), 10), round(transverse, 10))
        surface = surfaces[row["side"], int(row["band"])]
        if point in surface or not np.isfinite((*point, float(row["omega"]))).all():
            return bounds
        surface[point] = float(row["omega"])

    intervals = defaultdict(list)
    matched = np.ones(len(minima), dtype=bool)
    refined = metadata.get("interface_refined") == "1"
    for (side, band), surface in surfaces.items():
        phases = sorted({p for p, _ in surface})
        transverse = sorted({q for _, q in surface})
        if (len(surface) != len(phases) * len(transverse)
                or not covers_period(phases, kt or len(phases), int(metadata.get("path_samples", kt)))
                or not covers_period(transverse, kn or len(transverse), int(metadata.get("transverse_samples", kn)))):
            return bounds
        grid = np.array([[surface[p, q] for q in transverse] for p in phases])
        intervals[side].append((band, grid.min(), grid.max(),
                                resolved_band_edge(grid, False), resolved_band_edge(grid, True)))
        if refined:
            matched &= (minima[:, 0] >= phases[0] - 1e-9) & (minima[:, 0] <= phases[-1] + 1e-9)
        else:
            matched &= np.isclose(minima[:, :1], phases, atol=1e-9, rtol=0).any(axis=1)

    if any(np.any(np.diff(sorted(b[0] for b in bands)) != 1) for bands in intervals.values()):
        return bounds
    bands = [band for side in intervals.values() for band in side]
    if "bulk_gap_lo" in metadata and "bulk_gap_hi" in metadata:
        lo, hi = float(metadata["bulk_gap_lo"]), float(metadata["bulk_gap_hi"])
    else:
        # Older files contain the band samples but no saved search interval.
        edge = max(min(b[1] for b in side) for side in intervals.values())
        ceiling = min(max(b[2] for b in side) for side in intervals.values())
        gaps = []
        for _, start, end, _, _ in sorted(bands, key=lambda b: b[1]):
            if edge >= ceiling or start > ceiling:
                break
            if edge < start:
                gaps.append((edge, start))
            edge = max(edge, end)
        if not gaps:
            return bounds
        lo, hi = max(gaps, key=lambda gap: gap[1] - gap[0])
    # Refined phases use the same full-mesh gap the solver searched.
    lower, upper = lo, hi
    if not refined:
        lower = max((b[4] for b in bands if b[2] <= lo), default=np.inf)
        upper = min((b[3] for b in bands if b[1] >= hi), default=-np.inf)
    inside = matched & (minima[:, 1] > lower) & (minima[:, 1] < upper)
    bounds[inside] = lower, upper
    return bounds


def read_run_panels(directory):
    log = directory / "run.log"
    metadata = dict(line.split("=", 1) for line in log.read_text().splitlines() if "=" in line) if log.is_file() else {}
    bulk = read_run_rows(directory, "bulk_bands.csv")
    minima = read_run_rows(directory, "interface_bands.csv")
    if not bulk and not minima:
        return []

    # In older projected runs the phase grid is stored in theta and the
    # separate high-symmetry path uses s. No special tick positions are assumed.
    run_mode = metadata.get("nm")
    path_kind = metadata.get("path")
    if path_kind is None:
        band_points = {(row.get("nm"), row["side"], row["band"], row.get("s") or row.get("theta"))
                       for row in bulk}
        projected = len(band_points) < len(bulk)
    else:
        projected = path_kind == "projected"
    coordinate = "theta" if projected or not (bulk or minima)[0].get("s") else "s"
    phase_in_pi = coordinate == "theta" and metadata.get("phase_display") == "pi"
    phase_scale = np.pi if phase_in_pi else 1.
    x_label = r"Tangential Bloch phase $\theta$" if coordinate == "theta" else "Bloch path"
    if phase_in_pi:
        x_label = r"Tangential Bloch phase $\theta/\pi$"
    ticks = read_path_ticks(directory, coordinate, phase_scale)
    complete = metadata.get("status", "complete") == "complete"

    bulk_by_mode = defaultdict(list)
    minima_by_mode = defaultdict(list)
    for row in bulk:
        bulk_by_mode[row.get("nm") or run_mode].append(row)
    for row in minima:
        if row.get(coordinate):
            minima_by_mode[row.get("nm") or run_mode].append(row)
    if minima and not minima_by_mode:
        print(f"[interface minima skipped] Missing {coordinate} coordinates for this bulk path")
    sigma_max = float(metadata["interface_sigma_max"]) if "interface_sigma_max" in metadata else None
    if sigma_max is not None:
        if not np.isfinite(sigma_max) or sigma_max <= 0:
            raise ValueError("interface_sigma_max must be positive and finite")
    modes = sorted(bulk_by_mode.keys() | minima_by_mode.keys(),
                   key=lambda nm: (nm is None, int(nm) if nm is not None else 0))

    panels = []
    for nm in modes:
        omega0_text = metadata.get(f"omega0_{nm}") or (metadata.get("omega0") if run_mode == nm else None)
        omega0 = float(omega0_text) if omega0_text is not None else None
        groups = defaultdict(lambda: defaultdict(list))
        for row in bulk_by_mode[nm]:
            groups[row["side"], int(row["band"])][float(row[coordinate])].append(float(row["omega"]))

        series, limits = [], None
        for index, samples in enumerate(groups.values()):
            phases = sorted(samples)
            positions = np.array(phases) / phase_scale
            lo = np.array([min(samples[phase]) for phase in phases])
            hi = np.array([max(samples[phase]) for phase in phases]) if projected else None
            label = ("Projected bulk bands" if projected else "Bulk bands") if index == 0 else None
            series.append(BandSeries("line", positions, lo, label, upper=hi))

        if minima_by_mode.get(nm):
            candidates = np.array([(float(row[coordinate]), float(row["omega"]), float(row["sigma_min"]))
                                   for row in minima_by_mode[nm]])
            sigma = positive_residuals(candidates[:, 2])
            bounds = (sampled_gap_bounds(bulk_by_mode[nm], candidates, metadata)
                      if projected and complete and nm is not None else np.full((len(candidates), 2), np.nan))
            in_gap = np.isfinite(bounds[:, 0])
            in_gap &= np.array([row.get("branch_match") != "0" for row in minima_by_mode[nm]])
            if sigma_max is not None:
                in_gap &= candidates[:, 2] < sigma_max
            other_label = "Other interface minima" if in_gap.any() else "Interface minima"
            for mask, kind, label in [(in_gap, "in_gap", "Resolved minima in sampled gap"),
                                      (~in_gap, "minimum", other_label)]:
                if mask.any():
                    phase, omega, _ = candidates[mask].T
                    series.append(BandSeries(kind, phase / phase_scale, omega, label, sigma=sigma[mask]))
            if in_gap.any():
                lo, hi = bounds[in_gap, 0].min(), bounds[in_gap, 1].max()
                margin = .13 * (hi - lo)
                limits = (min(lo, candidates[:, 1].min()) - margin,
                          max(hi, candidates[:, 1].max()) + margin)
        title = metadata.get("title") or (f"Mode {nm}" if nm is not None else "Bands")
        if complete and nm == run_mode and not minima_by_mode.get(nm):
            if "interface_scan_skipped" in metadata:
                title += f" · {metadata['interface_scan_skipped']}"
            elif "interface_omega_lo" in metadata and "bulk_gap_lo" in metadata:
                title += " · No interior minimum in searched gap"
        panels.append(BandPanel(title, series, ticks, omega0, limits, x_label, residual_guide=sigma_max))
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="run folder containing the CSVs; also saves plots here")
    parser.add_argument("--capacitance", type=Path,
                        help="capacitance CSV (relative to the working directory); overrides the data-folder default")
    parser.add_argument("--no-show", action="store_true", help="save without opening a plot window")
    args = parser.parse_args()
    RUN_DIR = args.directory.resolve() if args.directory is not None else None
    if RUN_DIR is not None and not RUN_DIR.is_dir():
        parser.error(f"not a directory: {RUN_DIR}")
    if args.capacitance is not None:
        CAPACITANCE_FILE = args.capacitance.resolve()
    if args.no_show:
        plt.switch_backend("Agg")
    try:
        if RUN_DIR is not None and any((RUN_DIR / name).is_file()
                                       for name in ("bulk_bands.csv", "interface_bands.csv")):
            panels = read_run_panels(RUN_DIR)
            output = RUN_DIR / "bands.pdf"
        else:
            panels = read_legacy_panels(RUN_DIR or DATA_ROOT)
            output = resolve_output_path("crystal_matrix_band_lines.pdf")
        fig = render_band_panels(panels, output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if fig is not None and not args.no_show:
        plt.show()
