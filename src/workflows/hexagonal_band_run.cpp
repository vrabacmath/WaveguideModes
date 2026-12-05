#include "workflows/hexagonal_band_run.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include "workflows/dirac_bands.h"
#include "workflows/interface_spectrum.h"
#include "tools.h"

namespace workflows {
namespace {

struct BulkBandSample {
    int point, band;
    double s, theta, transverse_phase;
    Vector2d alpha;
    cpxd omega, z;
};

using Interval = std::pair<double, double>;

struct BulkBandResult {
    double omega0 = 0, delta = 0;
    double omega_min = std::numeric_limits<double>::infinity();
    double omega_max = -std::numeric_limits<double>::infinity();
    std::vector<Interval> band_ranges;
    std::vector<BulkBandSample> samples;
};

std::ofstream open_output(const std::filesystem::path& path) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}

std::vector<KPoint> projected_path(const Crystal& crystal, int count) {
    const Vector2d b1 = crystal.get_reciprocal_vectors().first;
    std::vector<KPoint> path;
    for (int i = 0; i < count; ++i) {
        const double fraction = double(i) / (count - 1);
        const Vector2d alpha = fraction * b1;
        path.push_back({fraction, alpha.x(), alpha.y()});
    }
    return path;
}

BulkBandResult compute_bulk_bands(const Crystal& crystal, const DiracModeFamily& family,
                                  const std::vector<KPoint>& path, int transverse_points, const char* label) {
    const auto [a1, a2] = crystal.get_lattice_vectors();
    const auto b2 = crystal.get_reciprocal_vectors().second;
    BulkBandResult result;
    result.omega0 = family.omega0;
    result.delta = crystal.get_delta();
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto& kp = path[i];
        const Vector2d base(kp.alpha_x, kp.alpha_y);
        for (int j = 0; j < transverse_points; ++j) {
            const Vector2d alpha = base + (double(j) / transverse_points) * b2;
            const double theta = a1.dot(base);
            const auto bands = capacitance_bands_at(crystal, family, alpha);
            for (Index band = 0; band < bands.shifts.size(); ++band) {
                const cpxd z = bands.shifts(band), omega = result.omega0 + result.delta * z;
                if (band == static_cast<Index>(result.band_ranges.size()))
                    result.band_ranges.emplace_back(omega.real(), omega.real());
                auto& [lo, hi] = result.band_ranges[band];
                lo = std::min(lo, omega.real());
                hi = std::max(hi, omega.real());
                result.omega_min = std::min(result.omega_min, omega.real());
                result.omega_max = std::max(result.omega_max, omega.real());
                result.samples.push_back({static_cast<int>(i), static_cast<int>(band), kp.s, theta,
                                          a2.dot(alpha), alpha, omega, z});
            }
        }
        Tools::print_stage_progress(label, static_cast<int>(i + 1), static_cast<int>(path.size()));
    }
    Tools::finish_progress_line();
    return result;
}

void write_bulk_bands(std::ostream& out, const BulkBandResult& bands, const char* side, int nm) {
    for (const auto& b : bands.samples)
        out << side << ',' << nm << ',' << b.point << ',' << b.band << ',' << b.s << ',' << b.theta
            << ',' << b.transverse_phase << ',' << b.alpha.x() << ',' << b.alpha.y()
            << ',' << b.omega.real() << ',' << b.omega.imag() << ',' << b.z.real() << ',' << b.z.imag() << '\n';
}

void write_multipole_bands(const Crystal& crystal, const BulkBandResult& bulk,
                           const std::vector<KPoint>& path, const HexagonalBandOptions& opt,
                           const std::filesystem::path& directory, std::ostream& log) {
    const double pad = std::max(.25 * (bulk.omega_max - bulk.omega_min), .01 * opt.delta);
    const auto [lo, hi] = opt.omega_range.value_or(Interval{bulk.omega_min - pad, bulk.omega_max + pad});
    if (lo <= 0 || opt.omega_points < 3 || !std::isfinite(opt.omega_imag) || opt.omega_imag < 0 ||
        opt.multipole_order < 0)
        throw std::invalid_argument("Multipole reference requires positive frequencies, at least three samples, and nonnegative order and omega_imag");
    const int order = opt.multipole_order ? opt.multipole_order : crystal.suggested_multipole_order(hi);
    log << "multipole_order=" << order << "\nmultipole_omega_points=" << opt.omega_points
        << "\nmultipole_omega_lo=" << lo << "\nmultipole_omega_hi=" << hi
        << "\nmultipole_omega_imag=" << opt.omega_imag << '\n' << std::flush;
    auto out = open_output(directory / "multipole_bands.csv");
    out << "nm,point,s,omega,sigma_min\n";
    std::vector<std::vector<double>> predictions(path.size());
    for (const auto& band : bulk.samples)
        if (band.omega.real() > lo && band.omega.real() < hi)
            predictions[band.point].push_back(band.omega.real());
    const auto scan_point = [&](std::size_t i) {
        const auto& p = path[i];
        const Vector2d alpha(p.alpha_x, p.alpha_y);
        std::map<double, double> samples;
        const auto eval = [&](double omega) {
            const auto [it, inserted] = samples.try_emplace(omega);
            if (inserted)
                it->second = measure_matrix(crystal.multipole_matrix({omega, opt.omega_imag}, alpha, order)).sigma_min;
            return it->second;
        };
        const int intervals = opt.omega_points - 1;
        for (int j = 0; j <= intervals; ++j) eval(std::lerp(lo, hi, double(j) / intervals));
        auto& hints = predictions[i]; // Capacitance eigenvalues already come in frequency order.
        hints.erase(std::unique(hints.begin(), hints.end()), hints.end());
        for (std::size_t j = 0; j < hints.size(); ++j) {
            const double z = hints[j];
            const double left = j == 0 ? lo : hints[j - 1];
            const double right = j + 1 == hints.size() ? hi : hints[j + 1];
            const double step = std::min({(hi - lo) / (4 * intervals), (z - left) / 4, (right - z) / 4});
            eval(z - step);
            eval(z);
            eval(z + step);
        }
        const std::vector<std::pair<double, double>> coarse(samples.begin(), samples.end());
        std::vector<std::pair<double, double>> minima;
        for (std::size_t j = 1; j + 1 < coarse.size(); ++j) {
            auto [omega, sigma] = coarse[j];
            if (sigma > coarse[j - 1].second || sigma > coarse[j + 1].second ||
                (sigma == coarse[j - 1].second && sigma == coarse[j + 1].second)) continue;
            double left = coarse[j - 1].first, right = coarse[j + 1].first;
            constexpr double factor = .6180339887498948482;
            for (int iter = 0; iter < 28 && right - left > 1e-11; ++iter) {
                const double a = std::lerp(left, right, 1 - factor), b = std::lerp(left, right, factor);
                const double fa = eval(a), fb = eval(b);
                if (fa < sigma) { omega = a; sigma = fa; }
                if (fb < sigma) { omega = b; sigma = fb; }
                if (fa < fb) right = b;
                else left = a;
            }
            minima.emplace_back(omega, sigma);
        }
        return minima;
    };

    struct PointResult {
        std::vector<std::pair<double, double>> minima;
        std::exception_ptr error;
    };
    std::vector<std::optional<PointResult>> completed(path.size());
    std::size_t next = 0;
    std::exception_ptr failure;
    std::atomic<bool> stop{false};
    #pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = 0; i < path.size(); ++i) {
        if (stop.load(std::memory_order_relaxed)) continue;
        PointResult result;
        try {
            result.minima = scan_point(i);
        } catch (...) {
            result.error = std::current_exception();
        }

        // Flush each finished prefix in path order while other points keep scanning.
        #pragma omp critical(waveguide_multipole_output)
        {
            if (!failure) {
                try {
                    completed[i] = std::move(result);
                    while (next < path.size() && completed[next]) {
                        const auto& point = *completed[next];
                        if (point.error) std::rethrow_exception(point.error);
                        for (const auto& [omega, sigma] : point.minima)
                            out << opt.nm << ',' << next << ',' << path[next].s << ',' << omega << ',' << sigma << '\n';
                        out.flush();
                        completed[next++].reset();
                        Tools::print_stage_progress("Multipole reference", static_cast<int>(next),
                                                    static_cast<int>(path.size()));
                    }
                } catch (...) {
                    failure = std::current_exception();
                    stop.store(true, std::memory_order_relaxed);
                }
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    Tools::finish_progress_line();
}

// Each band's interval covers every sampled Bloch vector. The complement of
// their union inside both bulk envelopes gives the common enclosed gaps.
std::optional<Interval> largest_common_gap(std::vector<Interval> bands, double lo, double hi) {
    std::sort(bands.begin(), bands.end());
    std::optional<Interval> widest;
    for (const auto& [start, end] : bands) {
        if (lo >= hi || start > hi) break;
        if (start > lo && (!widest || start - lo > widest->second - widest->first))
            widest = Interval{lo, start};
        lo = std::max(lo, end);
    }
    return widest;
}

void compute_interface_bands(const InterfaceBandOptions& opt, const Crystal& upper, const Crystal& lower,
                             const std::vector<KPoint>& path, double omega0,
                             std::optional<Interval> omega_range, const std::filesystem::path& directory) {
    const auto [a1, up_a2] = upper.get_lattice_vectors();
    const auto [down_a1, down_a2] = lower.get_lattice_vectors();
    constexpr int phase_subdivisions = 8;
    constexpr double min_overlap = .65;
    auto samples = open_output(directory / "interface_scan.csv");
    auto minima = open_output(directory / "interface_bands.csv");
    samples << "point,theta,z,omega,sigma_min\n";
    minima << "point,theta,z,omega,sigma_min" << (opt.refined ? ",branch_match\n" : "\n");
    if (!omega_range) return;
    const auto [omega_lo, omega_hi] = *omega_range;
    const double z_lo = (omega_lo - omega0) / opt.delta, z_hi = (omega_hi - omega0) / opt.delta;
    using Seeds = std::vector<InterfaceMode>;
    const auto scan_phase = [&](std::size_t point, const Vector2d& alpha, const Seeds& parents) {
        const double theta = a1.dot(alpha);
        const auto p = build_periodic_interface_patch(opt.window_radius, opt.patch_radius, opt.colbrook,
            {a1, up_a2}, {down_a1, down_a2}, opt.nm, upper.get_disks(), lower.get_disks(), opt.fringe,
            opt.points_per_disk, omega0, alpha, opt.background_speed, opt.multipole_order, false, false);
        const auto C = assemble_interface_sparse_matrix(p);
        const auto E = interface_embedding(make_interface_layout(p));
        double lower = z_lo, upper = z_hi;
        int intervals = opt.refined ? std::min(opt.z_intervals, 16) : opt.z_intervals;
        Eigen::VectorXcd seed;
        if (!parents.empty()) {
            const auto [first, last] = std::minmax_element(parents.begin(), parents.end(),
                [](const auto& a, const auto& b) { return a.z < b.z; });
            const double pad = (z_hi - z_lo) / 4;
            lower = std::max(z_lo, first->z - pad);
            upper = std::min(z_hi, last->z + pad);
            intervals = std::min(intervals, 8);
            seed = std::min_element(parents.begin(), parents.end(),
                [](const auto& a, const auto& b) { return a.sigma < b.sigma; })->vector;
        }
        InterfaceSearch search;
        try {
            search = search_interface_modes(C, E, lower, upper, intervals, true, seed, {}, false, opt.refined);
        } catch (const std::runtime_error& error) {
            std::cerr << "At theta=" << theta << ", retrying with dense SVD (" << error.what() << ")\n";
            search = search_interface_modes(C, E, lower, upper, intervals, true, seed, {}, true, opt.refined);
        }
        const auto write_point = [&](std::ostream& out, double z, double sigma) {
            out << point << ',' << theta << ',' << z << ',' << omega0 + opt.delta * z << ',' << sigma;
        };
        for (const auto& [z, sigma] : search.samples) {
            write_point(samples, z, sigma);
            samples << '\n';
        }
        Seeds candidates;
        for (const auto& [z, sigma] : search.minima) {
            double residual = sigma;
            bool matched = parents.empty();
            // Track a branch a little beyond the plotting cutoff so a coarse
            // discovery can lead to better-resolved points at nearby phases.
            if (opt.refined && sigma <= 10 * opt.sigma_max) {
                auto mode = interface_dense_mode(C, E, z);
                residual = mode.sigma;
                matched = matched || std::any_of(parents.begin(), parents.end(), [&](const auto& parent) {
                    return std::abs(parent.vector.dot(mode.vector)) >= min_overlap;
                });
                if (matched && residual <= 10 * opt.sigma_max) candidates.push_back(std::move(mode));
            }
            write_point(minima, z, residual);
            if (opt.refined) minima << ',' << matched;
            minima << '\n';
        }
        samples.flush();
        minima.flush();
        std::cout << "Interface phase theta=" << theta
                  << ", " << search.minima.size() << " interior minima" << std::endl;
        return candidates;
    };

    const auto alpha_at = [&](std::size_t i) { return Vector2d(path[i].alpha_x, path[i].alpha_y); };
    if (!opt.refined) {
        for (std::size_t i = 0; i < path.size(); ++i) scan_phase(i, alpha_at(i), {});
        return;
    }
    const auto last = phase_subdivisions * (path.size() - 1);
    const Vector2d first_alpha = alpha_at(0), last_alpha = alpha_at(path.size() - 1);
    const auto scan_at = [&](std::size_t point, const Seeds& parents) {
        const double t = double(point) / last;
        return scan_phase(point, (1 - t) * first_alpha + t * last_alpha, parents);
    };
    std::map<std::size_t, Seeds> phases;
    for (std::size_t point = 0; point <= last; point += phase_subdivisions)
        phases.emplace(point, scan_at(point, {}));
    if (std::none_of(phases.begin(), phases.end(), [](const auto& p) { return !p.second.empty(); })) {
        // A branch can cross the gap between two coarse phases.
        for (std::size_t point = phase_subdivisions / 2; point < last; point += phase_subdivisions)
            phases.emplace(point, scan_at(point, {}));
    }
    for (std::size_t step = phase_subdivisions; step > 1; step /= 2) {
        for (std::size_t left = 0; left < last; left += step) {
            const auto a = phases.find(left), b = phases.find(left + step);
            const auto mid = left + step / 2;
            if (a == phases.end() || b == phases.end() || phases.contains(mid)) continue;
            Seeds parents = a->second;
            parents.insert(parents.end(), b->second.begin(), b->second.end());
            if (!parents.empty()) phases.emplace(mid, scan_at(mid, parents));
        }
    }
}

void run_bands(const InterfaceBandOptions& opt, Lattice lattice_up, const std::vector<Disk>& disks_up,
               Lattice lattice_down, const std::vector<Disk>& disks_down, bool projected, bool interface,
               bool equivalent_bulk, const std::filesystem::path& directory,
               const std::string& command, const std::string& overrides,
               const HexagonalBandOptions* multipole = nullptr, const std::string& primary_side = "upper") {
    std::filesystem::create_directories(directory);
    auto log = open_output(directory / "run.log");
    log << "format_version=1\ncommand=" << command << "\nrequested_overrides=" << overrides
        << "\nbulk_model=leading_capacitance\npath=" << (projected ? "projected" : "high-symmetry")
        << "\ninterface=" << interface << "\nnm=" << opt.nm << "\nreference_disk=0"
        << "\nbackground_speed=" << opt.background_speed << "\ndelta=" << opt.delta
        << "\nk_points=" << opt.k_points << "\ntransverse_points=" << (projected ? opt.transverse_points : 1)
        << "\npoints_per_disk=" << opt.points_per_disk;
    if (interface) {
        log << "\nequivalent_bulk=" << equivalent_bulk << "\ninterface_sigma_max=" << opt.sigma_max
            << "\ninterface_refined=" << opt.refined
            << "\nwindow_radius=" << opt.window_radius << "\npatch_radius=" << opt.patch_radius
            << "\ncolbrook=" << opt.colbrook << "\nfringe=" << opt.fringe
            << "\nmultipole_order=" << opt.multipole_order << "\nz_intervals=" << opt.z_intervals
            << "\ninterface_range_source=largest_common_bulk_gap";
    } else if (!projected) {
        log << "\nbulk_side=" << primary_side << "\nequivalent_bulk=" << equivalent_bulk;
    }
    log << '\n' << std::flush;
    try {
        const auto mode = decode_nm(opt.nm);
        if (opt.k_points < 2 || (projected && opt.transverse_points < 2) || opt.delta <= 0 ||
            opt.points_per_disk < 8 || opt.points_per_disk <= 2 * mode.m_ang)
            throw std::invalid_argument("Require positive contrast, at least two Bloch samples per swept axis and enough boundary points for nm");
        if (opt.omega_range && (!std::isfinite(opt.omega_range->first) || !std::isfinite(opt.omega_range->second) ||
                               opt.omega_range->first >= opt.omega_range->second))
            throw std::invalid_argument("--omega-range requires finite increasing bounds");
        if (interface && (!std::isfinite(opt.sigma_max) || opt.sigma_max <= 0))
            throw std::invalid_argument("Interface residual cutoff must be positive and finite");
        if (interface && (opt.window_radius < 0 || opt.patch_radius < opt.window_radius ||
            opt.colbrook < 0 || opt.fringe < 0 || opt.z_intervals < 2 ||
            opt.multipole_order < mode.m_ang || opt.multipole_order > (opt.points_per_disk - 2) / 2))
            throw std::invalid_argument("Invalid interface window, padding, Fourier order or z intervals");

        auto geometry = open_output(directory / "geometry.csv");
        geometry << "side,disk,a1_x,a1_y,a2_x,a2_y,center_x,center_y,radius,interior_speed\n";
        auto write_cell = [&](const char* side, const Crystal& crystal) {
            const auto [t, n] = crystal.get_lattice_vectors();
            const auto& disks = crystal.get_disks();
            for (std::size_t i = 0; i < disks.size(); ++i) {
                const auto& d = disks[i];
                geometry << side << ',' << i << ',' << t.x() << ',' << t.y() << ',' << n.x() << ',' << n.y()
                         << ',' << d.c.x() << ',' << d.c.y() << ',' << d.r << ',' << d.v_b << '\n';
            }
            geometry.flush();
        };
        const Crystal upper(disks_up, opt.delta, lattice_up.a1, lattice_up.a2, opt.points_per_disk, opt.background_speed);
        const Crystal lower(disks_down, opt.delta, lattice_down.a1, lattice_down.a2, opt.points_per_disk, opt.background_speed);
        write_cell(primary_side.c_str(), upper);
        if (interface) write_cell("lower", lower);
        const auto family_up = build_dirac_mode_family(upper, 0, opt.nm);
        const auto family_down = interface ? build_dirac_mode_family(lower, 0, opt.nm) : DiracModeFamily{};
        if (interface && (family_up.disk_indices.size() != disks_up.size() ||
                          family_down.disk_indices.size() != disks_down.size() ||
                          std::abs(family_up.omega0 - family_down.omega0) >
                              64 * std::numeric_limits<double>::epsilon() * family_up.omega0))
            throw std::invalid_argument("This interface patch requires all disks on both sides to share v_b/r for the selected family");
        log << "omega0=" << family_up.omega0 << '\n';
        if (interface) log << "lower_reference_disk=0\n";
        log.flush();

        const auto path = projected ? projected_path(upper, opt.k_points) : upper.make_m_gamma_k_m_path(opt.k_points);
        if (!projected) {
            auto ticks = open_output(directory / "path_ticks.csv");
            ticks << "s,label\n";
            const char* labels[] = {"M", "Gamma", "K", "M"};
            for (int i = 0; i < 4; ++i) ticks << path[i * (opt.k_points - 1)].s << ',' << labels[i] << '\n';
        }

        auto bulk = open_output(directory / "bulk_bands.csv");
        bulk << "side,nm,point,band,s,theta,transverse_phase,alpha_x,alpha_y,omega,omega_imag,z,z_imag\n";
        std::cout << "Computing " << primary_side << " bulk bands for nm=" << opt.nm << std::endl;
        const char* label = primary_side == "lower" ? "Lower bulk" : "Upper bulk";
        const auto top = compute_bulk_bands(upper, family_up, path, projected ? opt.transverse_points : 1, label);
        write_bulk_bands(bulk, top, primary_side.c_str(), opt.nm);
        log << primary_side << "_omega_min=" << top.omega_min << '\n'
            << primary_side << "_omega_max=" << top.omega_max << '\n';
        bulk.flush();
        if (multipole) write_multipole_bands(upper, top, path, *multipole, directory, log);
        if (interface) {
            auto bands = top.band_ranges;
            double lo = top.omega_min, hi = top.omega_max;
            if (!equivalent_bulk) {
                const auto lower_path = projected_path(lower, opt.k_points);
                const auto bottom = compute_bulk_bands(lower, family_down, lower_path, opt.transverse_points, "Lower bulk");
                write_bulk_bands(bulk, bottom, "lower", opt.nm);
                log << "lower_omega_min=" << bottom.omega_min << "\nlower_omega_max=" << bottom.omega_max << '\n';
                bands.insert(bands.end(), bottom.band_ranges.begin(), bottom.band_ranges.end());
                lo = std::max(lo, bottom.omega_min);
                hi = std::min(hi, bottom.omega_max);
            }
            bulk.flush();
            const auto gap = largest_common_gap(std::move(bands), lo, hi);
            std::optional<Interval> scan_range;
            if (gap) {
                log << "bulk_gap_lo=" << gap->first << "\nbulk_gap_hi=" << gap->second << '\n';
                lo = std::nextafter(gap->first, gap->second);
                hi = std::nextafter(gap->second, gap->first);
                if (opt.omega_range) {
                    lo = std::max(lo, opt.omega_range->first);
                    hi = std::min(hi, opt.omega_range->second);
                }
                const double z_lo = (lo - top.omega0) / opt.delta, z_hi = (hi - top.omega0) / opt.delta;
                if (lo < hi && z_lo < z_hi && top.omega0 + opt.delta * z_lo > gap->first &&
                    top.omega0 + opt.delta * z_hi < gap->second) {
                    scan_range = Interval{lo, hi};
                    log << "interface_omega_lo=" << lo << "\ninterface_omega_hi=" << hi << '\n';
                }
            }
            if (!scan_range) {
                const char* reason = gap ? "No searchable interval inside selected gap" : "No common enclosed bulk gap";
                log << "interface_scan_skipped=" << reason << '\n';
                std::cout << reason << std::endl;
            }
            log.flush();
            compute_interface_bands(opt, upper, lower, path, top.omega0, scan_range, directory);
        }
        bulk.close();
        log << "status=complete\n";
    } catch (const std::exception& error) {
        log << "status=failed\nerror=" << error.what() << '\n';
        throw;
    }
}

std::vector<Disk> hexagonal_cell(const HexagonalBandOptions& opt) {
    const auto speeds = opt.speeds.value_or(opt.radii);
    return {{opt.radii[0], {1., std::sqrt(3.) / 3}, speeds[0]},
            {opt.radii[1], {.5, std::sqrt(3.) / 6}, speeds[1]}};
}

std::vector<Disk> six_disk_hexagon(const Lattice& lattice, double side, const HexagonPair& pair) {
    if (!std::isfinite(side) || side <= 0 || !std::isfinite(pair.radius) || pair.radius <= 0 ||
        !std::isfinite(pair.speed) || pair.speed <= 0)
        throw std::invalid_argument("Hexagon side lengths, disk radius and disk speed must be positive and finite");
    const auto& [a1, a2] = lattice;
    const Vector2d center = .5 * (a1 + a2);
    const std::array<Vector2d, 6> offsets{a1, a2, a2 - a1, -a1, -a2, a1 - a2};
    // The preset uses a unit triangular lattice. Check the nearest images of
    // each pair, including contacts between neighboring hexagons.
    Matrix2d basis;
    basis.col(0) = a1;
    basis.col(1) = a2;
    const Matrix2d inverse = basis.inverse();
    if (2 * pair.radius >= a1.norm())
        throw std::invalid_argument("A hexagon disk overlaps its periodic image");
    std::vector<Disk> disks;
    for (const auto& offset : offsets) {
        const Vector2d position = center + side * offset;
        for (const auto& disk : disks) {
            const Vector2d diff = inverse * (position - disk.c);
            const Vector2d nearest = diff.array() - diff.array().round();
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j)
                    if ((basis * (nearest - Vector2d(i, j))).norm() <= 2 * pair.radius)
                        throw std::invalid_argument("Hexagon disks touch or overlap in the periodic crystal");
        }
        disks.push_back({pair.radius, position, pair.speed});
    }
    return disks;
}

std::vector<Disk> hexagonal_bulk_cell(const HexagonalBandOptions& opt, const Lattice& lattice, bool lower) {
    auto disks = opt.hexagons ? six_disk_hexagon(lattice, opt.hexagons->side_lengths[lower ? 1 : 0], *opt.hexagons)
                              : hexagonal_cell(opt);
    if (lower) {
        if (!opt.hexagons && !opt.mirror) {
            std::swap(disks[0].r, disks[1].r);
            std::swap(disks[0].v_b, disks[1].v_b);
        }
        // Continue the lattice of cell centers across the seam.
        for (auto& d : disks) d.c = Vector2d(d.c.x() - .5, -d.c.y());
    }
    return disks;
}

void validate_bulk_reuse(const HexagonalBandOptions& opt) {
    if (opt.equivalent_bulk && opt.hexagons && opt.hexagons->side_lengths[0] != opt.hexagons->side_lengths[1])
        throw std::invalid_argument("--equivalent-bulk requires equal side lengths for --hexagons");
}

} // namespace

void run_interface_bands(Lattice lattice_up, const std::vector<Disk>& disks_up,
                         Lattice lattice_down, const std::vector<Disk>& disks_down,
                         const InterfaceBandOptions& opt, const std::filesystem::path& directory,
                         bool equivalent_bulk) {
    run_bands(opt, lattice_up, disks_up, lattice_down, disks_down, true, true, equivalent_bulk, directory, "", "");
}

void run_hexagonal_bands(const HexagonalBandOptions& opt, const std::filesystem::path& directory,
                         const std::string& command, const std::string& overrides) {
    const Lattice lattice{{1., 0.}, {.5, std::sqrt(3.) / 2}};
    validate_bulk_reuse(opt);
    const auto disks_up = hexagonal_bulk_cell(opt, lattice, false);
    const auto disks_down = hexagonal_bulk_cell(opt, lattice, true);
    run_bands(opt, lattice, disks_up, {lattice.a1, -lattice.a2}, disks_down, opt.projected || opt.interface,
              opt.interface, opt.equivalent_bulk, directory, command, overrides);
}

void run_high_symmetry_bands(const HexagonalBandOptions& opt, const std::filesystem::path& directory,
                             const std::string& command, const std::string& overrides) {
    const Lattice lattice{{1., 0.}, {.5, std::sqrt(3.) / 2}};
    const auto multipole = opt.multipole_reference ? &opt : nullptr;
    validate_bulk_reuse(opt);
    const bool explicit_side = opt.high_symmetry_upper || opt.high_symmetry_lower;
    const bool upper = opt.high_symmetry_upper || !explicit_side;
    const bool lower = opt.high_symmetry_lower || (!explicit_side && (opt.hexagons || opt.equivalent_bulk));
    const bool shared = upper && lower && opt.equivalent_bulk;
    const auto disks_up = upper ? hexagonal_bulk_cell(opt, lattice, false) : std::vector<Disk>{};
    const auto disks_down = lower ? hexagonal_bulk_cell(opt, lattice, true) : std::vector<Disk>{};
    if (shared) {
        const double ratio_up = disks_up.front().v_b / disks_up.front().r;
        const double ratio_down = disks_down.front().v_b / disks_down.front().r;
        if (std::abs(ratio_up - ratio_down) > 64 * std::numeric_limits<double>::epsilon() * std::max(ratio_up, ratio_down))
            throw std::invalid_argument("--equivalent-bulk requires matching reference v_b/r on both sides");
    }
    const bool split_runs = opt.hexagons || (upper && lower && !shared);
    const auto run_side = [&](const char* side, const std::vector<Disk>& disks) {
        const auto output = split_runs ? directory / side : directory;
        if (split_runs) std::cout << side << " high-symmetry run: " << output << std::endl;
        // +/-a2 generate the same infinite lattice. Use the common orientation
        // so the high-symmetry path visits the same Cartesian points on both sides.
        run_bands(opt, lattice, disks, lattice, disks, false, false, shared, output,
                  command, overrides, multipole, side);
    };
    if (upper) run_side("upper", disks_up);
    if (lower && !shared) run_side("lower", disks_down);
    if (shared) std::cout << "Lower bulk uses the equivalent upper spectrum." << std::endl;
}

} // namespace workflows
