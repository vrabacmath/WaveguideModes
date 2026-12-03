#pragma once

#include "workflows/periodic_interface_patch.h"

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

namespace workflows {

using Lattice = LatticeVectors;

struct InterfaceBandOptions {
    // 24 subdivisions of each period; the tangential path includes its endpoint.
    int nm = 12, k_points = 25, transverse_points = 24;
    int window_radius = 1, patch_radius = 6, colbrook = 2, fringe = 0;
    int points_per_disk = 24, multipole_order = 5, z_intervals = 40;
    double delta = .001, background_speed = 2.;
    std::optional<std::pair<double, double>> omega_range;
    double sigma_max = 1e-3; // Magenta residual cutoff. All resolved minima are plotted.
    bool refined = false;
};

// Both a1 vectors must be the common tangential period; each a2 points into its own side.
// The selected nm uses a common Neumann frequency (the same v_b/r on all disks).
// Set equivalent_bulk only if both projected bulk spectra agree at each tangential phase.
void run_interface_bands(Lattice lattice_up, const std::vector<Disk>& disks_up,
                         Lattice lattice_down, const std::vector<Disk>& disks_down,
                         const InterfaceBandOptions& options, const std::filesystem::path& directory,
                         bool equivalent_bulk = false);

struct HexagonPair {
    std::array<double, 2> side_lengths;
    double radius, speed;
};

struct HexagonalBandOptions : InterfaceBandOptions {
    bool projected = false, interface = false, equivalent_bulk = false, mirror = false;
    // Ordered by the two upper sites. --mirror carries their materials through the reflection.
    std::array<double, 2> radii{.05, .15};
    std::optional<std::array<double, 2>> speeds; // Default: v_b/r = 1 for both sites.
    std::optional<HexagonPair> hexagons;
    bool multipole_reference = false;
    bool high_symmetry_upper = false, high_symmetry_lower = false;
    int omega_points = 21;
    double omega_imag = 1e-8;
};

void run_hexagonal_bands(const HexagonalBandOptions& options,
                         const std::filesystem::path& directory,
                         const std::string& command, const std::string& overrides);

void run_high_symmetry_bands(const HexagonalBandOptions& options,
                             const std::filesystem::path& directory,
                             const std::string& command, const std::string& overrides);

} // namespace workflows
