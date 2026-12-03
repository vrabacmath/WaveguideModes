// Entry point: a small dispatcher over the two line-defect band workflows.
//
//   line-defect-M     Subwavelength line-defect band via the multipole operator M^eps
//                     (arXiv:2512.05370). Reliable for the subwavelength / monopole band.
//                     -> workflows::run_line_defect_bands_M (src/workflows/line_defect_bands.cpp)
//
//   defect-capacitance  Higher-frequency (dipole) line-defect band via the frequency-dependent
//                     capacitance matrix / exterior DtN map (arXiv:2605.27572), on a crystal
//                     supercell. -> workflows::run_defect_capacitance_bands
//                     (src/workflows/defect_capacitance_bands.cpp)
//
// Both write CSVs to the repository root; render them with `python src/plot.py`.
//
// Other experiments (SSH Fig 6.6 reproduction, Zak phase, full-wave cluster, Fabry-Perot finite
// chain, channel-projected M, Gamma-X-M bulk bands, ...) were removed from this dispatcher to keep
// it focused; they live in the git history -- see docs/archived_experiments.md for the map.

#include <iostream>
#include <string>
#include <string_view>

#include "workflows/line_defect_bands.h"
#include "workflows/defect_capacitance_bands.h"
#include "workflows/crystal_matrix_bands.h"
#include "workflows/patch_capacitance.h"
#include "workflows/bent_waveguide.h"
#include "workflows/bent_waveguide_field.h"
#include "workflows/bent_waveguide_exact.h"
#include "workflows/bent_waveguide_patch.h"
#include "workflows/colbrook_convergence.h"
#include "workflows/dirac_bands.h"
#include "workflows/hexagonal_band_run.h"
#include "workflows/periodic_interface_patch.h"
#include "workflows/interface_field.h"
#include "workflows/interface_spectrum.h"
#include "hex_crystal.h"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#include "Eigen/Dense"

#include <filesystem>
namespace fs = std::filesystem;


std::string make_run_id() {
    auto now = std::chrono::system_clock::now();
    auto tt  = std::chrono::system_clock::to_time_t(now);
    auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    std::ostringstream ss;
    ss << std::put_time(std::localtime(&tt), "%Y%m%d_%H%M%S")
       << "_" << std::setfill('0') << std::setw(3) << ms.count();
    return ss.str();
}

std::string ensure_dir(const std::string& dir) {
    fs::create_directories(dir);
    return dir;
}

std::string project_root_dir() {
#ifdef PROJECT_SOURCE_DIR
    return fs::path(PROJECT_SOURCE_DIR).lexically_normal().string();
#else
    return fs::current_path().lexically_normal().string();
#endif
}

std::string repo_data_dir(const std::string& dir_name) {
    const fs::path path = fs::path(project_root_dir()) / dir_name;
    return ensure_dir(path.string());
}

std::string repo_run_dir(const std::string& dir_name, const std::string& run_suffix) {
    const fs::path parent = repo_data_dir(dir_name);
    const std::string name = make_run_id() + "_" + run_suffix;
    // Atomically claim a fresh directory, even when runs start in the same millisecond.
    for (std::size_t attempt = 0; ; ++attempt) {
        const fs::path path = parent / (name + (attempt ? "_" + std::to_string(attempt) : ""));
        if (fs::create_directory(path)) return path.string();
    }
}

using namespace Eigen;

namespace {

std::vector<int> convergence_radii(const std::string& text) {
    std::vector<int> values;
    std::istringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        std::size_t used = 0;
        const int value = std::stoi(token, &used);
        if (used != token.size() || value < 1)
            throw std::invalid_argument("Radii must be positive comma-separated integers");
        values.push_back(value);
    }
    if (values.empty() || text.back() == ',')
        throw std::invalid_argument("Radius lists must not be empty or end with a comma");
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
}

int run_colbrook_convergence(int argc, char** argv) {
    // Add/change cases here. Material contrast keeps equal radii; size contrast keeps equal speeds.
    struct Case { const char* name; int nm; double defect_radius, v_bd, target; };
    const std::vector<Case> cases{
        {"material_dipole",     11, 0.35, 0.35 / 0.455, 1.75},
        {"material_quadrupole", 12, 0.35, 0.35 / 0.455, 5.47},
        {"size_dipole",         11, 0.455, 1.0, 3.60},
        {"size_quadrupole",     12, 0.455, 1.0, 5.64},
    };
    const std::string selection = argc > 2 ? argv[2] : "all";
    const auto Ns = convergence_radii(argc > 3 ? argv[3] : "8,12,16,20,30,40,50,60,70,80,90,100");
    const auto Ws = convergence_radii(argc > 4 ? argv[4] : "1,2,3,4,5,6");
    const int npd = argc > 5 ? std::stoi(argv[5]) : 32;
    const int intervals = argc > 6 ? std::stoi(argv[6]) : 100;
    const int passes = argc > 7 ? std::stoi(argv[7]) : 3;
    const double half_width = argc > 8 ? std::stod(argv[8]) : 0.2;
    const int multipole_order = argc > 9 ? std::stoi(argv[9]) : 10;
    if (argc > 10 || Ns.front() < Ws.back() || npd < 8 || multipole_order < 2 ||
        multipole_order > (npd - 2) / 2 || intervals < 4 || passes < 1 ||
        !std::isfinite(half_width) || half_width <= 0)
        throw std::invalid_argument("Require min(N) >= max(W), points_per_disk >= 8 and > 2*order+1, "
                                    "multipole_order >= 2, intervals >= 4, passes >= 1, half_width > 0");
    if (selection != "all" && std::none_of(cases.begin(), cases.end(),
                                          [&](const Case& c) { return selection == c.name; }))
        throw std::invalid_argument("Unknown case: use all, material_dipole, material_quadrupole, "
                                    "size_dipole, or size_quadrupole");

    const int fixed_N = Ns.back(), fixed_W = Ws.back();
    for (const auto& c : cases) {
        if (selection != "all" && selection != c.name) continue;
        const std::string filename = "colbrook_convergence_" + std::string(c.name) + ".csv";
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(filename);
        out.precision(std::numeric_limits<double>::max_digits10);
        out << "case,sweep,N,W,N_colbrook,fringe,nm,radius,defect_radius,v,v_b,v_bd,"
               "points_per_disk,multipole_order,target_z,search_lo,search_hi,intervals,passes,"
               "z_min,sigma_min,z_resolution,at_boundary\n";
        auto save = [&](const char* sweep, int N, int W, const workflows::ColbrookMinimum& result) {
            out << c.name << ',' << sweep << ',' << N << ',' << W << ',' << W << ",1,"
                << c.nm << ",0.35," << c.defect_radius << ",1,1," << c.v_bd << ','
                << npd << ',' << multipole_order << ',' << c.target << ','
                << c.target - half_width << ',' << c.target + half_width << ','
                << intervals << ',' << passes << ',' << result.z << ',' << result.sigma_min
                << ',' << result.z_resolution << ',' << result.at_boundary << '\n';
            out.flush(); // Preserve completed points during long window sweeps.
            std::cout << c.name << " sweep=" << sweep << " N=" << N << " W=" << W
                      << " z=" << result.z << " sigma_min=" << result.sigma_min
                      << " dz=" << result.z_resolution
                      << (result.at_boundary ? " [search boundary: widen interval]" : "") << std::endl;
        };

        // One set of local solves per W and case. The largest W also supplies the N sweep.
        for (int W : Ws) {
            std::cout << "Building " << c.name << " templates: W=" << W << std::endl;
            const auto patch = workflows::build_tessellated_patch(W, fixed_N, W, true,
                0.35, c.defect_radius, c.nm, 1, npd, 1.0, 1.0, c.v_bd, multipole_order, false);
            const auto result = workflows::find_colbrook_minimum(patch.bigC, patch.modes * W,
                c.target, half_width, intervals, passes);
            save("W", fixed_N, W, result);
            if (W == fixed_W) {
                for (int N : Ns) {
                    if (N == fixed_N) {
                        save("N", N, W, result); // Same point belongs to both sweeps.
                    } else {
                        const auto C = workflows::assemble_tessellated_columns(
                            patch.patch_colC, patch.row_offsets, N, W);
                        save("N", N, W, workflows::find_colbrook_minimum(C, patch.modes * W,
                            c.target, half_width, intervals, passes));
                    }
                }
            }
        }
        out.close();
        std::cout << "[wrote] " << filename << std::endl;
    }
    return 0;
}

void save_singular_vector(const std::string& filename, const VectorXcd& vector,
                          int radius, int nm, double z, double sigma) {
    const int modes = workflows::decode_nm(nm).m_ang == 0 ? 1 : 2;
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(filename);
    out.precision(std::numeric_limits<double>::max_digits10);
    out << "# z=" << z << ", sigma_min=" << sigma << '\n';
    out << "# nm=" << nm << ", n_rad=" << nm / 10 << ", m_ang=" << nm % 10 << '\n';
    out << "ell,basis,real,imag\n";
    for (int ell = -radius; ell <= radius; ++ell)
        for (int s = 0; s < modes; ++s) {
            const int row = (ell + radius) * modes + s;
            out << ell << ',' << s << ',' << vector(row).real() << ',' << vector(row).imag() << '\n';
        }
    out.close();
    std::cout << "[wrote] " << filename << " at z=" << z << ", sigma_min=" << sigma << '\n';
}

void save_interface_singular_vector(const std::string& filename, const VectorXcd& vector,
                                    const workflows::PeriodicInterfacePatch& p, double z, double sigma) {
    const auto layout = workflows::make_interface_layout(p);
    if (vector.size() != layout.cols)
        throw std::invalid_argument("Interface mode vector does not match its column layout");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(filename);
    out.precision(std::numeric_limits<double>::max_digits10);
    out << "# z=" << z << ", sigma_min=" << sigma << '\n';
    out << "# nm=" << p.nm << ", n_rad=" << p.nm / 10 << ", m_ang=" << p.m_ang
        << ", theta=" << p.theta << ", format_version=4, beta=" << p.beta << ", omega0=" << p.omega0 << '\n';
    out << "# Coordinates are those of C=-V_target H V_source/(2 omega0); "
           "multiply by source_speed when using unscaled G0 field bases.\n";
    out << "dof,cell_x,cell_y,template_id,origin_x,origin_y,disk,basis,source_speed,real,imag\n";
    const int R = p.window_radius + p.fringe;
    for (const auto& [cell, start] : layout.column_start) {
        const auto origin = workflows::interface_cell_origin(p, cell.first, cell.second);
        const auto& disks = cell.second < 0 ? p.disks_down : p.disks_up;
        const int t = std::clamp(R - cell.second, 0, 2 * R + 1);
        for (std::size_t a = 0; a < disks.size(); ++a) {
            for (int basis = 0; basis < p.modes; ++basis) {
                const Eigen::Index j = start + p.modes * a + basis;
                out << j << ',' << cell.first << ',' << cell.second << ',' << t << ','
                    << origin.x() << ',' << origin.y() << ',' << a << ',' << basis << ','
                    << disks[a].v_b << ',' << vector(j).real() << ',' << vector(j).imag() << '\n';
            }
        }
    }
    out.close();
    std::cout << "[wrote] " << filename << " at z=" << z << ", sigma_min=" << sigma << '\n';
}

// Reindex saved coefficients by physical labels, permitting a seed from another
// patch radius. Cropping/zero extension is only an initial guess, not a result.
VectorXcd load_interface_seed(const std::string& filename, const workflows::PeriodicInterfacePatch& p) {
    const auto layout = workflows::make_interface_layout(p);
    VectorXcd seed = VectorXcd::Zero(layout.cols);
    std::ifstream in(filename);
    if (!in) throw std::runtime_error("Cannot open interface seed: " + filename);
    std::string line;
    bool header = false;
    std::vector<bool> seen(layout.cols, false);
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        if (!header) {
            if (line != "dof,cell_x,cell_y,template_id,origin_x,origin_y,disk,basis,source_speed,real,imag")
                throw std::invalid_argument("Seed must be an interface_singular_vector CSV");
            header = true;
            continue;
        }
        std::istringstream row(line);
        std::vector<std::string> fields;
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        if (fields.size() != 11) throw std::invalid_argument("Malformed interface seed row");
        const int x = std::stoi(fields[1]), y = std::stoi(fields[2]);
        if (x != 0) throw std::invalid_argument("A periodic interface seed must contain only cell_x=0");
        const int disk = std::stoi(fields[6]), basis = std::stoi(fields[7]);
        const int count = y < 0 ? p.disks_down.size() : p.disks_up.size();
        if (disk < 0 || disk >= count || basis < 0 || basis >= p.modes)
            throw std::invalid_argument("Seed disk/basis labels do not match this interface");
        const auto found = layout.column_start.find({x, y});
        if (found == layout.column_start.end()) continue;
        const auto j = found->second + p.modes * disk + basis;
        if (seen[j]) throw std::invalid_argument("Duplicate physical DOF in interface seed");
        seen[j] = true;
        seed[j] = std::complex<double>(std::stod(fields[9]), std::stod(fields[10]));
    }
    if (!header || !seed.allFinite() || seed.norm() == 0)
        throw std::invalid_argument("Interface seed has no finite nonzero coefficients on this patch");
    return seed.normalized();
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " <mode> [options]\n\n"
        << "Wave speeds (trailing optional args, default 1.0 except hexagonal-dirac v_b=0.1):\n"
        << "  v = background medium, v_b = crystal resonator interior, v_bd = defect interior.\n\n"
        << "Interface options: --alpha <alpha_x> <alpha_y>, theta=a1.dot(alpha), u(r+a1)=exp(i*theta)u(r).\n\n"
        << "Modes:\n"
        << "  line-defect-M        Subwavelength line-defect band via the multipole operator M^eps.\n"
        << "                       Optional: <num_alpha> [n_gauss] [v] [v_b] [v_bd]\n"
        << "  Mode selectors: nm=10*n+m (n>=1, m=0..9): 10 monopole, 11 dipole,\n"
        << "                  12 quadrupole, 15 decapole, 21 second radial dipole.\n"
        << "  Tabulated codes: 10..15, 20..25, 30..32. max_nm scans one radial branch: 12 => 10,11,12; 21 => 20,21.\n"
        << "  defect-capacitance   Higher-frequency line-defect bands (fixed radial n, angular m = 0..max_nm%10) via the\n"
        << "                       frequency-dependent capacitance matrix + exact transmission\n"
        << "                       solve. Optional: <max_nm> <n_rows> <points_per_disk>\n"
        << "                       <num_alpha> [alpha_lo_frac] [alpha_hi_frac] [v] [v_b] [v_bd]\n"
        << "  projected-bulk       Projected bulk spectrum over alpha_y for the line-defect\n"
        << "                       diagrams. Optional: <num_alpha_x> <n_omega> <n_alpha_y>\n"
        << "                       [omega_lo] [omega_hi] [delta] [omega_imag] [v] [v_b]\n"
        << "  line-defect-neumann  Higher-freq line-defect bands from M^eps, searched around the\n"
        << "                       defect Neumann resonances (compare to defect-capacitance).\n"
        << "                       Optional: <max_nm> <num_alpha> <n_multipole> <window_factor>\n"
        << "                       [v] [v_b] [v_bd]\n"
        << "  crystal-matrix-bands Bulk M-Gamma-X-M bands from CrystalA and multipoleA.\n"
        << "                       Optional: <points_per_segment> <n_omega> <points_per_disk> <n_multipole>\n"
        << "                       [v] [v_b]\n"
        << "  hexagonal-lattice   Full multipole bands and leading capacitance bands.\n"
        << "                       Optional: [n_omega] [n_path] [n_alpha] [r1] [r2]\n"
        << "                       [omega_lo] [omega_hi] [delta] [v] [v_b] [scan_dirac_candidates=1]\n"
        << "                       [v_b2] [capacitance_reference_disk=0]\n"
        << "                       Default disks: (r,v_b)=(0.09,0.09),(0.11,0.11).\n"
        << "                       Supplying v_b sets both speeds; v_b2 overrides disk 1.\n"
        << "                       Set scan_dirac_candidates=0 to skip additional local Dirac scans.\n"
        << "                       For projected bulk and interface minima: --interface [--nm 12] [--sigma-max 1e-5].\n"
        << "                       --refined adds adaptive phase sampling of interface branches.\n"
        << "                       --mirror reflects the upper cell with each disk's radius and speed.\n"
        << "                       Add --equivalent-bulk when both projected bulk spectra coincide.\n"
        << "  high-symmetry-bands M-Gamma-K-M capacitance bands for one --nm (default 12).\n"
        << "                       Add --multipole for a reference with optional --omega-points,\n"
        << "                       --omega-range LO HI, --omega-imag, and --multipole-order.\n"
        << "                       Geometry and sampling: --radii RA RB, --speeds VA VB,\n"
        << "                       --background-speed, --delta, --k-points, --points-per-disk.\n"
        << "                       Select --upper, --lower, or --both. Default: upper for\n"
        << "                       two disks, both for six. --equivalent-bulk reuses one spectrum.\n"
        << "                       Both band commands accept six-disk cells with\n"
        << "                       --hexagons S1 S2 --radius R0 --speed V0.\n"
        << "                       S1 is upper and S2 is lower; lengths use the lattice period.\n"
        << "                       High-symmetry results go into upper/ and lower/.\n"
        << "  hexagonal-dirac     Direct local scan near K; defaults target omega=2.546138.\n"
        << "                       Optional: [n_omega=121] [n_alpha=21] [omega_lo=2.546132]\n"
        << "                       [omega_hi=2.546144] [omega_imag=1e-8] [radius=0.15]\n"
        << "                       [alpha_x=4pi/3] [alpha_y=0] [r1=0.12] [r2=0.12]\n"
        << "                       [delta=0.001] [v=1] [v_b=0.1] [v_b2=v_b]\n"
        << "  patch-capacitance    Real-space capacitance matrix of a finite, CENTERED patch of the\n"
        << "                       line defect (no Floquet). Optional: <n_defect> <n_clad>\n"
        << "                       <points_per_disk> <nm> <fringe> [v] [v_b] [v_bd]\n"
        << "  bent-waveguide       Real-space capacitance couplings of an L-shaped (90 deg bent)\n"
        << "                       defect chain in a finite patch. Optional: <n_defect> <n_clad>\n"
        << "                       <fringe> <points_per_disk> <nm> [v] [v_b] [v_bd]\n"
        << "  bent-waveguide-field Field u(r) of one eigenmode of that patch, reconstructed from\n"
        << "                       the capacitance eigenvector. Optional: <n_defect> <n_clad>\n"
        << "                       <fringe> <points_per_disk> <nm> <mode_index> <grid_points>\n"
        << "                       [v] [v_b] [v_bd]\n"
        << "                       mode_index < 0 picks the most corner-localized mode.\n"
        << "  tessellated-waveguide-field Save local central-source basis fields for each window.\n"
        << "                       Optional: [window_radius=2] [patch_radius=8] [colbrook=2]\n"
        << "                       [fringe=1] [points_per_disk=32] [nm=11] [grid_points=101]\n"
        << "                       [bent=1] [v=1] [v_b=1] [v_bd=1]\n"
        << "  bent-waveguide-exact Exact resonances omega* of that patch: Muller's method on the\n"
        << "                       full transmission operator A(omega), seeded by the capacitance\n"
        << "                       predictions; draws the null-vector field. Optional: <n_defect>\n"
        << "                       <n_clad> <fringe> <points_per_disk> <nm> <mode_index>\n"
        << "                       <grid_points> <delta> <seed_re> <seed_im> [v] [v_b] [v_bd]\n"
        << "  colbrook-tests      Tessellated bent-guide singular-value scans; radius increases by 2.\n"
        << "  colbrook-field      Scan, save the minimum right singular vector at each radius,\n"
        << "                       and export cached field bases for the last radius.\n"
        << "                       Both accept: [window_radius=4] [colbrook=4] [min_radius=12]\n"
        << "                       [max_radius=20] [num_intervals=15000] [points_per_disk=32]\n"
        << "                       [nm=12] [z_min=0] [z_max=auto] [radius=0.35] [defect_radius=0.35]\n"
        << "                       [v=1] [v_b=1] [v_bd=0.35/0.455] [grid_points=101] [fringe=1]\n"
        << "  interface-modes     Two-material transverse strip scan; radius increases by 2.\n"
        << "                       [window_radius=2] [colbrook=2] [min_radius=max(window_radius,2)]\n"
        << "                       [max_radius=10] [num_intervals=100] [points_per_disk=50]\n"
        << "                       [nm=11] [z_min=0] [z_max=10; 0 selects auto] [omega0=neumann_zero(nm)]\n"
        << "                       [Nmultipole=auto from largest exterior k*r]\n"
        << "                       [v=2] [grid_points=64] [fringe=0] [export_best_vector=0]\n"
        << "                       [--alpha alpha_x alpha_y] [--solver sparse|dense] [--no-refine] [--seed vector.csv] [--verify]\n"
        << "  interface-field     Same arguments; always save mode vectors, then export local field\n"
        << "                       bases over one a1 period (grid_points >= 16 sets normal resolution).\n"
        << "  colbrook-convergence Track a local minimum for all four size/material mode cases.\n"
        << "                       Optional: [case=all] [N_list=8,12,16,20,30,40] [W_list=1,2,3,4,5,6]\n"
        << "                       [points_per_disk=32] [intervals=100] [passes=3] [half_width=0.2]\n"
        << "                       [multipole_order=10]. N_colbrook=W, fringe=1.\n"
        << "                       Cases: material_dipole, material_quadrupole, size_dipole, size_quadrupole.\n"
        << "  help, -h, --help     Show this message.\n";
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string mode = (argc > 1) ? argv[1] : "help";

    if (mode == "colbrook-convergence") {
        try {
            return run_colbrook_convergence(argc, argv);
        } catch (const std::exception& error) {
            std::cerr << "colbrook-convergence: " << error.what() << '\n';
            return 1;
        }
    }

    // reference method
    if (mode == "line-defect-neumann") {
        // Optional argv: max_nm [num_alpha] [n_multipole] [window_factor] [v] [v_b] [v_bd].
        // Same geometry as defect-capacitance.
        const int max_nm     = (argc > 2) ? std::stoi(argv[2]) : 12;
        const int num_alpha = (argc > 3) ? std::stoi(argv[3]) : 31;
        const int n_mult    = (argc > 4) ? std::stoi(argv[4]) : 0;   // 0 = auto
        const double window = (argc > 5) ? std::stod(argv[5]) : 20.0;
        const double v    = (argc > 6) ? std::stod(argv[6]) : 1.0;
        const double v_b  = (argc > 7) ? std::stod(argv[7]) : 1.0;
        const double v_bd = (argc > 8) ? std::stod(argv[8]) : 1.0;//0.35 / 0.455; //1.0;
        workflows::run_line_defect_bands_neumann(0.35, 0.455, 0.001, max_nm, window, num_alpha, 20,
                                                 n_mult, 0.5, 3.6, v, v_b, v_bd);
        // workflows::run_line_defect_bands_neumann(0.35, 0.35, 0.001, max_nm, window, num_alpha, 20,
        //                                          n_mult, 0.5, 3.6, v, v_b, v_bd);
        return 0;
    }

    // capacitance matrix with the supercell method for a line defect
    if (mode == "defect-capacitance") {
        // Optional argv: max_nm [n_rows] [points_per_disk] [num_alpha] [alpha_lo] [alpha_hi]
        //                [v] [v_b] [v_bd].
        const int max_nm  = (argc > 2) ? std::stoi(argv[2]) : 12;
        const int n_rows = (argc > 3) ? std::stoi(argv[3]) : 4;
        const int npd    = (argc > 4) ? std::stoi(argv[4]) : 64;
        const int nal    = (argc > 5) ? std::stoi(argv[5]) : 61;
        const double alo = (argc > 6) ? std::stod(argv[6]) : 0.0;
        const double ahi = (argc > 7) ? std::stod(argv[7]) : 1.0;
        const double v    = (argc > 8) ? std::stod(argv[8]) : 1.0;
        const double v_b  = (argc > 9) ? std::stod(argv[9]) : 1.0;
        const double v_bd = (argc > 10) ? std::stod(argv[10]) : 1.0;//0.35 / 0.455; //1.0;
        workflows::run_defect_capacitance_bands(0.35, 0.455, 0.001, max_nm, n_rows, npd, nal,
                                                alo, ahi, v, v_b, v_bd);
        // workflows::run_defect_capacitance_bands(0.35, 0.35, 0.001, max_nm, n_rows, npd, nal,
        //                                         alo, ahi, v, v_b, v_bd);
        return 0;
    }

    // projected bulk bands for the unperturbed crystal
    if (mode == "projected-bulk") {
        // Optional argv: num_alpha_x [n_omega] [n_alpha_y] [omega_lo] [omega_hi] [delta]
        //                [omega_imag] [v] [v_b].
        const int nax      = (argc > 2) ? std::stoi(argv[2]) : 31;
        const int n_omega  = (argc > 3) ? std::stoi(argv[3]) : 500;
        const int nay      = (argc > 4) ? std::stoi(argv[4]) : 13;
        const double wlo   = (argc > 5) ? std::stod(argv[5]) : 0.0;
        const double whi   = (argc > 6) ? std::stod(argv[6]) : 8.0;
        const double delta = (argc > 7) ? std::stod(argv[7]) : 0.001;
        const double oimag = (argc > 8) ? std::stod(argv[8]) : 1e-4;
        const double v     = (argc > 9) ? std::stod(argv[9]) : 1.0;
        const double v_b   = (argc > 10) ? std::stod(argv[10]) : 1.0;
        workflows::run_projected_bulk_bands(0.35, delta, 7, nax, nay, wlo, whi, n_omega, oimag,
                                            v, v_b);
        return 0;
    }

    // comparison of the multipole method and the standard singular value search for an unperturbed crystal
    // the results are expected to be very similar, but much faster for the multipole method
    if (mode == "crystal-matrix-bands" || mode == "m-gamma-x-m") {
        // Optional argv: points_per_segment [n_omega] [points_per_disk] [n_multipole] [v] [v_b].
        const int points_per_segment = (argc > 2) ? std::stoi(argv[2]) : 13;
        const int n_omega            = (argc > 3) ? std::stoi(argv[3]) : 140;
        const int points_per_disk    = (argc > 4) ? std::stoi(argv[4]) : 12;
        const int n_multipole        = (argc > 5) ? std::stoi(argv[5]) : 8;
        const double v               = (argc > 6) ? std::stod(argv[6]) : 1.0;
        const double v_b             = (argc > 7) ? std::stod(argv[7]) : 1.0;
        workflows::run_crystal_matrix_bands(0.35, 0.001, points_per_disk, n_multipole,
                                            points_per_segment, 0.001, 7.5, n_omega, 1.0e-3,
                                            v, v_b);
        return 0;
    }

    // finite patch capacitance method for a line defect
    if (mode == "patch-capacitance") {
        // Optional argv: n_defect [n_clad] [points_per_disk] [nm] [fringe] [v] [v_b] [v_bd].
        const int n_defect = (argc > 2) ? std::stoi(argv[2]) : 5;
        const int n_clad   = (argc > 3) ? std::stoi(argv[3]) : 4;
        const int npd      = (argc > 4) ? std::stoi(argv[4]) : 64;
        const int nm    = (argc > 5) ? std::stoi(argv[5]) : 11;
        const int fringe   = (argc > 6) ? std::stoi(argv[6]) : 1;
        const double v    = (argc > 7) ? std::stod(argv[7]) : 1.0;
        const double v_b  = (argc > 8) ? std::stod(argv[8]) : 1.0;
        const double v_bd = (argc > 9) ? std::stod(argv[9]) : 1.0;//0.35 / 0.455; //1.0;
        workflows::run_patch_capacitance(0.35, 0.455, 0.001, nm, n_defect, n_clad, fringe, npd,
                                         v, v_b, v_bd);
        // workflows::run_patch_capacitance(0.35, 0.35, 0.001, nm, n_defect, n_clad, fringe, npd,
        //                                  v, v_b, v_bd);
        return 0;
    }

    // finite patch capacitance method for a bent waveguide (L-shaped) defect
    if (mode == "bent-waveguide") {
        // Optional argv: n_defect [n_clad] [fringe] [points_per_disk] [nm] [v] [v_b] [v_bd].
        const int n_defect = (argc > 2) ? std::stoi(argv[2]) : 3;
        const int n_clad   = (argc > 3) ? std::stoi(argv[3]) : 3;
        const int fringe   = (argc > 4) ? std::stoi(argv[4]) : 1;
        const int npd      = (argc > 5) ? std::stoi(argv[5]) : 64;
        const int nm    = (argc > 6) ? std::stoi(argv[6]) : 11;
        const double v    = (argc > 7) ? std::stod(argv[7]) : 1.0;
        const double v_b  = (argc > 8) ? std::stod(argv[8]) : 1.0;
        const double v_bd = (argc > 9) ? std::stod(argv[9]) : 1.0;//0.35 / 0.455; //1.0;
        workflows::run_bent_waveguide(0.35, 0.455, 0.001, nm, n_defect, n_clad, fringe, npd,
                                      v, v_b, v_bd);
        // workflows::run_bent_waveguide(0.35, 0.35, 0.001, nm, n_defect, n_clad, fringe, npd,
        //                               v, v_b, v_bd);
        return 0;
    }

    // same as bent-waveguide (reuses the code), but reconstructs a chosen approximate localized eigenmode
    if (mode == "bent-waveguide-field") {
        // Optional argv: n_defect [n_clad] [fringe] [points_per_disk] [nm] [mode_index]
        //                [grid_points] [v] [v_b] [v_bd].
        const int n_defect = (argc > 2) ? std::stoi(argv[2]) : 3;
        const int n_clad   = (argc > 3) ? std::stoi(argv[3]) : 3;
        const int fringe   = (argc > 4) ? std::stoi(argv[4]) : 1;
        const int npd      = (argc > 5) ? std::stoi(argv[5]) : 64;
        const int nm    = (argc > 6) ? std::stoi(argv[6]) : 11;
        // pick the most corner-localized mode (index < 0) or a specific mode (index >= 0)
        const int mode_idx = (argc > 7) ? std::stoi(argv[7]) : -1;
        const int ngrid    = (argc > 8) ? std::stoi(argv[8]) : 300;
        const double v    = (argc > 9) ? std::stod(argv[9]) : 1.0;
        const double v_b  = (argc > 10) ? std::stod(argv[10]) : 1.0;
        const double v_bd = (argc > 11) ? std::stod(argv[11]) : 1.0;//0.35 / 0.455; //1.0;
        workflows::run_bent_waveguide_field(0.35, 0.455, 0.001, nm, n_defect, n_clad, fringe,
                                            npd, mode_idx, ngrid, v, v_b, v_bd);
        // workflows::run_bent_waveguide_field(0.35, 0.35, 0.001, nm, n_defect, n_clad, fringe,
        //                                     npd, mode_idx, ngrid, v, v_b, v_bd);
        return 0;
    }


    if (mode == "tessellated-waveguide-field") {
        const int window_radius = (argc > 2) ? std::stoi(argv[2]) : 2;
        const int patch_radius = (argc > 3) ? std::stoi(argv[3]) : 8;
        const int colbrook = (argc > 4) ? std::stoi(argv[4]) : 2;
        const int fringe = (argc > 5) ? std::stoi(argv[5]) : 1;
        const int npd = (argc > 6) ? std::stoi(argv[6]) : 32;
        const int nm = (argc > 7) ? std::stoi(argv[7]) : 11;
        const int grid_points = (argc > 8) ? std::stoi(argv[8]) : 101;
        const bool bent = (argc > 9) ? std::stoi(argv[9]) != 0 : true;
        const double v = (argc > 10) ? std::stod(argv[10]) : 1.0;
        const double v_b = (argc > 11) ? std::stod(argv[11]) : 1.0;
        const double v_bd = (argc > 12) ? std::stod(argv[12]) : 0.35 / 0.455;
        const auto patch = workflows::build_tessellated_patch(window_radius, patch_radius,
            colbrook, bent, 0.35, 0.35, nm, fringe, npd, v, v_b, v_bd);
        workflows::run_tessellated_waveguide_field(patch, grid_points);
        return 0;
    }

    if (mode == "bent-waveguide-exact") {
        // Optional argv: n_defect [n_clad] [fringe] [points_per_disk] [nm] [mode_index]
        //                [grid_points] [delta] [seed_re] [seed_im] [v] [v_b] [v_bd].
        const int n_defect  = (argc > 2) ? std::stoi(argv[2]) : 3;
        const int n_clad    = (argc > 3) ? std::stoi(argv[3]) : 3;
        const int fringe    = (argc > 4) ? std::stoi(argv[4]) : 1;
        const int npd       = (argc > 5) ? std::stoi(argv[5]) : 64;
        const int nm     = (argc > 6) ? std::stoi(argv[6]) : 11;
        const int mode_idx  = (argc > 7) ? std::stoi(argv[7]) : -1;
        const int ngrid     = (argc > 8) ? std::stoi(argv[8]) : 200;
        const double delta  = (argc > 9) ? std::stod(argv[9]) : 0.001;
        const double sre    = (argc > 10) ? std::stod(argv[10]) : -1.0;
        const double sim    = (argc > 11) ? std::stod(argv[11]) : 0.0;
        const double v      = (argc > 12) ? std::stod(argv[12]) : 1.0;
        const double v_b    = (argc > 13) ? std::stod(argv[13]) : 1.0;
        const double v_bd   = (argc > 14) ? std::stod(argv[14]) : 0.35 / 0.455; //1.0;
        // workflows::run_bent_waveguide_exact(0.35, 0.455, delta, nm, n_defect, n_clad, fringe,
        //                                     npd, mode_idx, ngrid, sre, sim, v, v_b, v_bd);
        workflows::run_bent_waveguide_exact(0.35, 0.35, delta, nm, n_defect, n_clad, fringe,
                                            npd, mode_idx, ngrid, sre, sim, v, v_b, v_bd);
        return 0;
    }

    // Direct local scan: avoid the heuristic candidate search when the center is known.
    if (mode == "hexagonal-dirac") {
        const int n_omega = (argc > 2) ? std::stoi(argv[2]) : 121;
        const int n_alpha = (argc > 3) ? std::stoi(argv[3]) : 21;
        const double omega_lo = (argc > 4) ? std::stod(argv[4]) : 2.546132;
        const double omega_hi = (argc > 5) ? std::stod(argv[5]) : 2.546144;
        const double omega_imag = (argc > 6) ? std::stod(argv[6]) : 1e-8;
        const double radius = (argc > 7) ? std::stod(argv[7]) : 0.15;
        const double alpha_x = (argc > 8) ? std::stod(argv[8]) : 4 * M_PI / 3;
        const double alpha_y = (argc > 9) ? std::stod(argv[9]) : 0.0;
        const double r1 = (argc > 10) ? std::stod(argv[10]) : 0.12;
        const double r2 = (argc > 11) ? std::stod(argv[11]) : 0.12;
        const double delta = (argc > 12) ? std::stod(argv[12]) : 0.001;
        const double v = (argc > 13) ? std::stod(argv[13]) : 1.0;
        const double v_b = (argc > 14) ? std::stod(argv[14]) : 0.1;
        const double v_b2 = (argc > 15) ? std::stod(argv[15]) : v_b;
        const std::vector<Disk> disks{
            {r1, Vector2d(0.5, std::sqrt(3.0) / 6), v_b},
            {r2, Vector2d(1.0, std::sqrt(3.0) / 3), v_b2}
        };
        Crystal crystal(disks, delta, Vector2d(1, 0), Vector2d(0.5, std::sqrt(3.0) / 2), 36, v);
        crystal.compute_local_bands(omega_lo, omega_hi, n_omega, omega_imag,
                                    "multipoleA_dirac_local.csv", Vector2d(alpha_x, alpha_y),
                                    radius, n_alpha);
        return 0;
    }

    const bool high_symmetry = mode == "high-symmetry-bands";
    if (high_symmetry || (mode == "hexagonal-lattice" && argc > 2 &&
        (std::string_view(argv[2]).starts_with("--") || std::string_view(argv[2]) == "-h"))) {
        try {
            workflows::HexagonalBandOptions opt;
            if (high_symmetry) opt.multipole_order = 0;
            std::optional<std::array<double, 2>> side_lengths;
            std::optional<double> hexagon_radius, hexagon_speed;
            bool two_disk_options = false;
            std::ostringstream command, overrides;
            for (int i = 0; i < argc; ++i) command << (i ? " " : "") << std::quoted(argv[i]);
            auto argument = [&](int& i, const std::string& flag) {
                if (++i >= argc || std::string_view(argv[i]).starts_with("--"))
                    throw std::invalid_argument("Missing value for " + flag);
                const std::string value = argv[i];
                overrides << ' ' << std::quoted(value);
                return value;
            };
            for (int i = 2; i < argc; ++i) {
                const std::string flag = argv[i];
                if (i > 2) overrides << ' ';
                overrides << flag;
                const auto number = [&](auto convert) {
                    const auto value = argument(i, flag);
                    std::size_t used = 0;
                    const auto parsed = convert(value, &used);
                    if (used != value.size()) throw std::invalid_argument("Invalid value for " + flag + ": " + value);
                    return parsed;
                };
                const auto integer = [&]() { return number([](const auto& s, auto* pos) { return std::stoi(s, pos); }); };
                const auto real = [&]() { return number([](const auto& s, auto* pos) { return std::stod(s, pos); }); };
                if (flag == "--interface") opt.interface = true;
                else if (flag == "--refined") opt.refined = opt.interface = true;
                else if (flag == "--mirror") opt.mirror = true;
                else if (flag == "--equivalent-bulk") opt.equivalent_bulk = true;
                else if (flag == "--sigma-max") opt.sigma_max = real();
                else if (flag == "--projected") opt.projected = true;
                else if (flag == "--nm") opt.nm = integer();
                else if (flag == "--k-points") opt.k_points = integer();
                else if (flag == "--transverse-points") opt.transverse_points = integer();
                else if (flag == "--points-per-disk") opt.points_per_disk = integer();
                else if (flag == "--window-radius") opt.window_radius = integer();
                else if (flag == "--patch-radius") opt.patch_radius = integer();
                else if (flag == "--colbrook") opt.colbrook = integer();
                else if (flag == "--fringe") opt.fringe = integer();
                else if (flag == "--multipole-order") opt.multipole_order = integer();
                else if (flag == "--z-intervals") opt.z_intervals = integer();
                else if (flag == "--delta") opt.delta = real();
                else if (flag == "--background-speed") opt.background_speed = real();
                else if (flag == "--radii") {
                    opt.radii = std::array{real(), real()};
                    two_disk_options = true;
                } else if (flag == "--speeds") {
                    opt.speeds = std::array{real(), real()};
                    two_disk_options = true;
                }
                else if (flag == "--hexagons") side_lengths = std::array{real(), real()};
                else if (flag == "--radius") hexagon_radius = real();
                else if (flag == "--speed") hexagon_speed = real();
                else if (flag == "--omega-range") opt.omega_range = std::pair{real(), real()};
                else if (high_symmetry && flag == "--multipole") opt.multipole_reference = true;
                else if (high_symmetry && flag == "--omega-points") opt.omega_points = integer();
                else if (high_symmetry && flag == "--omega-imag") opt.omega_imag = real();
                else if (high_symmetry && flag == "--upper") opt.high_symmetry_upper = true;
                else if (high_symmetry && flag == "--lower") opt.high_symmetry_lower = true;
                else if (high_symmetry && flag == "--both") opt.high_symmetry_upper = opt.high_symmetry_lower = true;
                else if (flag == "--help" || flag == "-h") { print_usage(argv[0]); return 0; }
                else throw std::invalid_argument("Unknown band option: " + flag + "; use " + mode + " --help");
            }
            if (side_lengths || hexagon_radius || hexagon_speed) {
                if (!side_lengths || !hexagon_radius || !hexagon_speed)
                    throw std::invalid_argument("Use --hexagons S1 S2 --radius R0 --speed V0 together");
                if (two_disk_options)
                    throw std::invalid_argument("--radii and --speeds apply to the two-disk cell");
                opt.hexagons = workflows::HexagonPair{*side_lengths, *hexagon_radius, *hexagon_speed};
            }
            if (high_symmetry && (opt.interface || opt.projected))
                throw std::invalid_argument("Projected and interface options apply to hexagonal-lattice");
            if (high_symmetry && opt.omega_range && !opt.multipole_reference)
                throw std::invalid_argument("--omega-range requires --multipole for high-symmetry-bands");
            if (!high_symmetry && opt.omega_range && !opt.interface)
                throw std::invalid_argument("--omega-range applies to the interface scan; add --interface");
            const auto directory = repo_run_dir("run_data_directory", high_symmetry ? "high_symmetry_bands" : "hexagonal_lattice");
            std::cout << "Run directory: " << directory << std::endl;
            if (high_symmetry) workflows::run_high_symmetry_bands(opt, directory, command.str(), overrides.str());
            else workflows::run_hexagonal_bands(opt, directory, command.str(), overrides.str());
            return 0;
        } catch (const std::exception& error) {
            std::cerr << mode << ": " << error.what() << '\n';
            return 1;
        }
    }

    // brand new experiment: hexagonal lattice of circular disks, compute the high-symmetry bands, the python file is now plotting this
    if (mode == "hexagonal-lattice") {
        using namespace workflows;
        const int n_omega = (argc > 2) ? std::stoi(argv[2]) : 20;
        const int n_path = (argc > 3) ? std::stoi(argv[3]) : 20;
        const int n_alpha = (argc > 4) ? std::stoi(argv[4]) : 20;
        const double r1 = (argc > 5) ? std::stod(argv[5]) : 0.1;
        const double r2 = (argc > 6) ? std::stod(argv[6]) : 0.1;
        const double omega_lo = (argc > 7) ? std::stod(argv[7]) : 0.0;
        const double omega_hi = (argc > 8) ? std::stod(argv[8]) : 5.0;
        const double delta = (argc > 9) ? std::stod(argv[9]) : 0.001;
        const double v = (argc > 10) ? std::stod(argv[10]) : 1.45;
        const double v_b = (argc > 11) ? std::stod(argv[11]) : 0.1;
        // A supplied legacy v_b sets both disks unless v_b2 is supplied as well.
        const double v_b2 = (argc > 12) ? std::stod(argv[12]) : (argc > 11 ? v_b : 0.1);
        const int reference_disk = (argc > 13) ? std::stoi(argv[13]) : 0;
        const bool scan_dirac_candidates = (argc > 14) ? std::stoi(argv[14]) != 0 : true;
        std::cout << "Computing high-symmetry bands for a hexagonal lattice of circular disks with parameters:\n"
                  << "  omega in [" << omega_lo << "," << omega_hi << "], " << n_omega << " omega samples, delta = " << delta
                  << ", v = " << v << "\n";
        const std::vector<Disk> disks{
            {r2, Vector2d(1.0, std::sqrt(3.0) / 3), v_b2},
            {r1, Vector2d(0.5, std::sqrt(3.0) / 6), v_b}
        };
        const Vector2d a1(1.0, 0.0), a2(0.5, std::sqrt(3.0) / 2);
        double rad = 1. / 3.;
        // const std::vector<Disk> disks{
        //     {0.05, (0.5 + rad) * a1 + 0.5 * a2, 0.05},
        //     {0.05, (0.5 - rad) * a1 + 0.5 * a2, 0.05},
        //     {0.05, 0.5 * a1 + (0.5 + rad) * a2, 0.05},
        //     {0.05, 0.5 * a1 + (0.5 - rad) * a2, 0.05},
        //     {0.05, (0.5 - rad) * a1 + (0.5 + rad) * a2, 0.05},
        //     {0.05, (0.5 + rad) * a1 + (0.5 - rad) * a2, 0.05}
        // };
        Crystal crystal(disks, delta, a1, a2, 36, v);
        for (std::size_t i = 0; i < disks.size(); ++i)
            std::cout << "  disk " << i << ": r=" << disks[i].r << ", v_b=" << disks[i].v_b
                      << ", center=(" << disks[i].c.transpose() << ")\n";

        std::vector<std::pair<int, std::pair<double, double>>> modes;
        // modes.emplace_back(10, std::make_pair(3.8295, 3.8320));
        // modes.emplace_back(11, std::make_pair(1.84175, 1.84210));
        // modes.emplace_back(12, std::make_pair(3.0553, 3.0554));
        // modes.emplace_back(13, std::make_pair(4.20261, 4.20264));
        // modes.emplace_back(14, std::make_pair(5.3192630, 5.3192658));
        // modes.emplace_back(15, std::make_pair(6.41757945, 6.417581));
//         Min and max values for nm=20: 7.0025870129, 7.0184520694
// Min and max values for nm=21: 5.3314804271, 5.3318052678
// Min and max values for nm=22: 6.7059169855, 6.7076572137
// Min and max values for nm=23: 8.0156439745, 8.0156490221
// Min and max values for nm=24: 9.2828869297, 9.2829094254
// Min and max values for nm=25: 10.5204574250, 10.5204574920
        // modes.emplace_back(20, std::make_pair(7.0025870129, 7.0184520694));
        // modes.emplace_back(21, std::make_pair(5.3314804271, 5.3318052678));
        // modes.emplace_back(22, std::make_pair(6.7059169855, 6.7076572137));
        // modes.emplace_back(23, std::make_pair(8.0156439745, 8.0156490221));
        // modes.emplace_back(24, std::make_pair(9.2828869297, 9.2829094254));
        // modes.emplace_back(25, std::make_pair(10.5204574250, 10.5204574920));


        // for (const auto& [mode_index, range] : modes) {
        //     std::cout << "Scanning mode " << mode_index << " in range [" << range.first << ", " << range.second << "]\n";
        //     crystal.compute_high_symmetry_bands(range.first, range.second, n_omega, 0., mode_index, (range.second - range.first)*0.5, n_path, false, scan_dirac_candidates);
        // }
        // crystal.compute_high_symmetry_bands(omega_lo, omega_hi, n_omega, 0., 0,
        //                                     (omega_hi - omega_lo) * 0.5, n_path, false, scan_dirac_candidates);
        const LatticeVectors up{Vector2d(1.0, 0.0), Vector2d(0.5, std::sqrt(3.0) / 2)};
        const LatticeVectors down{Vector2d(1.0, 0.0), Vector2d(-0.5, -std::sqrt(3.0) / 2)};

        double ra = 0.09, rb = 0.11;

        const std::vector<Disk> disks_up{
            {ra, Vector2d(1.0, std::sqrt(3.0) / 3), ra},
            {rb, Vector2d(0.5, std::sqrt(3.0) / 6), rb}
        };
         std::vector<Disk> disks_down{
            {ra, Vector2d(1.0, std::sqrt(3.0) / 3), ra},
            {rb, Vector2d(0.5, std::sqrt(3.0) / 6), rb}
        };
        for (auto& d : disks_down) {
                d.c.y() = -d.c.y();
                d.c.x()-= down.a1.x() + down.a2.x();
            }

        const std::string out_dir = repo_run_dir("run_data_directory", "hexagonal_lattice");
        std::cout << "Run directory: " << out_dir << std::endl;
        // workflows::capacitance_dirac_bands(crystal, reference_disk, 10, n_alpha, false, 0, out_dir);
        InterfaceBandOptions options;
        options.background_speed = v;
        options.nm = 12;
        options.window_radius = 3;
        options.colbrook = 3;
        options.multipole_order = 8;
        options.points_per_disk = 32;
        // options.transverse_points = 48;
        options.z_intervals = 100;
        run_interface_bands(up, disks_up, down, disks_down, options, out_dir, true);

        // ./bin/WaveguideModes hexagonal-lattice 200 20 20 0.12 0.12 3.1925 3.1936 0.001 1.0 0.1
        // ./bin/WaveguideModes hexagonal-lattice 300 20 20 0.12 0.12 1.5345 1.5354 0.001 1.0 0.1
        // ./bin/WaveguideModes hexagonal-lattice 300 20 20 0.12 0.12 2.5460 2.5463 0.001 1.0 0.1
        // 18.411825 18.411840

        return 0;
    }

    if (mode == "interface-modes" || mode == "interface-field") {
        try {
            using namespace workflows;
            bool sparse = true, refine = true, verify = false;
            std::string seed_file;
            Vector2d alpha = Vector2d::Zero();
            std::vector<std::string> args{argv[0], argv[1]};
            for (int i = 2; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--solver" || arg == "--seed" || arg == "--alpha") {
                    if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
                    const std::string value = argv[i];
                    if (arg == "--alpha") {
                        if (++i == argc) throw std::invalid_argument("--alpha requires alpha_x and alpha_y");
                        alpha = Vector2d(std::stod(value), std::stod(argv[i]));
                    }
                    else if (arg == "--seed") seed_file = value;
                    else if (value == "sparse" || value == "dense") sparse = value == "sparse";
                    else throw std::invalid_argument("--solver must be sparse or dense");
                } else if (arg == "--verify") verify = true;
                else if (arg == "--no-refine") refine = false;
                else if (arg.starts_with("--")) throw std::invalid_argument("Unknown option: " + arg);
                else args.push_back(arg);
            }
            if (!sparse && (verify || !seed_file.empty()))
                throw std::invalid_argument("--verify and --seed apply to --solver sparse");
            const int argn = static_cast<int>(args.size());
            const int window_radius = (argn > 2) ? std::stoi(args[2]) : 2;
            const int colbrook = (argn > 3) ? std::stoi(args[3]) : 2;
            const int min_radius = (argn > 4) ? std::stoi(args[4]) : std::max(window_radius, 2);
            const int max_radius = (argn > 5) ? std::stoi(args[5]) : 10;
            const int Nz = (argn > 6) ? std::stoi(args[6]) : 100;
            const int npd = (argn > 7) ? std::stoi(args[7]) : 50;
            const int nm = (argn > 8) ? std::stoi(args[8]) : 11;
            const double z_min = (argn > 9) ? std::stod(args[9]) : 0.0;
            double z_max = (argn > 10) ? std::stod(args[10]) : 10.0;
            const double omega0 = (argn > 11) ? std::stod(args[11]) : neumann_zero(nm);
            int Nmultipole = (argn > 12) ? std::stoi(args[12]) : decode_nm(nm).m_ang;
            const double v = (argn > 13) ? std::stod(args[13]) : 1.45;
            const bool export_field = mode == "interface-field";
            const int grid_points = (argn > 14) ? std::stoi(args[14]) : 64;
            const int fringe = (argn > 15) ? std::stoi(args[15]) : 0;
            const bool export_vector = export_field || (argn > 16 && std::stoi(args[16]) != 0);
            if (argn > 17 || window_radius < 0 || min_radius < window_radius || max_radius < min_radius ||
                colbrook < 0 || fringe < 0 || Nz < 1 || npd < 8 ||
                Nmultipole < decode_nm(nm).m_ang || Nmultipole > (npd - 2) / 2 || grid_points < (export_field ? 16 : 1) ||
                !std::isfinite(z_min) || (argn > 10 && (!std::isfinite(z_max) || z_max < z_min)) ||
                !std::isfinite(omega0) || omega0 <= 0 || !std::isfinite(v) || v <= 0)
                throw std::invalid_argument("Require 0 <= window_radius <= min_radius <= max_radius, "
                    "nonnegative buffers, valid nm, Nz >= 1, npd >= 8, "
                    "m=nm%10 <= Nmultipole and npd > 2*Nmultipole+1, positive frequency/speed, "
                    "and a finite increasing z range");

            const fs::path out_dir = repo_run_dir("run_data_directory",
                export_field ? "interface_field" : "interface_modes");
            const auto output_path = [&](const std::string& name) {
                return (out_dir / name).string();
            };
            std::cout << "Run directory: " << out_dir.string() << std::endl;

            const LatticeVectors up{Vector2d(1.0, 0.0), Vector2d(0.5, std::sqrt(3.0) / 2)};
            const LatticeVectors down{Vector2d(1.0, 0.0), Vector2d(-0.5, -std::sqrt(3.0) / 2)};
            // superhoneycomb structure
            // double rad = 0.38;
            // const std::vector<Disk> disks_up{
            //     {0.05, (0.5 + rad) * up.a1 + 0.5 * up.a2, 0.05},
            //     {0.05, (0.5 - rad) * up.a1 + 0.5 * up.a2, 0.05},
            //     {0.05, 0.5 * up.a1 + (0.5 + rad) * up.a2, 0.05},
            //     {0.05, 0.5 * up.a1 + (0.5 - rad) * up.a2, 0.05},
            //     {0.05, (0.5 - rad) * up.a1 + (0.5 + rad) * up.a2, 0.05},
            //     {0.05, (0.5 + rad) * up.a1 + (0.5 - rad) * up.a2, 0.05}
            // };
            // rad = 0.28;
            // std::vector<Disk> disks_down{
            //     {0.05, (0.5 + rad) * up.a1 + 0.5 * up.a2, 0.05},
            //     {0.05, (0.5 - rad) * up.a1 + 0.5 * up.a2, 0.05},
            //     {0.05, 0.5 * up.a1 + (0.5 + rad) * up.a2, 0.05},
            //     {0.05, 0.5 * up.a1 + (0.5 - rad) * up.a2, 0.05},
            //     {0.05, (0.5 - rad) * up.a1 + (0.5 + rad) * up.a2, 0.05},
            //     {0.05, (0.5 + rad) * up.a1 + (0.5 - rad) * up.a2, 0.05}
            // };
            double ra = 0.09, rb = 0.11;
            const std::vector<Disk> disks_up{
                {ra, Vector2d(1.0, std::sqrt(3.0) / 3), ra},
                {rb, Vector2d(0.5, std::sqrt(3.0) / 6), rb}
            };
            std::vector<Disk> disks_down{
                {ra, Vector2d(1.0, std::sqrt(3.0) / 3), ra},
                {rb, Vector2d(0.5, std::sqrt(3.0) / 6), rb}
            };

            if (argn <= 12) {
                // Resolve the largest exterior k*r; preserve an explicitly supplied cutoff.
                for (const auto& disk : disks_up)
                    Nmultipole = std::max(Nmultipole, static_cast<int>(std::ceil(omega0 * disk.r / v)) + 5);
            }
            // auto disks_down = disks_up;
            for (auto& d : disks_down) {
                d.c.y() = -d.c.y();
                d.c.x()-= down.a1.x() + down.a2.x();
            }
            auto p = build_periodic_interface_patch(window_radius, min_radius, colbrook, up, down, nm,
                disks_up, disks_down, fringe, npd, omega0, alpha, v, Nmultipole, true, false);
            if (z_max < 1e-12) z_max = 1.5 * assemble_interface_sparse_matrix(p).norm();
            if (!std::isfinite(z_max) || z_max <= z_min)
                throw std::invalid_argument("Invalid scan bound; supply z_min and z_max explicitly");

            std::cout << std::setprecision(17) << "Interface scan: z in [" << z_min << ", " << z_max << "], "
                      << Nz + 1 << " samples per radius; theta=" << p.theta << "; transverse templates are reused.\n";
            for (int M = min_radius; M <= max_radius; M += 2) {
                p.patch_radius = M;
                const auto C = assemble_interface_sparse_matrix(p);
                const auto layout = make_interface_layout(p);
                const auto E = interface_embedding(layout);
                const VectorXcd seed = seed_file.empty() ? VectorXcd{} : load_interface_seed(seed_file, p);
                if (seed.size()) {
                    const VectorXcd embedded = E * seed;
                    const double hint = (embedded.dot(C * seed) / embedded.squaredNorm()).real();
                    std::cout << std::setprecision(17) << "  Seed Rayleigh shift=" << hint;
                    if (hint < z_min || hint > z_max) std::cout << " (outside scan; bounds retained)";
                    std::cout << '\n';
                }
                std::cout << "Scanning radius " << M << ": " << C.rows() << " x " << C.cols()
                          << ", " << C.nonZeros() << " nonzeros; " << (sparse ? "sparse" : "dense") << " solver" << std::endl;
                const std::string filename = output_path("interface_singular_values" + to_string(nm) + "_" + std::to_string(M) + ".csv");
                // Stream coarse samples so interrupted runs still leave useful data.
                std::ofstream progress(filename);
                progress.exceptions(std::ios::failbit | std::ios::badbit);
                progress << std::setprecision(17) << "# theta=" << p.theta << ", nm=" << p.nm << ", omega0=" << p.omega0 << ", format_version=4\n";
                int evaluations = 0;
                auto result = search_interface_modes(C, E, z_min, z_max, Nz, refine && sparse, seed,
                    [&](const InterfaceMode& candidate) {
                        progress << candidate.z << ',' << candidate.sigma << '\n';
                        if (++evaluations % 10 == 0 || evaluations == 1) {
                            progress.flush();
                            std::cout << "  evaluation " << evaluations << ": z=" << candidate.z
                                      << ", sigma_min=" << candidate.sigma << std::endl;
                        }
                    }, !sparse);
                progress.close();
                // Refinement visits z out of order; retain a sorted plotting CSV.
                std::ofstream out(filename);
                out.exceptions(std::ios::failbit | std::ios::badbit);
                out << std::setprecision(17) << "# theta=" << p.theta << ", nm=" << p.nm << ", omega0=" << p.omega0 << ", format_version=4\n";
                for (const auto& [z, sigma] : result.samples) out << z << ',' << sigma << '\n';
                out.close();
                auto& best = result.best;
                std::cout << "[wrote] " << filename << "; minimum sigma=" << best.sigma
                          << " at z=" << best.z << " (" << evaluations << " evaluations)\n";
                if (best.z == z_min || best.z == z_max)
                    std::cout << "  Minimum is at a search boundary; the scan does not bracket a resonance.\n";
                if (verify) {
                    const auto exact = interface_dense_mode(C, E, best.z);
                    std::cout << "  Dense verification sigma=" << exact.sigma
                              << ", sparse difference=" << best.sigma - exact.sigma << '\n';
                    if (std::abs(best.sigma - exact.sigma) > 1e-10 * (C - best.z * E).norm() + 1e-3 * exact.sigma)
                        throw std::runtime_error("Sparse/dense disagreement; rerun with --solver dense");
                    best = exact;
                }
                double interface_mass = 0, outer_y_mass = 0;
                for (const auto& [cell, start] : layout.column_start) {
                    const auto width = p.modes * (cell.second < 0 ? p.disks_down.size() : p.disks_up.size());
                    const double mass = best.vector.segment(start, width).squaredNorm();
                    if (cell.second == -1 || cell.second == 0) interface_mass += mass;
                    if (cell.second == -M || cell.second == M) outer_y_mass += mass;
                }
                std::cout << "  Interface rows (-1,0) norm fraction=" << interface_mass
                          << ", outer transverse rows=" << outer_y_mass
                          << ", normal residual=" << best.normal_residual << '\n';
                if (export_vector)
                    save_interface_singular_vector(output_path("interface_singular_vector_radius_" + to_string(nm) + "_" + std::to_string(M) + ".csv"),
                        best.vector, p, best.z, best.sigma);
            }
            if (export_field) run_interface_field(p, grid_points, output_path("tessellated_interface" + to_string(nm)));
            return 0;
        } catch (const std::exception& error) {
            std::cerr << mode << ": " << error.what() << '\n';
            return 1;
        }
    }

    if (mode == "colbrook-tests" || mode == "colbrook-field") {
        const bool export_field = mode != "colbrook-tests";
        const int window_radius = (argc > 2) ? std::stoi(argv[2]) : 4;
        const int colbrook = (argc > 3) ? std::stoi(argv[3]) : 4;
        const int min_radius = (argc > 4) ? std::stoi(argv[4]) : 12;
        const int max_radius = (argc > 5) ? std::stoi(argv[5]) : 20;
        const int Nz = (argc > 6) ? std::stoi(argv[6]) : 15000;
        const int npd = (argc > 7) ? std::stoi(argv[7]) : 32;
        const int nm = (argc > 8) ? std::stoi(argv[8]) : 12;
        const double z_min = (argc > 9) ? std::stod(argv[9]) : 0.0;
        double z_max = (argc > 10) ? std::stod(argv[10]) : 10.0;
        const double r = (argc > 11) ? std::stod(argv[11]) : 0.35;
        const double r_def = (argc > 12) ? std::stod(argv[12]) : 0.35; //0.455;
        const double v = (argc > 13) ? std::stod(argv[13]) : 1.0;
        const double v_b = (argc > 14) ? std::stod(argv[14]) : 1.0;
        const double v_bd = (argc > 15) ? std::stod(argv[15]) : 0.35 / 0.455;
        const int grid_points = (argc > 16) ? std::stoi(argv[16]) : 801;
        const int fringe = (argc > 17) ? std::stoi(argv[17]) : 1;
        if (window_radius < 0 || min_radius < window_radius || max_radius < min_radius ||
            colbrook < 0 || fringe < 0 || Nz < 1 || npd < 8 || grid_points < 16 ||
            !std::isfinite(z_min) || (argc > 10 && (!std::isfinite(z_max) || z_max <= z_min))) {
            std::cerr << "Require 0 <= window_radius <= min_radius <= max_radius, nonnegative buffers "
                         "and a valid nm mode, num_intervals >= 1, points_per_disk >= 8, "
                         "grid_points >= 16, and a finite increasing z range.\n";
            return 1;
        }

        // The expensive local solves are independent of the assembled patch radius.
        auto p = workflows::build_tessellated_patch(window_radius, min_radius, colbrook,
            true, r, r_def, nm, fringe, npd, v, v_b, v_bd);
        if (!p.bigC.allFinite())
            throw std::runtime_error("Tessellated operator contains non-finite entries");
        const int row_offset = p.modes * colbrook;
        if (argc <= 10) {
            // Only use eigenvalues of the SQUARE section as a heuristic scan bound.
            // Keep all rows of bigC for the actual rectangular singular-value calculation.
            const MatrixXcd squareC = p.bigC.middleRows(row_offset, p.bigC.cols());
            ComplexEigenSolver<MatrixXcd> es(squareC, /*computeEigenvectors=*/false);
            if (es.info() != Eigen::Success || !es.eigenvalues().allFinite())
                throw std::runtime_error("Failed to estimate scan bound; supply z_min and z_max explicitly");
            z_max = 1.5 * es.eigenvalues().real().maxCoeff();
        }
        if (!std::isfinite(z_max) || z_max <= z_min)
            throw std::runtime_error("Invalid scan bound; supply z_min and z_max explicitly");
        std::cout << "Colbrook scan: z in [" << z_min << ", " << z_max << "], "
                  << Nz + 1 << " samples per radius\n";

        for (int M = min_radius; M <= max_radius; M+=2) {
            if (M != min_radius)
                p.bigC = workflows::assemble_tessellated_columns(p.patch_colC, p.row_offsets, M, colbrook);
            p.patch_radius = M;  // Keep the exported sites and coefficient indices consistent.
            const MatrixXcd& C = p.bigC;
            // Hermiticity compares matching input/output sites; retain the extra rows for the scan.
            const MatrixXcd squareC = C.middleRows(row_offset, C.cols());
            const double hermiticity_defect = (squareC - squareC.adjoint()).norm();
            cout << "Size: " << C.rows() << " x " << C.cols()
                 << ", square-section relative Hermiticity defect: "
                 << (squareC.norm() > 0.0 ? hermiticity_defect / squareC.norm() : 0.0)
                 << ", absolute defect: " << hermiticity_defect << "\n";
            MatrixXcd E = MatrixXcd::Zero(C.rows(), C.cols());
            E.block(row_offset, 0, C.cols(), C.cols()).setIdentity();
            const std::string filename = "bent_waveguide_singular_values" + std::to_string(M) + ".csv";
            std::ofstream out_z;
            out_z.exceptions(std::ios::failbit | std::ios::badbit);
            out_z.open(filename);
            out_z.precision(std::numeric_limits<double>::max_digits10);
            double best_sigma = std::numeric_limits<double>::infinity();
            double best_z = z_min;
            VectorXcd best_vector;
            std::cout << "Scanning radius " << M << ": " << C.rows() << " x " << C.cols() << "\n";
            for (int zi = 0; zi <= Nz; ++zi) {
                // An indexed grid gives every radius the same samples and includes both endpoints.
                const double z = std::lerp(z_min, z_max, double(zi) / double(Nz));
                const MatrixXcd shifted = C - z * E;
                Eigen::BDCSVD<MatrixXcd> svd(shifted, Eigen::ComputeThinV); 
                if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
                    throw std::runtime_error("Singular-value scan failed at z=" + std::to_string(z));
                out_z << z << "," << svd.singularValues().minCoeff() << "\n";
                if (export_field && svd.singularValues().minCoeff() < best_sigma) {
                    best_sigma = svd.singularValues().minCoeff();
                    best_z = z;
                    best_vector = svd.matrixV().col(svd.singularValues().size() - 1);
                }

                // 5.621 quad r
                // 5.471 quad m
                // 1.733 dip m

                if (!export_field && abs(z - 1.733) < 1e-3) {
                    // Get the last singular vector
                    VectorXcd v_z = svd.matrixV().col(svd.singularValues().size() - 1);
                    const std::string filename_v = "bent_waveguide_singular_vector_" + std::to_string(z) + ".csv";
                    save_singular_vector(filename_v, v_z, M, p.nm, z, svd.singularValues().minCoeff());
                    return 0;
                }
            }
            out_z.close();
            std::cout << "[wrote] " << filename << "\n";
            if (export_field)
                save_singular_vector("bent_waveguide_singular_vector_radius_" + std::to_string(M) + ".csv",
                                     best_vector, M, p.nm, best_z, best_sigma);
            // if (M > max_radius / 2) break;
        }
        if (export_field) {
            workflows::run_tessellated_waveguide_field(p, grid_points);
            std::cout << "Plot with: python src/plot_tessellated_waveguide_field.py "
                      << "bent_waveguide_singular_vector_radius_" << p.patch_radius << ".csv --no-show\n";
        }
        return 0;

        int n_min = 1, n_max = 6;
        for (int n = n_min; n <= n_max; ++n) {
            const std::string filename = "bent_waveguide_singular_values_window_" + std::to_string(n) + ".csv";
            std::ofstream out_z;
            out_z.exceptions(std::ios::failbit | std::ios::badbit);
            out_z.open(filename);
            
            const auto p = workflows::build_tessellated_patch(n, 20, 0,
                                    true, 0.35, 0.455, nm, 1, npd, 1.0, 1.0, 1.0);

            cout << "Hermiticity: " << (p.bigC - p.bigC.adjoint()).norm() / p.bigC.norm() << "\n";

            const MatrixXcd C = workflows::assemble_tessellated_columns(p.patch_colC, p.row_offsets, n, colbrook);
            MatrixXcd E = MatrixXcd::Zero(C.rows(), C.cols());
            E.block(row_offset, 0, C.cols(), C.cols()).setIdentity();

            for (int zi = 0; zi <= Nz; ++zi) {
                const double z = std::lerp(z_min, z_max, double(zi) / double(Nz));
                const MatrixXcd shifted = C - z * E;
                Eigen::BDCSVD<MatrixXcd> svd(shifted); 
                if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
                    throw std::runtime_error("Singular-value scan failed at z=" + std::to_string(z));
                out_z << z << "," << svd.singularValues().minCoeff() << "\n";
            }
            out_z.close();
            std::cout << "[wrote] " << filename << "\n";
        }
        // int n_min = 0, n_max = 6;
        // std::cout.precision(std::numeric_limits<double>::max_digits10);
        // const auto p2 = workflows::build_tessellated_patch(4, 7, colbrook,
        //                             true, 0.35, 0.455, nm, 1, npd, 1.0, 1.0, 1.0);
        // for (int n = n_min; n <= n_max; ++n) {
        //     const std::string filename = "bent_waveguide_singular_values_colbr_" + std::to_string(n) + ".csv";
        //     std::ofstream out_z;
        //     out_z.exceptions(std::ios::failbit | std::ios::badbit);
        //     out_z.open(filename);
        //     out_z.precision(std::numeric_limits<double>::max_digits10);

        //     int row_offset = p2.modes * n;
        //     const MatrixXcd C = workflows::assemble_tessellated_columns(p2.patch_colC, p2.row_offsets, 4, n);
        //     MatrixXcd E = MatrixXcd::Zero(C.rows(), C.cols());
        //     E.block(row_offset, 0, C.cols(), C.cols()).setIdentity();
        //     for (int j = 0; j < C.rows(); j += p2.modes) {
        //         const int ell = j / p2.modes - (4 + n);
        //         cout << "Row ell=" << ell << ": " << C.block(j, 0, p2.modes, C.cols()).norm() << "\n";
        //     }
        //     // cout << "Scanning Colbrook padding " << n << ": " << C.rows() << " x " << C.cols() << "\n";

        //     for (int zi = 0; zi <= Nz; ++zi) {
        //         const double z = std::lerp(z_min, z_max, double(zi) / double(Nz));
        //         const MatrixXcd shifted = C - z * E;
        //         Eigen::BDCSVD<MatrixXcd> svd(shifted, Eigen::ComputeThinV); 
        //         if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        //             throw std::runtime_error("Singular-value scan failed at z=" + std::to_string(z));
        //         out_z << z << "," << svd.singularValues().minCoeff() << "\n";

        //         if (abs(z - 1.258) < 1e-3 || abs(z - 3.354) < 1e-3 || abs(z - 9.052) < 1e-3) {
        //             cout << "(C - zE) * v_z and v_z at z = " << z << ": ";

        //             VectorXcd v_z = svd.matrixV().col(svd.singularValues().size() - 1);

        //             cout << "v_z = " << v_z.transpose() << "\n";
        //             const VectorXcd res = shifted * v_z;
        //             cout << "sigma_min = " << svd.singularValues().minCoeff()
        //                  << ", residual norm = " << res.norm() << "\n";
        //             double tail_squared = 0.0;
        //             for (int j = 0; j < res.rows(); j += p2.modes) {
        //                 const int ell = j / p2.modes - (4 + n);
        //                 const double block_norm = res.segment(j, p2.modes).norm();
        //                 cout << "Residual ell=" << ell << ": " << block_norm << "\n";
        //                 // n=1 already contains ell=-5..5. Isolate the rows added beyond it.
        //                 if (std::abs(ell) > 5) tail_squared += block_norm * block_norm;
        //             }
        //             cout << "Squared residual outside n=1 rows = " << tail_squared << "\n";
                    
        //             cout << "\n";
        //         }
        //     }
        //     out_z.close();
        //     std::cout << "[wrote] " << filename << "\n";
        // }
        return 0;
    }

    print_usage(argv[0]);
    return (mode == "help" || mode == "-h" || mode == "--help") ? 0 : 1;
}
catch (const std::exception& error) {
    std::cerr << "WaveguideModes: " << error.what() << '\n';
    return 1;
}
