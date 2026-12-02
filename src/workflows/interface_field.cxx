#include "workflows/interface_field.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <complex>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "Eigen/Dense"
#include "bessel-library.hpp"
#include "kernels.h"
#include "tools.h"

namespace workflows {

using namespace Eigen;

namespace {

// Where a grid point sits relative to the cluster.
struct Location {
    enum Kind { Exterior, ResonantDisk, DarkDisk, NearBoundary } kind;
    int slot;      // index into active_indices when kind == ResonantDisk
    double rho;    // local polar radius about that disk's centre
    double phi;    // local polar angle
    int image = 0; // periodic translate along a1
};

}  // namespace

void run_interface_field(const PeriodicInterfacePatch& p, int grid_points,
                                    const std::string& prefix) {
    if (grid_points < 16)
        throw std::invalid_argument("Field grid requires at least sixteen normal samples");
    if (!(p.N > 2 * p.Nmultipole + 1 && p.Nmultipole >= p.m_ang)) {
        throw std::invalid_argument("The following must hold: N > 2*Nmultipole+1 and Nmultipole >= m_ang");
    }
    const int Ng = std::max(grid_points, 16);
    const int template_count = static_cast<int>(p.meshes.size());
    double max_r = 0.0;
    for (auto disk : p.disks_up) {
        max_r = std::max(max_r, disk.r);
    }
    for (auto disk : p.disks_down) {
        max_r = std::max(max_r, disk.r);
    }
    const double h = 2.0 * M_PI * max_r / double(p.N);
    const double Jm_beta = bessel::cyl_j(p.m_ang, p.beta);
    const double period = p.lattice_up.a1.norm();
    Matrix2d frame;
    frame << p.lattice_up.a1.x(), p.lattice_up.a1.y(), -p.lattice_up.a1.y(), p.lattice_up.a1.x();
    frame /= period;
    const cpxd cell_phase = std::exp(cpxd(0, p.theta));
    const double nan = std::numeric_limits<double>::quiet_NaN();

    auto open_csv = [](const std::string& filename) {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(filename);
        out.precision(std::numeric_limits<double>::max_digits10);
        return out;
    };
    auto save_axis = [&](const std::string& filename, const std::vector<double>& axis) {
        auto out = open_csv(filename);
        for (std::size_t i = 0; i < axis.size(); ++i) out << (i ? "," : "") << axis[i];
        out << '\n';
    };

    auto parameters = open_csv(prefix + "_parameters.csv");
    parameters << "window_radius,patch_radius,colbrook,nm,n_rad,m_ang,modes,points_per_disk,grid_points,"
                  "max_radius,omega0,k_real,k_imag,beta,theta,fringe,Nmultipole,template_count,"
                  "format_version,a1_x,a1_y,up_a2_x,up_a2_y,down_a2_x,down_a2_y\n"
               << p.window_radius << ',' << p.patch_radius << ',' << p.colbrook << ','
               << p.nm << ',' << p.nm / 10 << ',' << p.m_ang << ',' << p.modes << ',' << p.N << ',' << Ng << ','
               << max_r << ',' << p.omega0 << ',' << p.k.real() << ','
               << p.k.imag() << ',' << p.beta << ',' << p.theta << ',' << p.fringe << ','
               << p.Nmultipole << ',' << template_count << ",4,"
               << p.lattice_up.a1.x() << ',' << p.lattice_up.a1.y() << ','
               << p.lattice_up.a2.x() << ',' << p.lattice_up.a2.y() << ','
               << p.lattice_down.a2.x() << ',' << p.lattice_down.a2.y() << '\n';


    auto windows = open_csv(prefix + "_windows.csv");
    windows << "window_index,source_y,source_count,basis_count\n";

    // Save each central angular basis separately. No global eigenvector is applied here.
    const int mesh_radius = p.window_radius + p.fringe;
    for (int k = 0; k < template_count; ++k) {
        const auto started = std::chrono::steady_clock::now();
        const auto& mesh = p.meshes[k];
        const auto& disks = p.disks[k];
        const int source_y = mesh_radius - k;
        const auto& active_indices = p.source_disks[k];
        const int basis_count = p.modes * static_cast<int>(active_indices.size());
        if (basis_count == 0 || p.patch_X[k].cols() != basis_count)
            throw std::invalid_argument("Interface field density columns do not match central disk/mode layout");
        windows << k << ',' << source_y << ',' << active_indices.size() << ',' << basis_count << '\n';

        const int Ntot = mesh.get_num_segments();
        const std::string patch_prefix = prefix + "_patch_" + std::to_string(k);
        auto sources = open_csv(patch_prefix + "_sources.csv");
        sources << "disk,mesh_index,basis_start,radius,center_x,center_y,source_speed\n";
        for (std::size_t a = 0; a < active_indices.size(); ++a) {
            const auto& disk = disks[active_indices[a]];
            sources << a << ',' << active_indices[a] << ',' << a * p.modes << ','
                    << disk.r << ',' << disk.c.x() << ',' << disk.c.y() << ',' << disk.v_b << '\n';
        }
        auto geometry = open_csv(patch_prefix + "_disks.csv");
        geometry << "radius,center_x,center_y,v_b\n";
        for (std::size_t i = 0; i < disks.size(); ++i) {
            geometry << disks[i].r << ',' << disks[i].c.x() << ',' << disks[i].c.y()
                     << ',' << disks[i].v_b << '\n';
        }

        // Tangent/normal coordinates. Tangential images are implicit; only the
        // normal extent grows with the window or skew geometry.
        double extent = 0.5 * p.lattice_up.a1.norm();
        for (const auto& disk : disks)
            extent = std::max(extent, std::abs((frame * disk.c).y()) + disk.r + h);
        // Keep the former normal resolution, but evaluate just one a1 period.
        const int Nx = std::max(2, 1 + static_cast<int>(std::ceil((Ng - 1) * period / (2 * extent))));
        std::vector<double> tangent(Nx), normal(Ng);
        for (int i = 0; i < Nx; ++i) tangent[i] = -period / 2 + period * i / (Nx - 1);
        for (int i = 0; i < Ng; ++i) normal[i] = -extent + 2 * extent * i / (Ng - 1);
        save_axis(patch_prefix + "_tangent_axis.csv", tangent);
        save_axis(patch_prefix + "_normal_axis.csv", normal);
        std::cout << "Field template " << k << ": " << Nx << " x " << Ng
                  << " samples, one a1 period, " << basis_count << " bases (streamed rows)" << std::endl;

        MatrixXcd B = SpectralOperators::fourier_basis(p.N, p.Nmultipole, p.disks[k].size());
        MatrixXcd weighted_X = B * p.patch_X[k];
        for (int j = 0; j < Ntot; ++j) weighted_X.row(j) *= mesh.get_vertex(j).sigma;

        std::vector<Vector2d> boundary(Ntot);
        for (int j = 0; j < Ntot; ++j) boundary[j] = frame * mesh.get_vertex(j).point;

        auto classify = [&](const Vector2d& r) {
            Location loc{Location::Exterior, -1, 0.0, 0.0};
            for (std::size_t i = 0; i < disks.size(); ++i) {
                Vector2d d = r - disks[i].c;
                const int image = static_cast<int>(std::round(d.dot(p.lattice_up.a1) / (period * period)));
                d -= image * p.lattice_up.a1;
                const double rho = d.norm();
                if (rho < disks[i].r) {
                    bool is_resonant = false;
                    for (std::size_t j = 0; j < active_indices.size(); ++j) {
                        if (static_cast<int>(i) == active_indices[j]) {
                            is_resonant = true;
                            loc.slot = j;
                            break;
                        }
                    }
                    loc.kind = is_resonant ? Location::ResonantDisk : Location::DarkDisk;
                    loc.image = image;
                    loc.rho = rho;
                    loc.phi = std::atan2(d.y(), d.x());
                    return loc;
                }
                // Only exterior evaluation needs the near-boundary quadrature mask.
                if (rho - disks[i].r < h) loc.kind = Location::NearBoundary;
            }
            return loc;
        };

        std::vector<std::ofstream> real, imag;
        for (int s = 0; s < basis_count; ++s) {
            const std::string base = patch_prefix + "_basis_" + std::to_string(s);
            real.push_back(open_csv(base + "_real.csv"));
            imag.push_back(open_csv(base + "_imag.csv"));
        }
        MatrixXcd row(basis_count, Nx);
        for (int iy = 0; iy < Ng; ++iy) {
#pragma omp parallel for schedule(dynamic)
            for (int ix = 0; ix < Nx - 1; ++ix) {
                const Vector2d r = frame.transpose() * Vector2d(tangent[ix], normal[iy]);
                const Location loc = classify(r);
                std::vector<cpxd> u(basis_count);
                if (loc.kind == Location::ResonantDisk) {
                    // Evaluate the resonant disk field.
                    const auto& disk = disks[active_indices[loc.slot]];
                    const double norm = 1.0 / (std::sqrt(M_PI) * disk.r *
                        std::sqrt(std::max(1.0 - double(p.m_ang * p.m_ang) / (p.beta * p.beta), 1e-12)));
                    const double radial = bessel::cyl_j(p.m_ang, p.beta * loc.rho / disk.r)
                                          / Jm_beta;
                    for (int s = 0; s < p.modes; ++s) {
                        const double sign = (s == 0) ? 1.0 : -1.0;
                        u[p.modes * loc.slot + s] = norm * radial * std::exp(cpxd(0, sign * p.m_ang * loc.phi + p.theta * loc.image));
                    }
                } else if (loc.kind == Location::Exterior) {
                    for (int j = 0; j < Ntot; ++j) {
                        Vector2d d = Vector2d(tangent[ix], normal[iy]) - boundary[j];
                        const double image = std::round(d.x() / period);
                        d.x() -= image * period;
                        const cpxd kernel = std::exp(cpxd(0, p.theta * image)) *
                            Kernels::helmholtz_2D_periodic(p.k, -p.theta / period, d, Vector2d::Zero(), period);
                        for (int s = 0; s < basis_count; ++s) u[s] += weighted_X(j, s) * kernel;
                    }
                }  // All other disk interiors have zero imposed data for this source.
                for (int s = 0; s < basis_count; ++s)
                    row(s, ix) = loc.kind == Location::NearBoundary ? cpxd(nan, nan) : u[s];
            }
            // The endpoint is the same physical boundary, with its Bloch phase.
            row.col(Nx - 1) = cell_phase * row.col(0);
            for (int s = 0; s < basis_count; ++s) {
                for (int ix = 0; ix < Nx; ++ix) {
                    real[s] << (ix ? "," : "") << row(s, ix).real();
                    imag[s] << (ix ? "," : "") << row(s, ix).imag();
                }
                real[s] << '\n';
                imag[s] << '\n';
            }
            Tools::print_stage_progress("Evaluating window " + std::to_string(k), iy + 1, Ng);
        }
        Tools::finish_progress_line();
        std::cout << "[wrote] " << patch_prefix << ": " << basis_count << " template fields, "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << " s\n";
    }
}

}  // namespace workflows
