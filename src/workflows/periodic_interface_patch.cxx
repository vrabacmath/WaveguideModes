#include "workflows/periodic_interface_patch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>


namespace workflows {

using namespace Eigen;

Vector2d interface_cell_origin(const PeriodicInterfacePatch& ip, int x, int y) {
    if (y >= 0)
        return x * ip.lattice_up.a1 + y * ip.lattice_up.a2;
    return x * ip.lattice_down.a1 + (-y - 1) * ip.lattice_down.a2;
}

InterfaceLayout make_interface_layout(const PeriodicInterfacePatch& ip) {
    if (ip.patch_radius < 0 || ip.colbrook < 0 || ip.modes < 1 ||
        ip.disks_up.empty() || ip.disks_down.empty())
        throw std::invalid_argument("Interface layout requires nonnegative radii and nonempty cells");
    const auto width = [&](int y) -> Eigen::Index {
        return ip.modes * static_cast<Eigen::Index>(
            y < 0 ? ip.disks_down.size() : ip.disks_up.size());
    };
    InterfaceLayout layout;
    const auto fill = [&](int radius, auto& starts, Eigen::Index& next) {
        for (int y = -radius; y <= radius; ++y) {
            starts.emplace(InterfaceLayout::Cell{0, y}, next);
            next += width(y);
        }
    };
    fill(ip.patch_radius, layout.column_start, layout.cols);
    fill(ip.patch_radius + ip.colbrook, layout.row_start, layout.rows);
    layout.source_rows.resize(layout.cols);
    for (const auto& [cell, c0] : layout.column_start) {
        const Eigen::Index r0 = layout.row_start.at(cell);
        for (Eigen::Index j = 0; j < width(cell.second); ++j)
            layout.source_rows[c0 + j] = r0 + j;
    }
    return layout;
}

namespace {
template<class Scatter>
void scatter_interface_blocks(const PeriodicInterfacePatch& ip, Scatter scatter) {
    const auto layout = make_interface_layout(ip);
    const int R = ip.window_radius + ip.fringe;
    if (ip.window_radius < 0 || ip.fringe < 0 ||
        ip.patch_colC.size() != static_cast<std::size_t>(2 * R + 2) ||
        ip.row_offsets.size() != ip.patch_colC.size())
        throw std::invalid_argument("Interface templates do not match the mesh radius");
    for (const auto& [cell, col_start] : layout.column_start) {
        const auto [cell_x, cell_y] = cell;
        const int t = std::clamp(R - cell_y, 0, 2 * R + 1);
        const auto& localC = ip.patch_colC[t];
        const auto& targets = ip.row_offsets[t];
        const Eigen::Index width = ip.modes * static_cast<Eigen::Index>(
            cell_y < 0 ? ip.disks_down.size() : ip.disks_up.size());
        if (localC.rows() != ip.modes * static_cast<Eigen::Index>(targets.size()) ||
            localC.cols() != width || !localC.allFinite())
            throw std::invalid_argument("Invalid interface block column for template " + std::to_string(t));
        for (std::size_t q = 0; q < targets.size(); ++q) {
            const auto& target = targets[q];
            if (std::abs(target.local_y) > ip.window_radius)
                continue;
            const int target_y = cell_y + target.local_y;
            const auto it = layout.row_start.find({cell_x, target_y});
            if (it == layout.row_start.end()) continue;
            const int count = static_cast<int>(
                target_y < 0 ? ip.disks_down.size() : ip.disks_up.size());
            if (target.disk_number < 0 || target.disk_number >= count)
                throw std::invalid_argument("Interface target disk does not belong to its global cell");
            const Eigen::Index row_start = it->second + ip.modes * target.disk_number;
            scatter(row_start, col_start,
                localC.block(static_cast<Eigen::Index>(q) * ip.modes, 0, ip.modes, width));
        }
    }
}
}

MatrixXcd assemble_interface_matrix(const PeriodicInterfacePatch& ip) {
    const auto layout = make_interface_layout(ip);
    MatrixXcd result = MatrixXcd::Zero(layout.rows, layout.cols);
    scatter_interface_blocks(ip, [&](auto row, auto col, const auto& block) {
        result.block(row, col, block.rows(), block.cols()) = block;
    });
    return result;
}

Eigen::SparseMatrix<std::complex<double>> assemble_interface_sparse_matrix(const PeriodicInterfacePatch& ip) {
    const auto layout = make_interface_layout(ip);
    std::vector<Eigen::Triplet<std::complex<double>>> entries;
    scatter_interface_blocks(ip, [&](auto row, auto col, const auto& block) {
        for (Eigen::Index j = 0; j < block.cols(); ++j)
            for (Eigen::Index i = 0; i < block.rows(); ++i)
                if (block(i, j) != std::complex<double>{})
                    entries.emplace_back(row + i, col + j, block(i, j));
    });
    Eigen::SparseMatrix<std::complex<double>> result(layout.rows, layout.cols);
    result.setFromTriplets(entries.begin(), entries.end());
    return result;
}

PeriodicInterfacePatch build_periodic_interface_patch(int window_radius, int patch_radius, int colbrook, 
                                        LatticeVectors up, LatticeVectors down, int nm,
                                        vector<Disk> disks_up, vector<Disk> disks_down,
                                        int fringe, int points_per_disk, double omega0, Vector2d alpha,
                                        double v, int Nmultipole, bool verbose, bool assemble_global) {
    const int m_ang = decode_nm(nm).m_ang;
    if (window_radius < 0 || patch_radius < window_radius || colbrook < 0 || fringe < 0)
        throw std::invalid_argument("Require 0 <= window_radius <= patch_radius and nonnegative buffers");
    if (!std::isfinite(v) || v <= 0 || !std::isfinite(omega0) || omega0 <= 0 ||
        disks_up.empty() || disks_down.empty())
        throw std::invalid_argument("Require positive finite frequency/speed, a valid nm mode and nonempty cells");
    const auto cross = [](const Vector2d& a, const Vector2d& b) {
        return a.x() * b.y() - a.y() * b.x();
    };
    if (!up.a1.allFinite() || !up.a2.allFinite() || !down.a1.allFinite() || !down.a2.allFinite() ||
        !up.a1.isApprox(down.a1, 1e-12) || cross(up.a1, up.a2) <= 0 || cross(down.a1, down.a2) >= 0)
        throw std::invalid_argument("Lattices must share a1, with up.a2 and down.a2 pointing into opposite half-planes");
    for (const auto* cell : {&disks_up, &disks_down}) {
        for (const auto& d : *cell) {
            if (!d.c.allFinite() || !std::isfinite(d.r) || d.r <= 0 || !std::isfinite(d.v_b) || d.v_b <= 0)
                throw std::invalid_argument("Disk centers must be finite and disk radii/speeds positive and finite");
        }
    }
 
    PeriodicInterfacePatch ip;
    if (!alpha.allFinite()) throw std::invalid_argument("Bloch vector must be finite");
    ip.theta = std::remainder(up.a1.dot(alpha), 2 * M_PI);
    ip.kV = v;
    ip.window_radius = window_radius;
    ip.patch_radius = patch_radius;
    ip.colbrook = colbrook;
    ip.fringe = fringe;
    ip.N = std::max(points_per_disk, 8);
    ip.nm = nm;
    ip.m_ang = m_ang;
    ip.modes = (m_ang == 0) ? 1 : 2;
    ip.disks_up = disks_up;
    ip.disks_down = disks_down;
    ip.lattice_up = up;
    ip.lattice_down = down;
    ip.beta = neumann_zero(nm);
    ip.omega0 = omega0;
    ip.k = cpxd(ip.omega0, 0) / ip.kV;

    ip.Nmultipole = Nmultipole;
    if (!(ip.N > 2 * ip.Nmultipole + 1 && ip.Nmultipole >= ip.m_ang)) {
        throw std::invalid_argument("The following must hold: N > 2*Nmultipole+1 and Nmultipole >= m_ang");
    }

    const int mesh_radius = window_radius + fringe;
    const int template_count = 2 * mesh_radius + 2;
    ip.meshes.resize(template_count);
    ip.disks.resize(template_count);
    ip.source_disks.resize(template_count);
    ip.row_offsets.resize(template_count);
    ip.patch_colC.resize(template_count);
    ip.patch_X.resize(template_count);
    ip.solve_diagnostics.resize(template_count);

    // One tangential period, with a moving transverse window across the interface.
    const double period = up.a1.norm(), angle = std::atan2(up.a1.y(), up.a1.x());
    Matrix2d frame;
    frame << up.a1.x(), up.a1.y(), -up.a1.y(), up.a1.x();
    frame /= period;
    // The existing Ewald kernel uses exp(-i*kbar*period).
    const double kbar = -ip.theta / period;
    const double order = std::round((ip.k.real() - kbar) * period / (2 * M_PI));
    const double other = std::round((-ip.k.real() - kbar) * period / (2 * M_PI));
    for (double n : {order, other})
        if (std::abs(ip.k * ip.k - std::pow(kbar + 2 * M_PI * n / period, 2)) < 1e-12)
            throw std::invalid_argument("Periodic Green function is singular at this Wood anomaly");
    for (int t = 0; t < template_count; ++t) {
        const auto started = std::chrono::steady_clock::now();
        const int source_y = mesh_radius - t;
        const Vector2d source_origin = interface_cell_origin(ip, 0, source_y);
        const int mesh = t;
        auto& patch_mesh = ip.meshes[mesh];
        auto& disks = ip.disks[mesh];
        auto& source_disks = ip.source_disks[mesh];
        BoundaryMesh rotated_mesh;
        auto& row_offsets = ip.row_offsets[mesh];

        for (int y = -mesh_radius; y <= mesh_radius; ++y) {
            const int global_y = source_y + y;
            const Vector2d shift = interface_cell_origin(ip, 0, global_y) - source_origin;
            const auto& cell = global_y < 0 ? ip.disks_down : ip.disks_up;
            for (std::size_t a = 0; a < cell.size(); ++a) {
                const auto& d = cell[a];
                disks.push_back(Disk{d.r, d.c + shift, d.v_b});
                BoundaryMesh disk(ip.N), rotated(ip.N);
                disk.generate_circle(d.r, disks.back().c);
                Vector2d center = frame * disks.back().c;
                center.x() -= period * std::round(center.x() / period);
                rotated.generate_circle(d.r, center);
                patch_mesh.add_mesh(disk);
                rotated_mesh.add_mesh(rotated);
                if (y == 0) source_disks.push_back(static_cast<int>(disks.size()) - 1);
                row_offsets.push_back({y, static_cast<int>(a)});
            }
        }

        const int window_size = static_cast<int>(disks.size());
        for (int i = 0; i < window_size; ++i) {
            if (2 * disks[i].r >= period)
                throw std::invalid_argument("A disk overlaps its periodic image");
            for (int j = 0; j < i; ++j) {
                Vector2d d = disks[i].c - disks[j].c;
                d -= std::round(d.dot(up.a1) / up.a1.squaredNorm()) * up.a1;
                if (d.norm() <= disks[i].r + disks[j].r)
                    throw std::invalid_argument("Touching/overlapping disks in periodic interface template");
            }
        }

        // Project the 1D Ewald operators into the same global angular Fourier
        // basis as the free-space patch. Rotation changes angular modes by exp(i*n*angle).
        MatrixXcd B = SpectralOperators::fourier_basis(ip.N, ip.Nmultipole, window_size);
        for (int n = -ip.Nmultipole; n <= ip.Nmultipole; ++n)
            for (int q = 0; q < window_size; ++q) {
                const double image = std::round(disks[q].c.dot(up.a1) / (period * period));
                B.col((n + ip.Nmultipole) * window_size + q) *= std::exp(cpxd(0, n * angle - ip.theta * image));
            }
        SpectralOperators ops(rotated_mesh);
        MatrixXcd nodal, S, Kstar;
        ops.PeriodicS(nodal, ip.k, kbar, period);
        S = B.adjoint() * nodal * B / ip.N;
        ops.PeriodicKstar(nodal, ip.k, kbar, period);
        Kstar = B.adjoint() * nodal * B / ip.N;

        const double normalization = 1.0 / std::sqrt(M_PI *
            (1.0 - double(m_ang * m_ang) / (ip.beta * ip.beta)));
        MatrixXcd g0 = MatrixXcd::Zero(S.rows(), ip.modes * source_disks.size());
        for (std::size_t a = 0; a < source_disks.size(); ++a)
            for (int s = 0; s < ip.modes; ++s) {
                const int n = s == 0 ? m_ang : -m_ang;
                g0((n + ip.Nmultipole) * window_size + source_disks[a], ip.modes * a + s) =
                    normalization / disks[source_disks[a]].r;
            }
        if (!S.allFinite() || !Kstar.allFinite())
            throw std::runtime_error("Non-finite multipole operator in interface template " + std::to_string(t));
        auto temp = S.partialPivLu();
        const MatrixXcd X = temp.solve(g0);
        const double residual_norm = (S * X - g0).norm();
        const double relative_residual = residual_norm / g0.norm();
        const double rcond = temp.rcond();
        if (!X.allFinite() || !std::isfinite(relative_residual) || relative_residual > 1e-8)
            throw std::runtime_error("Interface template " + std::to_string(t) +
                " solve failed: relative residual=" + std::to_string(relative_residual));
        ip.solve_diagnostics[mesh] = {rcond, relative_residual,
            residual_norm / (S.norm() * X.norm() + g0.norm()), X.norm()};
        ip.patch_X[mesh] = X;
        const MatrixXcd flux = 0.5 * X + Kstar * X;
        auto& C = ip.patch_colC[mesh];
        C.resize(ip.modes * window_size, g0.cols());
        // Angular orthogonality evaluates G* diag(ds) flux without nodal G or speed matrices.
        for (int q = 0; q < window_size; ++q)
            for (int s = 0; s < ip.modes; ++s) {
                const int n = s == 0 ? m_ang : -m_ang;
                C.row(ip.modes * q + s) = -M_PI * normalization * disks[q].v_b / ip.omega0 *
                    flux.row((n + ip.Nmultipole) * window_size + q);
            }
        for (std::size_t a = 0; a < source_disks.size(); ++a)
            C.middleCols(ip.modes * a, ip.modes) *= disks[source_disks[a]].v_b;
        if (!ip.patch_colC[mesh].allFinite())
            throw std::runtime_error("Non-finite capacitance column in interface template " + std::to_string(t));
        if (verbose)
            std::cout << "Interface template " << mesh << ": source y=" << source_y
                      << ", " << patch_mesh.get_num_meshes() << " disks, " << patch_mesh.get_num_segments() << " boundary points, "
                      << S.rows() << " Fourier DOFs, " << g0.cols() << " source modes, residual="
                      << relative_residual << ", "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                      << " s" << std::endl;
    }

    if (assemble_global) ip.bigC = assemble_interface_matrix(ip);
    return ip;
}

}  // namespace workflows
