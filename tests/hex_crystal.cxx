#include <gtest/gtest.h>
#include "hex_crystal.h"
#include "multipole.h"
#include "workflows/dirac_bands.h"
#include <cmath>

using namespace Eigen;
using namespace workflows;
namespace {
const Vector2d a1(1, 0), a2(.5, std::sqrt(3.) / 2);
const Vector2d alpha(.35, -.2);
std::vector<Disk> cell() {
    return {{.08, Vector2d(.2, .2), .16}, {.12, Vector2d(.7, .6), .33}};
}
}

TEST(HeterogeneousCrystal, MeshAndInteriorBlocksFollowEachDisk) {
    const auto disks = cell();
    const Crystal crystal(disks, .02, a1, a2, 32, 1.2);
    const auto mesh = crystal.get_mesh();
    ASSERT_EQ(mesh.get_num_meshes(), 2);
    for (int a = 0; a < 2; ++a)
        for (int j = mesh.get_start_index(a); j <= mesh.get_end_index(a); ++j)
            EXPECT_NEAR((mesh.get_vertex(j).point - disks[a].c).norm(), disks[a].r, 1e-14);
    const cpxd omega(.7, .03);
    constexpr int L = 3, n = 2 * (2 * L + 1);
    const MatrixXcd A = crystal.multipole_matrix(omega, alpha, L);
    for (int m = -L; m <= L; ++m)
        for (int a = 0; a < 2; ++a) {
            const auto& d = disks[a];
            const cpxd kb = omega / d.v_b, z = kb * d.r;
            const cpxd c(0, -.5 * M_PI * d.r);
            const int i = 2 * (m + L) + a;
            EXPECT_NEAR(std::abs(A(i, i) - c * bessel::cyl_h1(m, z) * bessel::cyl_j(m, z)), 0, 1e-13);
            EXPECT_NEAR(std::abs(A(n + i, i) - c * kb * bessel::cyl_h1(m, z) * cyl_j_prime(m, z)), 0, 1e-13);
        }
    // An independent nodal BIE projection checks exterior coupling and both interior speeds.
    const MatrixXcd nodal = crystal.boundary_matrix(omega, alpha);
    const MatrixXcd B = SpectralOperators::fourier_basis(32, L, 2);
    MatrixXcd Q = MatrixXcd::Zero(128, 2 * n);
    Q.topLeftCorner(64, n) = B;
    Q.bottomRightCorner(64, n) = B;
    const MatrixXcd projected = Q.adjoint() * nodal * Q / 32.;
    EXPECT_LT((A - projected).norm() / A.norm(), 1e-10);
}

TEST(HeterogeneousCrystal, UniformSpeedMatchesExistingAssembler) {
    auto disks = cell();
    for (auto& disk : disks) disk.v_b = .2;
    const Crystal crystal(disks, .03, a1, a2, 24, 1.1);
    const cpxd omega(.7, .02);
    MatrixXcd expected;
    Multipole::crystal_A(expected, 2, disks, omega / 1.1, omega / .2, alpha, a1, a2, .03);
    EXPECT_LT((crystal.multipole_matrix(omega, alpha, 2) - expected).norm(), 1e-14);
    EXPECT_THROW(Multipole::crystal_A(expected, 2, disks, omega, std::vector<cpxd>{omega},
                                     alpha, a1, a2, .03), std::invalid_argument);
}

TEST(HeterogeneousCrystal, MatchedResonanceUsesDiskNormalizationsAndBothSpeedWeights) {
    auto disks = cell();
    for (auto& disk : disks) disk.v_b = disk.r; // Different radii and speeds, common omega0.
    const Crystal crystal(disks, .001, a1, a2, 32);
    const auto family = build_dirac_mode_family(crystal, 0, 11);
    ASSERT_EQ(family.disk_indices, (std::vector<int>{0, 1}));
    ASSERT_EQ(family.G.cols(), 4);
    EXPECT_NEAR(family.omega0, neumann_zero(11), 1e-14);
    const double beta = neumann_zero(11);
    for (int a = 0; a < 2; ++a) {
        const double norm = 1 / (std::sqrt(M_PI) * disks[a].r * std::sqrt(1 - 1 / (beta * beta)));
        EXPECT_NEAR(std::abs(family.G(32 * a, 2 * a) - norm), 0, 1e-13);
        EXPECT_NEAR(family.G.block(32 * (1 - a), 2 * a, 32, 2).norm(), 0, 1e-14);
        EXPECT_DOUBLE_EQ(family.source_speeds(2 * a), disks[a].v_b);
    }
    constexpr int L = 9, n = 2 * (2 * L + 1);
    const MatrixXcd A = crystal.multipole_matrix(family.omega0, alpha, L);
    const MatrixXcd S = -A.topRightCorner(n, n), D = -A.bottomRightCorner(n, n) / crystal.get_delta();
    MatrixXcd G = MatrixXcd::Zero(n, 4);
    for (int a = 0; a < 2; ++a) {
        const double norm = family.G(32 * a, 2 * a).real();
        G(2 * (L + 1) + a, 2 * a) = norm;
        G(2 * (L - 1) + a, 2 * a + 1) = norm;
    }
    MatrixXcd weighted_flux = D * S.partialPivLu().solve(G);
    for (int i = 0; i < n; ++i) weighted_flux.row(i) *= 2 * M_PI * disks[i % 2].r;
    const MatrixXcd expected = -1.0 * family.source_speeds.asDiagonal() *
        (G.adjoint() * weighted_flux) * family.source_speeds.asDiagonal() / (2 * family.omega0);
    const MatrixXcd C = dirac_capacitance_matrix(crystal, family, alpha);
    EXPECT_LT((C - expected).norm() / C.norm(), 1e-9);
    EXPECT_LT((C - C.adjoint()).norm() / C.norm(), 1e-12);
}

TEST(HeterogeneousCrystal, UnmatchedSpeedsDoNotCreateZeroSourceColumns) {
    auto disks = cell();
    disks[1].r = disks[0].r; // Same radius is insufficient if speeds differ.
    const Crystal crystal(disks, .001, a1, a2, 24);
    for (int reference = 0; reference < 2; ++reference) {
        const auto family = build_dirac_mode_family(crystal, reference, 21);
        EXPECT_EQ(family.disk_indices, (std::vector<int>{reference}));
        EXPECT_EQ(family.G.cols(), 2);
        EXPECT_NEAR(family.omega0, neumann_zero(21) * disks[reference].v_b / disks[reference].r, 1e-13);
        const auto mono = build_dirac_mode_family(crystal, reference, 20);
        EXPECT_EQ(mono.G.cols(), 1);
    }
    EXPECT_THROW(build_dirac_mode_family(crystal, 2, 11), std::invalid_argument);
    EXPECT_THROW(build_dirac_mode_family(crystal, -1, 11), std::invalid_argument);
    // The cutoff includes the slow disk even if its radius is smaller.
    EXPECT_EQ(crystal.suggested_multipole_order(20), 15);
}

TEST(HeterogeneousCrystal, RejectsInvalidDiskParameters) {
    auto disks = cell();
    disks[1].v_b = 0;
    EXPECT_THROW(Crystal(disks, .001, a1, a2), std::invalid_argument);
    disks = cell(); disks[0].r = -1;
    EXPECT_THROW(Crystal(disks, .001, a1, a2), std::invalid_argument);
    EXPECT_THROW(Crystal(cell(), .001, a1, a1), std::invalid_argument);
    EXPECT_THROW(Crystal(cell(), .001, a1, a2, 0), std::invalid_argument);
}
