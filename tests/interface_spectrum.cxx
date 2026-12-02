#include <gtest/gtest.h>
#include "workflows/interface_spectrum.h"
#include <cmath>

using namespace Eigen;
using namespace workflows;

TEST(InterfaceSpectrum, SparseComplexRectangularSolveMatchesDenseSvd) {
    MatrixXcd C(19, 11);
    for (Index i = 0; i < C.rows(); ++i)
        for (Index j = 0; j < C.cols(); ++j)
            C(i, j) = std::complex<double>(std::sin(1.3 * i + j * j), std::cos(i * i + .7 * j));
    InterfaceLayout layout;
    layout.rows = C.rows(); layout.cols = C.cols();
    for (Index j = 0; j < C.cols(); ++j) layout.source_rows.push_back((3 * j) % C.rows());
    const auto E = interface_embedding(layout);
    for (double z : {-2.0, .3, 4.0}) {
        const auto result = interface_sparse_mode(C.sparseView(), E, z);
        const MatrixXcd shifted = C - z * MatrixXcd(E);
        JacobiSVD<MatrixXcd> reference(shifted);
        EXPECT_NEAR(result.sigma, reference.singularValues().minCoeff(), 1e-11);
        EXPECT_NEAR(result.vector.norm(), 1, 1e-14);
        EXPECT_LT(result.normal_residual, 1e-10);
    }
}

TEST(InterfaceSpectrum, ReusedFactorizationAnalysisMatchesDenseAcrossShifts) {
    MatrixXcd C = MatrixXcd::Zero(27, 15);
    InterfaceLayout layout;
    layout.rows = C.rows(); layout.cols = C.cols();
    for (Index j = 0; j < C.cols(); ++j) {
        layout.source_rows.push_back((2 * j + 1) % C.rows());
        for (int offset : {0, 1, 4, 12})
            C((j + offset) % C.rows(), j) =
                std::complex<double>(std::sin(j + offset + 1.), std::cos(2 * j - offset));
    }
    const auto E = interface_embedding(layout);
    int count = 0;
    const auto search = search_interface_modes(C.sparseView(), E, -.3, .7, 8, false, {},
        [&](const InterfaceMode& mode) {
            const MatrixXcd shifted = C - mode.z * MatrixXcd(E);
            const JacobiSVD<MatrixXcd> reference(shifted);
            EXPECT_NEAR(mode.sigma, reference.singularValues().minCoeff(), 1e-11);
            ++count;
        });
    EXPECT_EQ(count, 9);
    EXPECT_EQ(search.samples.size(), 9);
}

TEST(InterfaceSpectrum, RefinesNarrowMinimumAndHonorsBounds) {
    constexpr double target = .602952743825;
    MatrixXcd C = MatrixXcd::Zero(5, 3), E = C;
    E.topRows(3).setIdentity();
    C(0, 0) = target; C(1, 1) = 2; C(2, 2) = -3;
    C(3, 0) = std::complex<double>(0, 1e-8);
    int evaluations = 0;
    const double lower = target - 3.1e-6, upper = target + 4e-6;
    auto result = search_interface_modes(C.sparseView(), E.sparseView(), lower, upper, 6, true, {},
        [&](const auto& mode) {
            EXPECT_GE(mode.z, lower); EXPECT_LE(mode.z, upper); ++evaluations;
        });
    EXPECT_NEAR(result.best.z, target, 2e-12);
    EXPECT_NEAR(result.best.sigma, 1e-8, 1e-14);
    EXPECT_GT(evaluations, 7);
    result = search_interface_modes(C.sparseView(), E.sparseView(), lower, upper, 6, false);
    EXPECT_EQ(result.samples.size(), 7);
    const auto dense = search_interface_modes(C.sparseView(), E.sparseView(), lower, upper, 6, false, {}, {}, true);
    for (const auto& [z, sigma] : dense.samples) EXPECT_NEAR(sigma, result.samples.at(z), 1e-14);
    // A seed on a higher branch must not prevent finding the true minimum.
    const auto mode = interface_sparse_mode(C.sparseView(), E.sparseView(), target, VectorXcd::Unit(3, 1));
    EXPECT_NEAR(mode.sigma, 1e-8, 1e-14);
}

TEST(InterfaceSpectrum, SpectralHintsFindDipsBetweenCoarseSamples) {
    MatrixXcd C = MatrixXcd::Zero(4, 2), E = C;
    E.topRows(2).setIdentity();
    C(0, 0) = .81;
    C(1, 1) = .95;
    C(2, 0) = 1e-8;
    C(3, 1) = 2e-8;
    const auto coarse = search_interface_modes(C.sparseView(), E.sparseView(), 0, 1, 2, true, {}, {}, true);
    EXPECT_TRUE(coarse.minima.empty());
    const auto hinted = search_interface_modes(C.sparseView(), E.sparseView(), 0, 1, 2, true, {}, {}, true, true);
    ASSERT_EQ(hinted.minima.size(), 2);
    EXPECT_NEAR(hinted.minima[0].first, .81, 1e-12);
    EXPECT_NEAR(hinted.minima[1].first, .95, 1e-12);
    EXPECT_NEAR(hinted.minima[0].second, 1e-8, 1e-14);
    EXPECT_NEAR(hinted.minima[1].second, 2e-8, 1e-14);
}

TEST(InterfaceSpectrum, ExactNullspaceAndBoundaryMinimum) {
    MatrixXcd C = MatrixXcd::Zero(5, 3), E = C;
    E.topRows(3).setIdentity();
    C(1, 1) = 1; C(2, 2) = 2;
    const auto mode = interface_sparse_mode(C.sparseView(), E.sparseView(), 0);
    EXPECT_LT(mode.sigma, 1e-12);
    const auto zero = interface_sparse_mode(E.sparseView(), E.sparseView(), 1);
    EXPECT_DOUBLE_EQ(zero.sigma, 0);
    const auto search = search_interface_modes(C.sparseView(), E.sparseView(), -.2, -.1, 4);
    EXPECT_DOUBLE_EQ(search.best.z, -.1);
    EXPECT_EQ(search.samples.size(), 5);
    EXPECT_THROW(search_interface_modes(C.sparseView(), E.sparseView(), 1, 0, 5), std::invalid_argument);
}
