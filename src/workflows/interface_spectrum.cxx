#include "workflows/interface_spectrum.h"
#include <Eigen/Eigenvalues>
#include <Eigen/SparseLU>
#include <Eigen/SparseCholesky>
#include <Spectra/HermEigsSolver.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <iterator>
#include <stdexcept>

namespace workflows {
namespace {
class SparseInverse {
    Eigen::SimplicialLDLT<SparseInterfaceMatrix> ldlt;
    Eigen::SparseLU<SparseInterfaceMatrix> lu;
    Eigen::Index n = 0;
    std::vector<SparseInterfaceMatrix::StorageIndex> outer, inner;
    bool use_ldlt = true, lu_analyzed = false;

public:
    using Scalar = std::complex<double>;
    void factorize(const SparseInterfaceMatrix& matrix) {
        // The numerical factors change with z, but the graph and fill-reducing
        // permutation usually do not. Check the pattern before reusing analysis.
        const bool same_pattern = matrix.rows() == n &&
            outer.size() == static_cast<std::size_t>(matrix.outerSize() + 1) &&
            inner.size() == static_cast<std::size_t>(matrix.nonZeros()) &&
            std::equal(outer.begin(), outer.end(), matrix.outerIndexPtr()) &&
            std::equal(inner.begin(), inner.end(), matrix.innerIndexPtr());
        if (!same_pattern) {
            n = matrix.rows();
            outer.assign(matrix.outerIndexPtr(), matrix.outerIndexPtr() + matrix.outerSize() + 1);
            inner.assign(matrix.innerIndexPtr(), matrix.innerIndexPtr() + matrix.nonZeros());
            ldlt.analyzePattern(matrix);
            lu_analyzed = false;
        }
        // H+tau*I is Hermitian positive definite in exact arithmetic. Its
        // Cholesky LDL* factors use one triangle and avoid general LU pivoting.
        ldlt.factorize(matrix);
        use_ldlt = ldlt.info() == Eigen::Success && ldlt.vectorD().allFinite() &&
            ldlt.vectorD().real().minCoeff() > 0;
        if (!use_ldlt) {
            // Retain the previous backend if roundoff prevents positive pivots.
            if (!lu_analyzed) { lu.analyzePattern(matrix); lu_analyzed = true; }
            lu.factorize(matrix);
            if (lu.info() != Eigen::Success)
                throw std::runtime_error("Sparse normal-matrix factorization failed; use --solver dense");
        }
    }
    Eigen::Index rows() const { return n; }
    Eigen::Index cols() const { return n; }
    void perform_op(const Scalar* input, Scalar* output) const {
        Eigen::Map<Eigen::VectorXcd> result(output, n);
        if (use_ldlt) result = ldlt.solve(Eigen::Map<const Eigen::VectorXcd>(input, n));
        else result = lu.solve(Eigen::Map<const Eigen::VectorXcd>(input, n));
        if (!result.allFinite())
            throw std::runtime_error("Non-finite sparse inverse solve; use --solver dense");
    }
};
}

SparseInterfaceMatrix interface_embedding(const InterfaceLayout& layout) {
    std::vector<Eigen::Triplet<std::complex<double>>> entries;
    if (layout.source_rows.size() != static_cast<std::size_t>(layout.cols))
        throw std::invalid_argument("Invalid interface embedding layout");
    for (Eigen::Index j = 0; j < layout.cols; ++j) {
        if (layout.source_rows[j] < 0 || layout.source_rows[j] >= layout.rows)
            throw std::invalid_argument("Invalid interface embedding row");
        entries.emplace_back(layout.source_rows[j], j, 1.0);
    }
    SparseInterfaceMatrix result(layout.rows, layout.cols);
    result.setFromTriplets(entries.begin(), entries.end());
    return result;
}

namespace {
InterfaceMode sparse_mode(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double z, const Eigen::VectorXcd& seed, SparseInverse& op) {
    if (C.rows() < C.cols() || C.cols() < 1 || C.rows() != E.rows() || C.cols() != E.cols() ||
        !std::isfinite(z) || (seed.size() && (seed.size() != C.cols() || !seed.allFinite() || seed.norm() == 0)))
        throw std::invalid_argument("Invalid sparse interface problem or seed");
    const SparseInterfaceMatrix A = C - z * E;
    InterfaceMode result;
    result.z = z;
    if (C.cols() == 1) {
        result.vector = Eigen::VectorXcd::Ones(1);
        result.sigma = A.norm();
        return result;
    }
    SparseInterfaceMatrix H = A.adjoint() * A;
    // A zero operator has no invertible normal matrix, but its answer is exact.
    if (H.norm() == 0) {
        result.vector = Eigen::VectorXcd::Unit(C.cols(), 0);
        return result;
    }
    // A tiny negative shift also permits exact nullspaces. It changes the inverse
    // eigenvalues, not the eigenvectors, and is never added to C or to reported z.
    const double regularizer = 8 * std::numeric_limits<double>::epsilon() * H.norm();
    SparseInterfaceMatrix inverse_matrix = H;
    for (Eigen::Index j = 0; j < H.cols(); ++j) inverse_matrix.coeffRef(j, j) += regularizer;
    inverse_matrix.makeCompressed();
    op.factorize(inverse_matrix);
    Spectra::HermEigsSolver<SparseInverse> eigs(op, 1, std::min<Eigen::Index>(24, C.cols()));
    if (seed.size()) {
        // A seed may be an exact eigenvector of a different branch. Retain a
        // deterministic component in other directions so Lanczos can find the minimum.
        Eigen::VectorXcd start = seed.normalized();
        for (Eigen::Index j = 0; j < start.size(); ++j)
            start[j] += 1e-3 / std::sqrt(double(start.size())) *
                std::complex<double>(std::sin(j + 1.0), std::cos(1.7 * (j + 1.0)));
        eigs.init(start.data());
    } else eigs.init();
    if (eigs.compute(Spectra::SortRule::LargestAlge, 1000, 1e-10) != 1 ||
        eigs.info() != Spectra::CompInfo::Successful)
        throw std::runtime_error("Sparse singular-vector iteration failed; use --solver dense");
    result.vector = eigs.eigenvectors(1).col(0).normalized();
    // Recover the inverse eigenvector with direct solves. This removes small
    // high-eigenvalue components introduced when Lanczos combines its basis,
    // especially when the inverse has a very large spectral range.
    for (int polish = 0; polish < 2; ++polish) {
        Eigen::VectorXcd polished(C.cols());
        op.perform_op(result.vector.data(), polished.data());
        result.vector = polished.normalized();
    }
    if (!result.vector.allFinite()) throw std::runtime_error("Non-finite sparse singular vector");
    result.sigma = (A * result.vector).norm();
    result.normal_residual = (H * result.vector - result.sigma * result.sigma * result.vector).norm();
    if (!std::isfinite(result.sigma) || result.normal_residual > 1e-7 * H.norm())
        throw std::runtime_error("Sparse singular-vector residual check failed; use --solver dense");
    return result;
}
}

InterfaceMode interface_sparse_mode(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double z, const Eigen::VectorXcd& seed) {
    SparseInverse op;
    return sparse_mode(C, E, z, seed, op);
}

InterfaceMode interface_dense_mode(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double z) {
    if (C.rows() < C.cols() || C.cols() < 1 || C.rows() != E.rows() || C.cols() != E.cols() || !std::isfinite(z))
        throw std::invalid_argument("Invalid dense interface problem");
    const Eigen::MatrixXcd A = C - z * E;
    Eigen::BDCSVD<Eigen::MatrixXcd> svd(A, Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite() || !svd.matrixV().allFinite())
        throw std::runtime_error("Dense interface SVD failed");
    InterfaceMode result;
    result.z = z;
    result.vector = svd.matrixV().col(C.cols() - 1);
    result.sigma = (A * result.vector).norm();
    result.normal_residual = (A.adjoint() * (A * result.vector) -
        result.sigma * result.sigma * result.vector).norm();
    return result;
}

InterfaceSearch search_interface_modes(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double lower, double upper, int intervals,
    bool refine, const Eigen::VectorXcd& seed,
    const std::function<void(const InterfaceMode&)>& on_sample, bool dense, bool spectral_hints) {
    if (!std::isfinite(lower) || !std::isfinite(upper) || upper <= lower || intervals < 1)
        throw std::invalid_argument("Require a finite increasing search interval and positive interval count");
    InterfaceSearch result;
    result.best.sigma = std::numeric_limits<double>::infinity();
    Eigen::VectorXcd current = seed;
    SparseInverse inverse;
    auto evaluate = [&](double z) {
        if (const auto found = result.samples.find(z); found != result.samples.end()) return found->second;
        auto mode = dense ? interface_dense_mode(C, E, z) : sparse_mode(C, E, z, current, inverse);
        current = mode.vector;
        result.samples.emplace(z, mode.sigma);
        if (mode.sigma < result.best.sigma) result.best = mode;
        if (on_sample) on_sample(mode);
        return mode.sigma;
    };
    for (int j = 0; j <= intervals; ++j)
        evaluate(std::lerp(lower, upper, double(j) / intervals));
    if (spectral_hints) {
        const Eigen::MatrixXcd source_block(E.adjoint() * C);
        const Eigen::ComplexEigenSolver<Eigen::MatrixXcd> eig(source_block, false);
        if (eig.info() == Eigen::Success) {
            std::vector<double> hints;
            for (const auto value : eig.eigenvalues())
                if (value.real() > lower && value.real() < upper) hints.push_back(value.real());
            std::sort(hints.begin(), hints.end());
            hints.erase(std::unique(hints.begin(), hints.end()), hints.end());
            for (std::size_t i = 0; i < hints.size(); ++i) {
                const double z = hints[i];
                const double left = i == 0 ? lower : hints[i - 1];
                const double right = i + 1 == hints.size() ? upper : hints[i + 1];
                // Sample on both sides so neighboring guesses can bracket separate dips.
                const double step = std::min({(upper - lower) / (8.0 * intervals),
                                              (z - left) / 4, (right - z) / 4});
                evaluate(z - step);
                evaluate(z);
                evaluate(z + step);
            }
        }
    }
    if (seed.size()) {
        if (seed.size() != C.cols() || !seed.allFinite() || seed.norm() == 0)
            throw std::invalid_argument("Invalid interface search seed");
        const Eigen::VectorXcd embedded = E * seed;
        const double hint = (embedded.dot(C * seed) / embedded.squaredNorm()).real();
        if (hint >= lower && hint <= upper) evaluate(hint);
    }
    struct Dip { double left, center, right; };
    std::vector<Dip> brackets;
    for (auto it = std::next(result.samples.begin()); std::next(it) != result.samples.end(); ++it)
        if (it->second <= std::prev(it)->second && it->second <= std::next(it)->second &&
            (it->second < std::prev(it)->second || it->second < std::next(it)->second))
            brackets.push_back({std::prev(it)->first, it->first, std::next(it)->first});
    constexpr double ratio = 0.6180339887498948482;
    // Absolute z resolution, without the sqrt(epsilon)*abs(z) floor of some
    // generic minimizers. The existing finite-patch residual need not be zero.
    const double tolerance = 64 * std::numeric_limits<double>::epsilon() *
        std::max({1.0, std::abs(lower), std::abs(upper)});
    for (auto [left, center, right] : brackets) {
        const auto first = result.samples.lower_bound(left);
        const auto last = result.samples.upper_bound(right);
        if (!refine) {
            result.minima.emplace_back(center, result.samples.at(center));
            continue;
        }
        double a = right - ratio * (right - left), b = left + ratio * (right - left);
        double fa = evaluate(a), fb = evaluate(b);
        for (int iteration = 0; iteration < 64 && right - left > tolerance; ++iteration) {
            if (fa < fb) {
                right = b; b = a; fb = fa;
                a = right - ratio * (right - left); fa = evaluate(a);
            } else {
                left = a; a = b; fa = fb;
                b = left + ratio * (right - left); fb = evaluate(b);
            }
        }
        const auto best = std::min_element(std::next(first), std::prev(last),
            [&](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second < y.second;
                return std::abs(x.first - center) < std::abs(y.first - center);
            });
        if (result.minima.empty() || result.minima.back().first != best->first)
            result.minima.emplace_back(best->first, best->second);
    }
    return result;
}
}
