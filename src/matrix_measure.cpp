#include "hex_crystal.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef WAVEGUIDE_HAS_LAPACK
extern "C" void zgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n,
                       std::complex<double>* a, const int* lda, double* s,
                       std::complex<double>* u, const int* ldu,
                       std::complex<double>* vt, const int* ldvt,
                       std::complex<double>* work, const int* lwork, double* rwork, int* info);
#endif

namespace {
VectorXd singular_values_of(const MatrixXcd& matrix, Eigen::Index min_count) {
    if (std::min(matrix.rows(), matrix.cols()) < min_count || !matrix.allFinite())
        throw std::invalid_argument("SVD requires a finite matrix with enough rows and columns");

#ifdef WAVEGUIDE_HAS_LAPACK
    if (std::max(matrix.rows(), matrix.cols()) > std::numeric_limits<int>::max())
        throw std::invalid_argument("Matrix dimensions exceed the LAPACK integer range");

    const int rows = static_cast<int>(matrix.rows());
    const int cols = static_cast<int>(matrix.cols());
    const int count = std::min(rows, cols);
    const int unused_stride = 1;
    const char no_vectors = 'N';
    MatrixXcd copy = matrix;
    VectorXd values(count);
    std::vector<double> real_work(5 * static_cast<std::size_t>(count));
    std::complex<double> unused_u, unused_vt, query;
    int info = 0;
    int work_size = -1;
    const auto compute = [&](std::complex<double>* work) {
        zgesvd_(&no_vectors, &no_vectors, &rows, &cols, copy.data(), &rows, values.data(),
                &unused_u, &unused_stride, &unused_vt, &unused_stride,
                work, &work_size, real_work.data(), &info);
    };
    compute(&query);
    if (info != 0 || !std::isfinite(query.real()) || query.real() < 1 ||
        query.real() > std::numeric_limits<int>::max())
        throw std::runtime_error("LAPACK zgesvd workspace query failed (info=" + std::to_string(info) + ")");
    work_size = static_cast<int>(query.real());
    std::vector<std::complex<double>> work(work_size);
    compute(work.data());
    if (info != 0 || !values.allFinite())
        throw std::runtime_error("LAPACK zgesvd failed (info=" + std::to_string(info) + ")");
    return values;
#else
    const Eigen::BDCSVD<MatrixXcd> svd(matrix);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("Eigen BDCSVD failed");
    return svd.singularValues();
#endif
}
}

MatrixMeasure measure_matrix(const MatrixXcd& matrix) {
    const VectorXd values = singular_values_of(matrix, 1);
    double log_abs_det = 0.;
    for (const double value : values)
        log_abs_det += std::log(std::max(value, std::numeric_limits<double>::min()));
    return {values(values.size() - 1), log_abs_det};
}

Vector3d last_3_sv(const MatrixXcd& matrix) {
    const VectorXd values = singular_values_of(matrix, 3);
    return values.tail<3>();
}
