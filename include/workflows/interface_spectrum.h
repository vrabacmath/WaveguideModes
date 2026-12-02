#pragma once

#include "workflows/periodic_interface_patch.h"
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace workflows {
using SparseInterfaceMatrix = Eigen::SparseMatrix<std::complex<double>>;

struct InterfaceMode {
    double z = 0, sigma = 0, normal_residual = 0;
    Eigen::VectorXcd vector;
};

// E embeds each source DOF into its matching physical output row.
SparseInterfaceMatrix interface_embedding(const InterfaceLayout& layout);

// Sparse shift-invert on (C-zE)^*(C-zE). Sigma is evaluated as ||(C-zE)v||,
// not the square root of a potentially inaccurate normal-matrix eigenvalue.
// Spectra uses sparse LDL* solves, with general LU as a fallback.
// Throws on failed factorization or iteration. Use dense SVD to verify very
// small minima: normal equations square the condition number.
InterfaceMode interface_sparse_mode(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double z, const Eigen::VectorXcd& seed = {});

// Direct SVD reference for the same rectangular problem.
InterfaceMode interface_dense_mode(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double z);

struct InterfaceSearch {
    InterfaceMode best;
    std::map<double, double> samples;
    std::vector<std::pair<double, double>> minima; // (z, sigma), one per resolved interior dip
};

// Sample intervals+1 grid points, optionally add the seed's Rayleigh shift,
// and, with spectral_hints, add real parts of eigenvalues of E^*C (E embeds
// orthonormal source columns). All hints are checked against the full residual.
// then refine every bracketed dip with bounded golden-section searches.
// Reuses the factorization's symbolic analysis and the previous singular vector
// between shifts; numerical factors are recomputed for each new z.
// This finds sampled branches; it cannot certify a global minimum between
// unresolved grid points. No evaluation leaves [lower,upper].
InterfaceSearch search_interface_modes(const SparseInterfaceMatrix& C,
    const SparseInterfaceMatrix& E, double lower, double upper, int intervals,
    bool refine = true, const Eigen::VectorXcd& seed = {},
    const std::function<void(const InterfaceMode&)>& on_sample = {}, bool dense = false,
    bool spectral_hints = false);
}
