#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <vector_math/mat.hpp>

/// @file linear_solvers.hpp
/// @brief Small dense linear algebra: Cholesky, LDLᵀ and LU solves, generic
/// inverse, symmetric eigen-decomposition (Jacobi) and a truncated
/// (pseudo-inverse) symmetric solve.
///
/// Two forms of every routine:
/// - **Fixed size** on `Mat<T,N,N>` / `Vec<T,N>`, returning `std::optional`
///   (empty when the matrix is singular or not positive definite).
/// - **Runtime size** on caller buffers: `A` is `n×n` row-major
///   (`A[r*n + c]`), right-hand sides and results are length `n`. They work in
///   place and return `false` on failure (buffers are then unspecified).
///
/// Intended for small systems (ICP normal equations, QEF, plane fits, pose
/// graphs of a few hundred unknowns): O(n³), no blocking, no sparsity.

namespace systems::leal::vector_math {

    namespace detail {

        template <class T>
        T maxAbsDiagonal(const T* A, uint32_t n) {
            T m = T(0);
            for (uint32_t i = 0; i < n; ++i) m = std::max(m, std::abs(A[i * n + i]));
            return m;
        }

        template <class T>
        T maxAbs(const T* A, uint32_t n) {
            T m = T(0);
            for (uint32_t i = 0; i < n * n; ++i) m = std::max(m, std::abs(A[i]));
            return m;
        }

        /// LU with partial pivoting in place (L unit lower, U upper);
        /// `pivots[i]` is the row swapped into row i.
        template <class T>
        bool luDecompose(T* A, uint32_t n, uint32_t* pivots) {
            const T tolerance = T(n) * std::numeric_limits<T>::epsilon() * maxAbs(A, n);
            for (uint32_t c = 0; c < n; ++c) {
                uint32_t p = c;
                for (uint32_t r = c + 1; r < n; ++r)
                    if (std::abs(A[r * n + c]) > std::abs(A[p * n + c])) p = r;
                pivots[c] = p;
                if (!(std::abs(A[p * n + c]) > tolerance)) return false;
                if (p != c)
                    for (uint32_t k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]);
                const T inv = T(1) / A[c * n + c];
                for (uint32_t r = c + 1; r < n; ++r) {
                    const T f = A[r * n + c] * inv;
                    A[r * n + c] = f;
                    if (f == T(0)) continue;
                    for (uint32_t k = c + 1; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
                }
            }
            return true;
        }

        /// Solves with a factor from luDecompose; `b` becomes x.
        template <class T>
        void luSubstitute(const T* LU, uint32_t n, const uint32_t* pivots, T* b) {
            for (uint32_t c = 0; c < n; ++c)
                if (pivots[c] != c) std::swap(b[c], b[pivots[c]]);
            for (uint32_t r = 1; r < n; ++r) {
                T v = b[r];
                for (uint32_t k = 0; k < r; ++k) v -= LU[r * n + k] * b[k];
                b[r] = v;
            }
            for (uint32_t r = n; r-- > 0;) {
                T v = b[r];
                for (uint32_t k = r + 1; k < n; ++k) v -= LU[r * n + k] * b[k];
                b[r] = v / LU[r * n + r];
            }
        }

        /// Inverse from an LU factor into `out` (row-major), one column at a time.
        template <class T>
        void luInverse(const T* LU, uint32_t n, const uint32_t* pivots, T* out, T* column) {
            for (uint32_t c = 0; c < n; ++c) {
                for (uint32_t r = 0; r < n; ++r) column[r] = r == c ? T(1) : T(0);
                luSubstitute(LU, n, pivots, column);
                for (uint32_t r = 0; r < n; ++r) out[r * n + c] = column[r];
            }
        }

        /// Cyclic Jacobi on a symmetric matrix (A is overwritten: it ends
        /// diagonal). Eigenvalues ascending in `values`; matching unit
        /// eigenvectors as the columns of `vectors` (row-major n×n).
        template <class T>
        void jacobiEigen(T* A, uint32_t n, T* values, T* vectors) {
            for (uint32_t r = 0; r < n; ++r)
                for (uint32_t c = 0; c < n; ++c) vectors[r * n + c] = r == c ? T(1) : T(0);

            T frobenius2 = T(0);
            for (uint32_t i = 0; i < n * n; ++i) frobenius2 += A[i] * A[i];
            const T eps = std::numeric_limits<T>::epsilon();
            const T stop = eps * eps * frobenius2;

            constexpr int kMaxSweeps = 64;
            for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
                T off = T(0);
                for (uint32_t r = 0; r < n; ++r)
                    for (uint32_t c = r + 1; c < n; ++c) off += A[r * n + c] * A[r * n + c];
                if (!(off > stop)) break;

                for (uint32_t p = 0; p < n; ++p) {
                    for (uint32_t q = p + 1; q < n; ++q) {
                        const T apq = A[p * n + q];
                        if (apq == T(0)) continue;
                        const T theta = (A[q * n + q] - A[p * n + p]) / (T(2) * apq);
                        const T t = (theta >= T(0) ? T(1) : T(-1)) / (std::abs(theta) + std::sqrt(theta * theta + T(1)));
                        const T c = T(1) / std::sqrt(t * t + T(1));
                        const T s = t * c;
                        for (uint32_t k = 0; k < n; ++k) {  // A J
                            const T akp = A[k * n + p], akq = A[k * n + q];
                            A[k * n + p] = c * akp - s * akq;
                            A[k * n + q] = s * akp + c * akq;
                        }
                        for (uint32_t k = 0; k < n; ++k) {  // Jᵀ (A J)
                            const T apk = A[p * n + k], aqk = A[q * n + k];
                            A[p * n + k] = c * apk - s * aqk;
                            A[q * n + k] = s * apk + c * aqk;
                        }
                        for (uint32_t k = 0; k < n; ++k) {  // V J
                            const T vkp = vectors[k * n + p], vkq = vectors[k * n + q];
                            vectors[k * n + p] = c * vkp - s * vkq;
                            vectors[k * n + q] = s * vkp + c * vkq;
                        }
                    }
                }
            }

            for (uint32_t i = 0; i < n; ++i) values[i] = A[i * n + i];
            // Ascending order (selection sort; n is small), columns follow.
            for (uint32_t i = 0; i + 1 < n; ++i) {
                uint32_t m = i;
                for (uint32_t j = i + 1; j < n; ++j)
                    if (values[j] < values[m]) m = j;
                if (m == i) continue;
                std::swap(values[i], values[m]);
                for (uint32_t k = 0; k < n; ++k) std::swap(vectors[k * n + i], vectors[k * n + m]);
            }
        }

        /// x = Σ over eigenpairs with λ ≥ relativeTolerance·λmax of (vᵀb / λ) v.
        template <class T>
        bool pseudoSubstitute(const T* values, const T* vectors, uint32_t n, const T* b, T relativeTolerance, T* x) {
            T largest = T(0);
            for (uint32_t i = 0; i < n; ++i) largest = std::max(largest, values[i]);
            if (!(largest > T(0))) return false;
            const T keep = relativeTolerance * largest;
            for (uint32_t i = 0; i < n; ++i) x[i] = T(0);
            for (uint32_t e = 0; e < n; ++e) {
                if (!(values[e] > T(0)) || values[e] < keep) continue;
                T projection = T(0);
                for (uint32_t k = 0; k < n; ++k) projection += vectors[k * n + e] * b[k];
                const T scale = projection / values[e];
                for (uint32_t k = 0; k < n; ++k) x[k] += scale * vectors[k * n + e];
            }
            return true;
        }

    }  // namespace detail

    // ── Runtime size ─────────────────────────────────────────────────────────

    /// Cholesky factorization A = L Lᵀ in place: the lower triangle of `A`
    /// becomes L (the strict upper triangle is left untouched; only the lower
    /// triangle of A is read). False unless A is symmetric positive definite.
    template <class T>
    bool choleskyDecompose(T* A, uint32_t n) {
        for (uint32_t j = 0; j < n; ++j) {
            T d = A[j * n + j];
            for (uint32_t k = 0; k < j; ++k) d -= A[j * n + k] * A[j * n + k];
            if (!(d > T(0))) return false;
            const T l = std::sqrt(d);
            A[j * n + j] = l;
            const T inv = T(1) / l;
            for (uint32_t i = j + 1; i < n; ++i) {
                T v = A[i * n + j];
                for (uint32_t k = 0; k < j; ++k) v -= A[i * n + k] * A[j * n + k];
                A[i * n + j] = v * inv;
            }
        }
        return true;
    }

    /// Solves L Lᵀ x = b with a factor from choleskyDecompose; `b` becomes x.
    template <class T>
    void choleskySubstitute(const T* L, uint32_t n, T* b) {
        for (uint32_t r = 0; r < n; ++r) {
            T v = b[r];
            for (uint32_t k = 0; k < r; ++k) v -= L[r * n + k] * b[k];
            b[r] = v / L[r * n + r];
        }
        for (uint32_t r = n; r-- > 0;) {
            T v = b[r];
            for (uint32_t k = r + 1; k < n; ++k) v -= L[k * n + r] * b[k];
            b[r] = v / L[r * n + r];
        }
    }

    /// Solves A x = b for symmetric positive definite A. `A` is overwritten
    /// with its Cholesky factor, `b` with x. False if A is not SPD.
    template <class T>
    bool choleskySolve(T* A, T* b, uint32_t n) {
        if (!choleskyDecompose(A, n)) return false;
        choleskySubstitute(A, n, b);
        return true;
    }

    /// Solves A x = b for symmetric A with an LDLᵀ factorization (no square
    /// roots, no pivoting): works for positive semi-definite-looking and some
    /// indefinite systems as long as no pivot vanishes. `A` is overwritten
    /// (strict lower = L, diagonal = D), `b` with x.
    template <class T>
    bool ldltSolve(T* A, T* b, uint32_t n) {
        const T tolerance = T(n) * std::numeric_limits<T>::epsilon() * detail::maxAbsDiagonal(A, n);
        for (uint32_t j = 0; j < n; ++j) {
            T d = A[j * n + j];
            for (uint32_t k = 0; k < j; ++k) d -= A[j * n + k] * A[j * n + k] * A[k * n + k];
            if (!(std::abs(d) > tolerance)) return false;
            A[j * n + j] = d;
            for (uint32_t i = j + 1; i < n; ++i) {
                T v = A[i * n + j];
                for (uint32_t k = 0; k < j; ++k) v -= A[i * n + k] * A[j * n + k] * A[k * n + k];
                A[i * n + j] = v / d;
            }
        }
        for (uint32_t r = 0; r < n; ++r) {  // L z = b
            T v = b[r];
            for (uint32_t k = 0; k < r; ++k) v -= A[r * n + k] * b[k];
            b[r] = v;
        }
        for (uint32_t r = 0; r < n; ++r) b[r] /= A[r * n + r];  // D y = z
        for (uint32_t r = n; r-- > 0;) {  // Lᵀ x = y
            T v = b[r];
            for (uint32_t k = r + 1; k < n; ++k) v -= A[k * n + r] * b[k];
            b[r] = v;
        }
        return true;
    }

    /// Solves A x = b for a general square A (LU with partial pivoting).
    /// `A` is overwritten with its LU factor, `b` with x. False if singular.
    template <class T>
    bool luSolve(T* A, T* b, uint32_t n) {
        std::vector<uint32_t> pivots(n);
        if (!detail::luDecompose(A, n, pivots.data())) return false;
        detail::luSubstitute(A, n, pivots.data(), b);
        return true;
    }

    /// Inverts a general square A in place (LU with partial pivoting).
    /// False if singular (A is then unspecified).
    template <class T>
    bool invert(T* A, uint32_t n) {
        std::vector<T> lu(A, A + size_t(n) * n);
        std::vector<uint32_t> pivots(n);
        std::vector<T> column(n);
        if (!detail::luDecompose(lu.data(), n, pivots.data())) return false;
        detail::luInverse(lu.data(), n, pivots.data(), A, column.data());
        return true;
    }

    /// Eigen-decomposition of a symmetric A (cyclic Jacobi). `A` is
    /// overwritten. Eigenvalues ascending in `values` (length n); unit
    /// eigenvectors as the columns of `vectors` (n×n row-major), so
    /// A = V diag(values) Vᵀ.
    template <class T>
    void symmetricEigen(T* A, uint32_t n, T* values, T* vectors) {
        detail::jacobiEigen(A, n, values, vectors);
    }

    /// Minimum-norm solve of A x = b for symmetric positive semi-definite A,
    /// keeping only the eigen-directions with λ ≥ relativeTolerance·λmax:
    /// along the others x has no component, instead of an amplified one.
    /// This is what an ill-conditioned least-squares problem (e.g. ICP on a
    /// single wall, which can slide along it) wants. `A` is overwritten.
    /// False if A has no positive eigenvalue.
    template <class T>
    bool symmetricPseudoSolve(T* A, const T* b, uint32_t n, T relativeTolerance, T* x) {
        std::vector<T> values(n), vectors(size_t(n) * n);
        detail::jacobiEigen(A, n, values.data(), vectors.data());
        return detail::pseudoSubstitute(values.data(), vectors.data(), n, b, relativeTolerance, x);
    }

    // ── Fixed size ───────────────────────────────────────────────────────────

    /// Result of symmetricEigen: A = vectors · diag(values) · vectorsᵀ.
    template <class T, uint32_t N>
    struct SymmetricEigen {
        Vec<T, N> values;     ///< Eigenvalues, ascending.
        Mat<T, N, N> vectors; ///< Unit eigenvectors as columns, in the order of `values`.

        /// Eigenvector @p i (a column of `vectors`).
        Vec<T, N> vector(uint32_t i) const {
            Vec<T, N> v;
            for (uint32_t k = 0; k < N; ++k) v.data[k] = vectors.data[k * N + i];
            return v;
        }
    };

    /// Solves A x = b for symmetric positive definite A (Cholesky). Empty if
    /// A is not SPD. Only the lower triangle of A is read.
    template <class T, uint32_t N>
    std::optional<Vec<T, N>> choleskySolve(const Mat<T, N, N>& A, const Vec<T, N>& b) {
        Mat<T, N, N> a = A;
        Vec<T, N> x = b;
        if (!choleskySolve(a.data, x.data, N)) return std::nullopt;
        return x;
    }

    /// Solves A x = b for symmetric A (LDLᵀ, no pivoting). Empty if a pivot vanishes.
    template <class T, uint32_t N>
    std::optional<Vec<T, N>> ldltSolve(const Mat<T, N, N>& A, const Vec<T, N>& b) {
        Mat<T, N, N> a = A;
        Vec<T, N> x = b;
        if (!ldltSolve(a.data, x.data, N)) return std::nullopt;
        return x;
    }

    /// Solves A x = b for a general square A (LU, partial pivoting). Empty if singular.
    template <class T, uint32_t N>
    std::optional<Vec<T, N>> luSolve(const Mat<T, N, N>& A, const Vec<T, N>& b) {
        Mat<T, N, N> a = A;
        Vec<T, N> x = b;
        std::array<uint32_t, N> pivots;
        if (!detail::luDecompose(a.data, N, pivots.data())) return std::nullopt;
        detail::luSubstitute(a.data, N, pivots.data(), x.data);
        return x;
    }

    /// Inverse of a general square A (LU, partial pivoting). Empty if singular.
    template <class T, uint32_t N>
    std::optional<Mat<T, N, N>> inverted(const Mat<T, N, N>& A) {
        Mat<T, N, N> lu = A, out;
        std::array<uint32_t, N> pivots;
        std::array<T, N> column;
        if (!detail::luDecompose(lu.data, N, pivots.data())) return std::nullopt;
        detail::luInverse(lu.data, N, pivots.data(), out.data, column.data());
        return out;
    }

    /// Eigen-decomposition of a symmetric A (cyclic Jacobi).
    template <class T, uint32_t N>
    SymmetricEigen<T, N> symmetricEigen(const Mat<T, N, N>& A) {
        Mat<T, N, N> a = A;
        SymmetricEigen<T, N> result;
        detail::jacobiEigen(a.data, N, result.values.data, result.vectors.data);
        return result;
    }

    /// Minimum-norm solve of A x = b for symmetric PSD A, ignoring
    /// eigen-directions with λ < relativeTolerance·λmax (see the runtime-size
    /// overload). Empty if A has no positive eigenvalue.
    template <class T, uint32_t N>
    std::optional<Vec<T, N>> symmetricPseudoSolve(const Mat<T, N, N>& A, const Vec<T, N>& b, T relativeTolerance) {
        const SymmetricEigen<T, N> e = symmetricEigen(A);
        Vec<T, N> x;
        if (!detail::pseudoSubstitute(e.values.data, e.vectors.data, N, b.data, relativeTolerance, x.data))
            return std::nullopt;
        return x;
    }

}  // namespace systems::leal::vector_math
