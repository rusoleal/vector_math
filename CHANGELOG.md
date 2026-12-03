# Changelog

## [Unreleased]

## [0.8.0] - 2026-12-03

### Added
- **Small dense linear solvers** in `linear_solvers.hpp` (included by `vector_math.hpp`), header-only, for `float` and `double`. Each comes in two forms: fixed size on `Mat<T,N,N>` / `Vec<T,N>` returning `std::optional` (so `Matrix3`, `Matrix4` and any `Mat<T,N,N>` work), and runtime size on caller-owned row-major buffers (`A[r*n + c]`) for systems whose size is only known at run time (e.g. a pose graph).
  - `choleskySolve` (symmetric positive definite; reads only the lower triangle), plus `choleskyDecompose` / `choleskySubstitute` to reuse a factor.
  - `ldltSolve` (symmetric, no square roots, no pivoting).
  - `luSolve` (general square, partial pivoting) and generic `inverted(Mat<T,N,N>)` / `invert(T*, n)`.
  - `symmetricEigen`: cyclic Jacobi; eigenvalues ascending, unit eigenvectors as columns (`SymmetricEigen::vector(i)`).
  - `symmetricPseudoSolve`: minimum-norm solve keeping only eigen-directions with λ ≥ tolerance·λmax, for ill-conditioned least squares (e.g. ICP against a single wall).
  - Requested by campello_scanner (contribution C1): 6×6 ICP normal equations, 3×3 plane fits, pose-graph solves.

## [0.7.0] - 2026-11-20

### Changed
- **WebAssembly builds use SIMD** (`-msimd128`), on by default: every browser with WebGPU supports it. The option `VECTOR_MATH_WASM_SIMD` turns it off. It applies to the library and is passed on to consumers (compile and link, so wasm-opt accepts the SIMD instructions).

---

## [0.6.1] - 2026-11-10

### Fixed
- **Emscripten builds.** Emscripten reports an x86 processor, so CMake added the AVX2 batch-transform source with `-mavx2 -mfma`, which wasm32 rejects. The x86 block is now skipped under Emscripten (the sources' x86 paths were already off there). Found building campello_renderer for WebGPU.

---

## [0.6.0] - 2026-08-19

### Fixed
- **`Matrix4::lookAt()` / `Matrix4d::lookAt()` / `Matrix4f::lookAt()` built a mirrored right axis** — the right/up axes were computed as `cross(up, forward)` / `cross(forward, right)`, the reverse operand order from the standard RH convention (`gluLookAt`, GLM, etc.). For the common "camera placed on +Z, looking at the origin" setup, this produced a right axis of world `-X` instead of `+X` — confirmed via a real render: geometry translated to world `+X` appeared on the *left* half of the frame, and single-sided (CCW-front) geometry near the origin was incorrectly backface-culled when paired with a standard `frontFace=ccw`/`cullMode=back` rasterizer state. All three implementations (generic `Matrix4<T>`, and the `Matrix4d`/`Matrix4f` SIMD overrides, which duplicate the same math) now use `cross(forward, up)` / `cross(right, forward)`, matching the standard convention.
  **This is a breaking change** for any caller relying on the old (mirrored) behavior for camera orientations other than the trivial `forward == +Z` case (which itself flips too — see below). Camera matrices built from an already-oriented transform (e.g. `Matrix4::inverted()` on a node's world matrix) are unaffected; only `lookAt()`'s own eye/target/up construction changes.
  - `Matrix4Float.LookAtAlongZAxis` / `Matrix4DoubleSIMD.LookAtAlongZAxis` (camera at the origin facing world `+Z`) updated: right axis is now `(-1,0,0)`, not `(1,0,0)` — facing `+Z` is a 180° turn from the now-canonical `-Z`-forward orientation, which swaps left/right.
  - Added `LookAtFacingNegativeZHasWorldRight` to all three test suites (`Matrix4Float`, `Matrix4DoubleSIMD`, `Matrix4FloatSIMD`) as a direct regression test for the real-world case this bug affected: camera on `+Z` looking at the origin must have world `+X` as its right axis.
  - Found and verified while investigating a DirectX backface-culling bug in a downstream renderer (`campello_renderer`'s `OffscreenRenderTest.ECSPathRendersToOffscreen`) — confirmed independently against this repo directly (not just the downstream symptom) via a standalone program computing `lookAt()`'s output and the resulting NDC coordinates for a translated object.

---

## [0.5.0] - 2026-07-18

### Added
- **AVX paths for double-precision SIMD types on x86/x64**: `Vector4d` now uses AVX for `operator+`, `operator-`, unary `operator-`, `operator*(scalar)`, `operator/(scalar)`, `dot()`, `min()`, `max()`, and `lerp()`. `Matrix4d` uses AVX for component-wise `operator+`, `operator-`, unary `operator-`, and `operator*(scalar)`. `Quaterniond` uses AVX2 for the Hamilton product `operator*`. These paths activate when the translation unit is compiled with AVX/AVX2 support (e.g. `-mavx`/`-mavx2` or `-DVECTOR_MATH_ENABLE_AVX2=ON`).
- **Runtime CPU feature helpers** in `common.hpp`: `cpuSupportsAVX()` and `cpuSupportsAVX2()` for consumers that want to query x86/x64 SIMD capabilities at runtime.
- **Batch matrix-vector transform with runtime SIMD dispatch**: new `transformVectors(const Matrix4f&, ...)` and `transformVectors(const Matrix4d&, ...)` functions in `batch_transform.hpp`. On x86/x64 they dispatch at runtime between a scalar TU and an AVX2+FMA TU compiled into `src/batch_transform_avx2.cpp`; on other platforms the scalar path is used. The AVX2 kernels transpose AoS input to SoA internally to process 8 `Vector4f` or 4 `Vector4d` per iteration.
- **Benchmarks** for `transformVectors` on `Vector4f` and `Vector4d`, plus a scalar baseline for comparison.
- **Unit tests** for batch transform correctness, empty input handling, and in-place transforms.

### Changed
- `vector_math/vector_math.hpp` now includes `vector_math/batch_transform.hpp`.
- **ARM NEON inline operators restricted to AArch64** — all single-precision NEON paths in `Vector2f`, `Vector3f`, `Vector4f`, `Matrix4f`, and `Quaternionf` now require `defined(__arm64__) || defined(__aarch64__)`. ARMv7 (`armeabi-v7a`) falls back to the scalar implementation, matching the existing double-precision behavior and preventing illegal-instruction crashes on CPUs without NEON or with only the 32-bit NEON subset.

---

## [0.4.0] - 2026-04-21

### Added
- **`Matrix4f::rotate(const Quaternion<float>&)`** — new static factory that builds a rotation matrix directly as `Matrix4f`, avoiding a temporary `Matrix4<float>` + cross-type copy. Used internally by the optimized `Matrix4f::compose` path.

### Fixed
- **`Matrix4f::compose` performance** — now uses the new native `Matrix4f::rotate()` instead of `Matrix4<float>::rotate()`, eliminating the cross-type temporary copy that made the SIMD compose path ~8× slower than necessary.
- **`Matrix4f * Vector4f` removed expensive transpose** — the SSE path used `_MM_TRANSPOSE4_PS` (8 shuffle instructions) before broadcasting vector components. Replaced with a thin forward to `Matrix4<float>::operator*(Vector4)`, letting the compiler auto-vectorize the four scalar dot-products. This produces faster code than hand-written SSE hadd on baseline x86/x64.
- **`Vector4f::dot` and `Vector2d::dot` removed hand-written SSE** — `_mm_hadd_ps` / `_mm_hadd_pd` have poor latency on many x86 cores; the compiler's auto-vectorization of the inherited scalar `dot()` outperforms the manual intrinsics by ~15–20%.
- **`Vector3f::cross` ARM NEON bug** — `vextq_f32` rotates all 4 lanes, which brought `w=0` into lane 2 (the z-component) because `Vector3f` stores `[x, y, z, 0]`. The z-component of the cross product was therefore always corrupted on AArch64. Fixed by rebuilding the exact `[y, z, x]` and `[z, x, y]` permutations with `vsetq_lane_f32` / `vgetq_lane_f32` after the `vextq_f32` rotation. This also fixes `Quaternionf::rotated`, which internally calls `Vector3f::cross`.

### Changed
- Benchmark suite now uses **per-iteration varying inputs** (small offset counters) for all factory and vector-operation benchmarks. This defeats compiler constant-folding that previously made scalar/generic paths appear artificially fast (< 1 ns) while SIMD intrinsics paths executed real instructions.

---

## [0.3.5] - 2026-04-07

### Fixed
- **`Matrix4f` ARMv7 build failure** — the ARM NEON paths in `matrix4f.hpp` used AArch64-only intrinsics (`vfmaq_laneq_f32`, `vpaddq_f32`) unconditionally for all ARM targets. Added `&& (defined(__arm64__) || defined(__aarch64__))` guards to both the matrix–matrix and matrix–vector multiply operators, mirroring the existing pattern in `matrix4d.hpp`. ARMv7 (`armeabi-v7a`) now falls back to the scalar implementation.

### Added
- **Android CI** — new `android-build` job in `cmake-multi-platform.yml` cross-compiles the library and test suite for all four Android ABIs (`armeabi-v7a`, `arm64-v8a`, `x86`, `x86_64`) in both `Release` and `Debug` using the NDK toolchain (`android-21`). Tests are compiled but not executed (no Android runtime on the host runner).

---

## [0.3.4] - 2026-03-18

### Fixed
- **`M_PI` still undeclared on MSVC in `test/main.cpp`** — `#define _USE_MATH_DEFINES` + `#include <cmath>` were placed *after* `#include <gtest/gtest.h>`, which pulls in `<cmath>` transitively before the define was seen. Moved the define and `<cmath>` above the gtest include so MSVC exposes `M_PI` before the include-guard prevents a second parse.

---

## [0.3.3] - 2026-03-18

### Fixed
- **`_USE_MATH_DEFINES` propagated to library headers** — `common.hpp` and `vec.hpp` now define `_USE_MATH_DEFINES` before `<cmath>` under `_WIN32`, so any consumer compiling on MSVC gets `M_PI` and other POSIX math constants without needing to set the macro themselves. Previously this guard was only applied in `test/main.cpp`.

---

## [0.3.2] - 2026-03-18

### Fixed
- **Windows CI (`M_PI` undeclared)** — added `#define _USE_MATH_DEFINES` before `<cmath>` under `_WIN32` so MSVC exposes `M_PI` and other POSIX math constants in `test/main.cpp`

---

## [0.3.1] - 2026-03-18

### Fixed
- **`Matrix4f` ARM NEON matrix–matrix multiply** — `this` rows and `rhs` rows were swapped in the accumulation loop, producing wrong results on AArch64 (Apple Silicon / `ubuntu-24.04-arm`). Fixed to match the x86 SSE logic: load `rhs` rows as vectors and broadcast scalars from each row of `this`.

---

## [0.3.0] - 2026-03-18

### Added
- **`Vector4d` SIMD arithmetic** — all operators now have AVX (x86) and NEON (AArch64) paths instead of falling back to the scalar `Vector4<double>` base class:
  - `operator+` / `operator-`: `_mm256_add/sub_pd` · `vaddq/vsubq_f64`
  - unary `operator-`: `_mm256_xor_pd` with sign-bit mask · `vnegq_f64`
  - `operator*(scalar)` / `operator/(scalar)`: `_mm256_mul/div_pd` · `vmulq_n_f64`
  - `dot()` (instance + static): AVX hadd trick (`_mm256_hadd_pd` + 128-bit extract) · `vpaddq_f64` + `vaddvq_f64`
- **`Matrix4d` SIMD add / subtract / negate / scalar-multiply** — new overrides replace the 16-element scalar loop with 4 AVX 256-bit ops (one per row) or 8 NEON 128-bit ops:
  - `operator+(Matrix4d)` / `operator-(Matrix4d)`: `_mm256_add/sub_pd` · `vaddq/vsubq_f64`
  - unary `operator-()`: `_mm256_xor_pd` · `vnegq_f64`
  - `operator*(double)`: `_mm256_mul_pd` + `_mm256_set1_pd` · `vmulq_n_f64`
- **FMA3 in `Matrix4d` mat×mat and mat×vec** (x86) — `mul + add` pairs replaced with `_mm256_fmadd_pd` when compiled with `-mfma` (`__FMA__` defined); reduces 7 instructions to 4 per accumulation step
- **`Matrix4f * Vector4f` ARM NEON** — previously fell back to scalar; now uses two `vpaddq_f32` passes to compute all four dot products simultaneously
- **`-mfma` compiler flag** added to the x86 CMake path (gcc/clang: `-mavx -mfma`; MSVC: `/arch:AVX2`)
- Benchmarks for all new operations: `BM_Vector4dSIMDAdd`, `BM_Vector4dSIMDScalarMultiply`, `BM_Vector4dSIMDDot`, `BM_Matrix4dSIMDAdd`, `BM_Matrix4dSIMDScalarMultiply`, `BM_Matrix4fByVectorGeneric`, with scalar and GLM baselines
- **AArch64 NEON** full implementation for `Matrix4d` matrix–matrix and matrix–vector multiply (`float64x2_t`, `vfmaq_f64`, `vpaddq_f64`)
- `Matrix4d::lookAt` optimized inline override — avoids generic `Vec<>` loop overhead and intermediate temporaries
- CMake **install support**: `GNUInstallDirs`, `CMakePackageConfigHelpers`, package config files (`vector_mathConfig.cmake`, `vector_mathConfigVersion.cmake`), and `INSTALL_INTERFACE` include paths
- Benchmark suite expanded: `Matrix4f`, `Matrix4d`, `Quaternion`, and GLM comparison benchmarks; removed dummy `BM_StringCreation`

### Changed
- `Matrix4d` and `Matrix4f` implementations moved from `.cpp` translation units to **header-only inline** methods — `src/matrix4d.cpp` and `src/matrix4f.cpp` removed
- `Matrix4::identity()` now returns a cached `static const` instance (computed once via IIFE) instead of allocating a local array on every call
- CI: added **`ubuntu-24.04-arm`** runner (AArch64 NEON coverage); added **Debug** build type alongside Release; `ctest` now runs with `--output-on-failure`

---

## [0.2.0] - 2026-03-17

### Added

**Vec\<T, N\> (base class)**
- `dot(rhs)` — instance and static dot product
- `operator*(const Vec&)` — component-wise (Hadamard) multiplication
- `distanceTo(other)` / `distanceToSquared(other)` — Euclidean distance
- `setZero()` / `setFrom(other)` — mutation helpers
- `absolute()` — in-place per-component `abs`
- `floor()` / `ceil()` / `round()` — in-place per-component rounding
- `clamp(min, max)` / `clamp(minVec, maxVec)` — scalar and per-component clamping
- `static min(a, b)` / `static max(a, b)` — component-wise min/max
- `static lerp(a, b, t)` — linear interpolation

**Vector2\<T\>**
- Named accessors `x()` / `y()` returning references
- `dot()` instance + static
- `cross(other)` — 2D scalar cross product
- `angleTo(other)` — unsigned angle in radians [0, π]
- `angleToSigned(other)` — signed angle in radians (-π, π]
- `reflect(normal)` / `reflected(normal)` — reflection about a normal
- Typed `operator+`, `-`, `*`, `/` overrides (return `Vector2` instead of `Vec`)

**Vector3\<T\>**
- Named accessors `x()` / `y()` / `z()` returning references
- `angleTo(other)` — unsigned angle in radians
- `angleToSigned(other, normal)` — signed angle with reference normal
- `reflect(normal)` / `reflected(normal)` — reflection about a normal
- `normalizeInto(out)` — normalized copy into an output parameter
- Typed `operator+`, `-`, `*`, `/` overrides (return `Vector3`)

**Vector4\<T\>**
- Named accessors `x()` / `y()` / `z()` / `w()` returning references
- `dot()` instance + static
- `setValues(x, y, z, w)` — convenience setter
- Typed operator overrides (return `Vector4`)

**Quaternion\<T\>**
- `static identity()` — no-rotation quaternion (0, 0, 0, 1)
- `static axisAngle(axis, angle)` — construct from axis-angle
- `static slerp(a, b, t)` — spherical linear interpolation
- `operator*` — Hamilton product (quaternion composition)
- `operator+` / `operator-` / unary `operator-` / `operator*(scalar)`
- `setAxisAngle(axis, angle)`
- `conjugate()` / `conjugated()`
- `inverse()` / `inverted()`
- `rotate(v&)` / `rotated(v)` — rotate a `Vector3` by this quaternion
- `axis()` — extract normalized rotation axis
- `angle()` — extract rotation angle in radians

**Matrix4\<T\>**
- `operator+` / `operator-` / unary `operator-`
- `trace()` — sum of diagonal elements
- `determinant()` — 4×4 determinant via cofactor expansion
- `invert()` — in-place inversion; returns `false` if singular
- `inverted()` — returns an inverted copy
- `getRow(i)` / `setRow(i, v)` — row access by index
- `getColumn(i)` / `setColumn(i, v)` — column access by index
- `getTranslation()` / `setTranslation(v)` — translation component
- `getScale()` — extract TRS scale factors (column lengths)
- `transform3(v)` — transform a point (w = 1, includes translation)
- `rotate3(v)` — transform a direction (w = 0, no translation)
- `static compose(translation, rotation, scale)` — build a TRS matrix

### Fixed
- `Matrix4::rotateZ` had identical code to `rotateY` (wrong column indices); corrected to rotate in the X–Y plane
- `Matrix4::rotateX`, `rotateY`, `rotateZ`: local variables `cos`/`sin` shadowed standard library functions; renamed to `cosA`/`sinA`

### Changed
- All public headers now carry Doxygen `///` documentation covering every class, constructor, operator, and method

---

## [0.1.0] - 2026-03-14

### Fixed
- `Matrix4d` AVX intrinsics: wrong register type `__m256` (8×float) replaced with `__m256d` (4×double) throughout
- `Matrix4d` matrix multiply: `_mm256_add_ps` typo corrected to `_mm256_add_pd`
- `Matrix4d` matrix-vector multiply: `_mm256_hadd_pd` reduction now correctly combines 128-bit lanes using `_mm256_extractf128_pd` + `_mm_add_pd`, fixing wrong results on x86/x64
- `Vec` `operator*(scalar, vec)`: friend declaration did not match external template definition, causing a linker error; fixed by defining it inline in the class body
- `Vec` `operator/(vec, scalar)`: declared as both a member and a free friend function, causing call ambiguity; removed the duplicate free function
- `Matrix4` `scale` and `perspective`: `Matrix4<T>(0)` was ambiguous between value and pointer constructor; fixed to `Matrix4<T>(DATA_TYPE(0))`
- `Matrix4` `ortho`: called non-existent `CreateOrthoOffCenter`; corrected to `orthoOffCenter`
- `Matrix4` `ortho`: passed width/height arguments to `orthoOffCenter` in wrong positions, causing `left == right` (division by zero); fixed argument order

### Added
- ARM NEON implementation for `Matrix4f` multiply (scalar fallback removed for float path)
- `Matrix4d` and `Matrix4f` SIMD-accelerated multiply operators
- `alignas(16)` on `Matrix4f` and `Vector4f` for correct SSE alignment
- `Matrix4` transpose operation
- Benchmarks with Release mode build support and GLM comparison

### Changed
- SIMD architecture detection consolidated in `common.hpp`

---

## [0.0.2] - prior

### Added
- Google Test and Google Benchmark integration via CMake FetchContent
- `Matrix4` benchmark suite
- GitHub Actions CI for Ubuntu, Windows, and macOS

### Fixed
- `cmath` include and SIMD conditional compilation

---

## [0.0.1] - initial release

- Generic `Vec<T, N>` and `Mat<T, R, C>` templates
- `Vector2`, `Vector3`, `Vector4`, `Matrix2`, `Matrix3`, `Matrix4` typed specializations
- `Quaternion<T>`
- CMake build system with C++17
