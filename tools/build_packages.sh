#!/usr/bin/env bash
# Build universal Linux x86_64 release packages (Slim + Full × TGZ, DEB, RPM).
# Compiles the multi-arch CUDA fatbin once, verifies static dependency hygiene,
# and packages both Slim (host cuBLAS) and Full (bundled cuBLAS + cuBLASLt).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION=""
CUDA_ARCHS="${CUDA_ARCHS:-80;86;89;90;120}"
BUILD_DIR="${BUILD_DIR:-${SRC_DIR}/build_pkg}"
OUT_DIR="${OUT_DIR:-${SRC_DIR}/dist}"
FLAVORS="${FLAVORS:-slim full}"
GENERATORS="${GENERATORS:-TGZ;DEB;RPM}"
SKIP_TESTS=0
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --version <X.Y.Z>       Package version without leading 'v' (default: git tag or 0.3.1)
  --cuda-archs <list>     Semicolon-separated SM archs (default: "${CUDA_ARCHS}")
  --build-dir <dir>       CMake build directory (default: "${BUILD_DIR}")
  --out-dir <dir>         Output directory for packages + SHA256SUMS.txt (default: "${OUT_DIR}")
  --flavors <list>        Space-separated flavors: "slim", "full", or "slim full" (default: "${FLAVORS}")
  --generators <list>     Semicolon-separated CPack generators (default: "${GENERATORS}")
  --jobs <N>              Parallel build jobs (default: ${JOBS})
  --skip-tests            Skip building and running CPU GoogleTest suites
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)     VERSION="$2"; shift 2 ;;
    --cuda-archs)  CUDA_ARCHS="$2"; shift 2 ;;
    --build-dir)   BUILD_DIR="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --flavors)     FLAVORS="$2"; shift 2 ;;
    --generators)  GENERATORS="$2"; shift 2 ;;
    --jobs)        JOBS="$2"; shift 2 ;;
    --skip-tests)  SKIP_TESTS=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${VERSION}" ]]; then
  if git -C "${SRC_DIR}" describe --tags --abbrev=0 >/dev/null 2>&1; then
    VERSION="$(git -C "${SRC_DIR}" describe --tags --abbrev=0)"
  else
    VERSION="0.3.1"
  fi
fi
VERSION="${VERSION#v}"

# Resolve relative paths to absolute so cpack/cmake stay consistent.
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
mkdir -p "${BUILD_DIR}"
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"

BUILD_TESTS_FLAG="ON"
if [[ "${SKIP_TESTS}" -eq 1 ]]; then
  BUILD_TESTS_FLAG="OFF"
fi

echo "==> Building amperegen v${VERSION}"
echo "    Source:     ${SRC_DIR}"
echo "    Build dir:  ${BUILD_DIR}"
echo "    Out dir:    ${OUT_DIR}"
echo "    CUDA archs: ${CUDA_ARCHS}"
echo "    Flavors:    ${FLAVORS}"
echo "    Generators: ${GENERATORS}"
echo "    Jobs:       ${JOBS}"

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DAMPEREGEN_VERSION="${VERSION}" \
  -DAMPEREGEN_PORTABLE=ON \
  -DAMPEREGEN_STATIC_DEPS=ON \
  -DAMPEREGEN_STRIP_INSTALL=ON \
  -DAMPEREGEN_BUNDLE_CUDA=OFF \
  -DAMPEREGEN_BUILD_TESTS="${BUILD_TESTS_FLAG}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}"

TARGETS=(amperegen amperegen_test)
if [[ "${SKIP_TESTS}" -eq 0 ]]; then
  TARGETS+=(
    amperegen_unit_tests
    amperegen_bpe_detok_tests
    amperegen_tokenizer_tests
    amperegen_core_cpu_tests
  )
fi

ninja -C "${BUILD_DIR}" -j "${JOBS}" "${TARGETS[@]}"

if [[ "${SKIP_TESTS}" -eq 0 ]]; then
  echo "==> Running CPU GoogleTest suites"
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -L cpu
fi

echo "==> Verifying portable dynamic dependency hygiene"
FORBIDDEN_REGEX='libstdc\+\+|libgcc_s|libcudart|libpcre2|libutf8proc'
for bin in "${BUILD_DIR}/amperegen" "${BUILD_DIR}/amperegen_test"; do
  echo "--- DT_NEEDED for $(basename "${bin}") ---"
  NEEDED="$(readelf -d "${bin}" | grep '(NEEDED)' || true)"
  echo "${NEEDED}"
  if echo "${NEEDED}" | grep -Eq "${FORBIDDEN_REGEX}"; then
    echo "ERROR: Forbidden dynamic dependency found in ${bin}!" >&2
    exit 1
  fi
  MAX_GLIBC="$(objdump -T "${bin}" | grep -oE 'GLIBC_[0-9.]+' | sed 's/GLIBC_//' | sort -uV | tail -n 1 || true)"
  echo "Max GLIBC symbol version in $(basename "${bin}"): ${MAX_GLIBC:-none}"
  if [[ -n "${MAX_GLIBC}" ]] && [[ "$(printf '%s\n2.34\n' "${MAX_GLIBC}" | sort -V | tail -n 1)" != "2.34" ]]; then
    echo "ERROR: ${bin} requires GLIBC_${MAX_GLIBC} > 2.34 (breaks RHEL 9 / Rocky 9)" >&2
    exit 1
  fi
done

run_cpack_flavor() {
  local flavor="$1"
  local bundle_cuda="OFF"
  if [[ "${flavor}" == "full" ]]; then
    bundle_cuda="ON"
  elif [[ "${flavor}" != "slim" ]]; then
    echo "ERROR: Unknown flavor '${flavor}' (expected 'slim' or 'full')" >&2
    exit 1
  fi

  echo "==> Configuring CPack for flavor: ${flavor} (AMPEREGEN_BUNDLE_CUDA=${bundle_cuda})"
  cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -DAMPEREGEN_BUNDLE_CUDA="${bundle_cuda}" >/dev/null

  IFS=';' read -ra GEN_LIST <<< "${GENERATORS}"
  for gen in "${GEN_LIST[@]}"; do
    [[ -z "${gen}" ]] && continue
    echo "==> Packaging ${flavor} (${gen})"
    cpack --config "${BUILD_DIR}/CPackConfig.cmake" -G "${gen}" -B "${OUT_DIR}"
    rm -rf "${OUT_DIR}/_CPack_Packages"
  done
}

for flavor in ${FLAVORS}; do
  run_cpack_flavor "${flavor}"
done

echo "==> Generating SHA256SUMS.txt"
(
  cd "${OUT_DIR}"
  rm -f SHA256SUMS.txt
  shopt -s nullglob
  FILES=(amperegen*.tar.gz amperegen*.deb amperegen*.rpm)
  if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "ERROR: No package files generated in ${OUT_DIR}" >&2
    exit 1
  fi
  IFS=$'\n' SORTED=($(printf '%s\n' "${FILES[@]}" | sort))
  unset IFS
  sha256sum "${SORTED[@]}" > SHA256SUMS.txt
  ls -lh "${SORTED[@]}" SHA256SUMS.txt
  echo "--- SHA256SUMS.txt ---"
  cat SHA256SUMS.txt
)
