#!/usr/bin/env bash
# Build Project Chrono 9.0.1 C++ with Chrono::CRM (GPU SPH) support.
#
# Usage:
#   ASTROCOMPILE_ROOT=$(pwd) bash scripts/build_chrono_crm.sh [--dry-run]
set -eo pipefail

REPO_ROOT="${ASTROCOMPILE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CACHE_DIR="${ASTROCOMPILE_CACHE_DIR:-${REPO_ROOT}/.cache}"
CRM_ENV_DIR="${ASTROCOMPILE_CRM_ENV:-${CONDA_PREFIX:-${REPO_ROOT}/.envs/astrocompile_crm}}"
INSTALL_PREFIX="${ASTROCOMPILE_CHRONO_PREFIX:-${REPO_ROOT}/opt/chrono_crm}"
CUDA_ARCH="${ASTROCOMPILE_CUDA_ARCH:-89}"
BUILD_TMP="${CACHE_DIR}/tmp/chrono_crm_build"

mkdir -p "${CACHE_DIR}/tmp" "${INSTALL_PREFIX}"

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "[build_chrono_crm] DRY RUN"
  echo "  REPO_ROOT      = ${REPO_ROOT}"
  echo "  CRM_ENV_DIR    = ${CRM_ENV_DIR}"
  echo "  INSTALL_PREFIX = ${INSTALL_PREFIX}"
  echo "  CUDA_ARCH      = sm_${CUDA_ARCH}"
  echo "  BUILD_TMP      = ${BUILD_TMP}"
  exit 0
fi

rm -rf "${BUILD_TMP}"
mkdir -p "${BUILD_TMP}/src" "${BUILD_TMP}/build"

git clone --depth 1 --branch 9.0.1 https://github.com/projectchrono/chrono.git "${BUILD_TMP}/src"
git -C "${BUILD_TMP}/src" submodule update --init --recursive src/chrono_thirdparty/chpf

cmake -S "${BUILD_TMP}/src" -B "${BUILD_TMP}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DENABLE_MODULE_FSI=ON \
  -DENABLE_MODULE_VEHICLE=ON \
  -DENABLE_MODULE_VEHICLE_MODELS=ON \
  -DENABLE_MODULE_ROBOT=ON \
  -DBUILD_DEMOS=OFF \
  -DBUILD_TESTING=OFF

cmake --build "${BUILD_TMP}/build" -j "$(nproc)"
cmake --install "${BUILD_TMP}/build"
rm -rf "${BUILD_TMP}"
echo "[build_chrono_crm] Installed Chrono::CRM C++ libraries to ${INSTALL_PREFIX}"
