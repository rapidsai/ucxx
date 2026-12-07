#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Builds the distributed-ucxx conda package of the rapidsai/ucxx release branch into
# RAPIDS_CONDA_BLD_OUTPUT_DIR, next to the ucxx packages built from the UCXX
# tree in openucx/ucx, like conda/recipes/ucxx of rapidsai/ucxx does. Run by
# build_python.sh after those; see ci/README.md.

set -euo pipefail

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/ucxx_distributed.sh"
source rapids-datetime-string

rapids-logger "Begin distributed-ucxx build"

CPP_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_cpp libucxx ucxx --cuda "$RAPIDS_CUDA_VERSION")")

UCXX_PACKAGE_VERSION=$(rapids-generate-version)
RAPIDS_PACKAGE_DEPENDENCY=$(sed -E -e 's/^([0-9]+\.)0?([1-9][0-9]?)\.[0-9]+$/\1\2.*/' RAPIDS_VERSION)
UCXX_UCXX_DEPENDENCY="$(cut -d. -f1,2 <<< "${UCXX_SRC_VERSION}").*"
UCXX_DISTRIBUTED_HEAD_REV=$(git rev-parse --short=8 HEAD)
export UCXX_PACKAGE_VERSION RAPIDS_PACKAGE_DEPENDENCY UCXX_UCXX_DEPENDENCY UCXX_DISTRIBUTED_HEAD_REV UCXX_DISTRIBUTED_DIR

# populates `RATTLER_CHANNELS` array
source rapids-rattler-channel-string

# The output directory first: it holds the ucxx packages built from the UCXX
# tree, which have to win over the ones of rapidsai/ucxx in the nightly
# channel.
rattler-build build \
    --recipe "${UCXX_NIGHTLY_DIR}/conda/recipes/distributed-ucxx" \
    --experimental \
    --no-build-id \
    --output-dir "$RAPIDS_CONDA_BLD_OUTPUT_DIR" \
    -c "${RAPIDS_CONDA_BLD_OUTPUT_DIR}" \
    -c "${CPP_CHANNEL}" \
    "${RATTLER_CHANNELS[@]}"

# See https://github.com/prefix-dev/rattler-build/issues/1424
rm -rf "$RAPIDS_CONDA_BLD_OUTPUT_DIR"/build_cache
