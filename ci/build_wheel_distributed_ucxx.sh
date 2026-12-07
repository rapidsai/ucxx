#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Runs ci/build_wheel_distributed_ucxx.sh of the rapidsai/ucxx release branch, see
# ci/README.md. The workflow sources this script, so that one is sourced as
# well: the RAPIDS_PACKAGE_NAME it exports has to reach the workflow.

set -euo pipefail

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/ucxx_distributed.sh"
source ./ci/build_wheel_distributed_ucxx.sh
