#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Runs ci/test_wheel_distributed_ucxx.sh of the rapidsai/ucxx release branch against the libucxx/ucxx packages
# built from the UCXX tree in openucx/ucx, see ci/README.md.

set -euo pipefail

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/ucxx_distributed.sh"
exec ./ci/test_wheel_distributed_ucxx.sh "$@"
