#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Sourced by the distributed-ucxx CI entry points in this directory.
# distributed-ucxx is not part of the UCXX tree in openucx/ucx: it stays in
# rapidsai/ucxx. This fetches the rapidsai/ucxx release branch matching that
# tree and changes into it, so that the entry points run the CI script of the
# same name from it, against the libucxx/ucxx packages built from the UCXX
# tree in openucx/ucx. See ci/README.md and fetch_sources.sh.

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/fetch_sources.sh"

fetch_ucx_tree || exit 1
fetch_ucxx_distributed || exit 1
shim_version "${UCXX_DISTRIBUTED_VERSION}"
cd "${UCXX_DISTRIBUTED_DIR}" || exit 1
