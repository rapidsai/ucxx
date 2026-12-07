#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Sourced by the libucxx/ucxx CI entry points in this directory: fetches the
# UCXX tree in openucx/ucx (bindings/ucxx) and changes into it, so that the
# entry points run the CI script of the same name from it. See ci/README.md
# and fetch_sources.sh.

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/fetch_sources.sh"

fetch_ucx_tree || exit 1
shim_version "${UCXX_SRC_VERSION}"
cd "${UCXX_SRC_DIR}" || exit 1
