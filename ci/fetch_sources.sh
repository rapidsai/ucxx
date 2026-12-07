#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Sourced by ucx_bindings.sh and ucxx_distributed.sh. This branch holds no UCXX
# code: the CI fetches the UCXX tree in openucx/ucx (bindings/ucxx) for libucxx
# and ucxx, and the matching release branch of rapidsai/ucxx for
# distributed-ucxx. See ci/README.md.
#
# Env (all optional):
#   UCXX_UCX_REPOSITORY   UCX repository (default: openucx/ucx)
#   UCXX_UCX_REF          ref of it (default: master)
#   UCXX_UCX_SRC_DIR      UCX checkout (default: ${TMPDIR:-/tmp}/ucx-src)
#   UCXX_DISTRIBUTED_REPOSITORY  repository for distributed-ucxx
#                         (default: rapidsai/ucxx)
#   UCXX_DISTRIBUTED_REF  ref of it (default: release/<major.minor of VERSION>,
#                         the release of the UCXX tree in openucx/ucx)
#   UCXX_DISTRIBUTED_SRC_DIR  its checkout
#                         (default: ${TMPDIR:-/tmp}/ucxx-distributed-src)
#   UCXX_SOURCES_DATE     YYYY-MM-DD: use the last commit of each ref before
#                         00:00 UTC of that day instead of its tip (default:
#                         the date of the nightly run, RAPIDS_NIGHTLY_DATE)
# A checkout directory that already holds a git checkout is used as is.

# Sets variables for the scripts sourcing it.
# shellcheck disable=SC2034

UCXX_UCX_REPOSITORY="${UCXX_UCX_REPOSITORY:-https://github.com/openucx/ucx}"
UCXX_UCX_REF="${UCXX_UCX_REF:-master}"
UCXX_UCX_SRC_DIR="${UCXX_UCX_SRC_DIR:-${TMPDIR:-/tmp}/ucx-src}"
# The build and the test runs of a nightly start hours apart: the date makes
# them all use the same commits.
UCXX_SOURCES_DATE="${UCXX_SOURCES_DATE:-${RAPIDS_NIGHTLY_DATE:-}}"

# History fetched first to find the commit before UCXX_SOURCES_DATE; the whole
# history is fetched if there is none in that window.
UCXX_SOURCES_HISTORY_DAYS=30

# This (nightly) branch. Its VERSION and RAPIDS_VERSION are the ones of the
# UCXX tree in openucx/ucx it targets: bump them, the RAPIDS version of the
# workflows and of the CI images when that tree moves (see ci/README.md).
UCXX_NIGHTLY_DIR="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
UCXX_NIGHTLY_VERSION="$(head -n 1 "${UCXX_NIGHTLY_DIR}/VERSION")"
UCXX_NIGHTLY_RAPIDS_VERSION="$(head -n 1 "${UCXX_NIGHTLY_DIR}/RAPIDS_VERSION")"

UCXX_DISTRIBUTED_REPOSITORY="${UCXX_DISTRIBUTED_REPOSITORY:-https://github.com/rapidsai/ucxx}"
UCXX_DISTRIBUTED_REF="${UCXX_DISTRIBUTED_REF:-release/$(cut -d. -f1,2 <<< "${UCXX_NIGHTLY_VERSION}")}"
UCXX_DISTRIBUTED_SRC_DIR="${UCXX_DISTRIBUTED_SRC_DIR:-${TMPDIR:-/tmp}/ucxx-distributed-src}"

if [[ -n "${UCXX_SOURCES_DATE}" && ! "${UCXX_SOURCES_DATE}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "ERROR: UCXX_SOURCES_DATE must be YYYY-MM-DD, got '${UCXX_SOURCES_DATE}'" >&2
  exit 1
fi

# Whether $1 is the top of a git checkout with a commit, not just a directory
# inside another repository or one left over by a failed fetch.
_has_checkout() {
  [[ -d "$1" ]] &&
    [[ "$(git -C "$1" rev-parse --show-toplevel 2> /dev/null)" == "$(realpath "$1")" ]] &&
    git -C "$1" rev-parse -q --verify HEAD > /dev/null
}

# _git_fetch_retry DIR ARGS...: git fetch with retries.
_git_fetch_retry() {
  local dir=$1 attempt
  shift
  for attempt in 1 2 3 4 5; do
    git -C "${dir}" fetch -q "$@" && return 0
    sleep $((attempt * 10))
  done
  return 1
}

# fetch_source REPOSITORY REF DIR: check out REF of REPOSITORY in DIR, at the
# last commit before UCXX_SOURCES_DATE if set.
fetch_source() {
  local repository=$1 ref=$2 dir=$3 commit="" since

  if _has_checkout "${dir}"; then
    echo "Using the existing checkout at ${dir}"
  else
    echo "Fetching ${ref} from ${repository} into ${dir}"
    git init -q "${dir}" || return 1
    if [[ -z "${UCXX_SOURCES_DATE}" ]]; then
      _git_fetch_retry "${dir}" --depth 1 "${repository}" "${ref}" || {
        echo "ERROR: failed to fetch ${ref} from ${repository}" >&2
        return 1
      }
      commit=FETCH_HEAD
    else
      since="$(date -u -d "${UCXX_SOURCES_DATE} -${UCXX_SOURCES_HISTORY_DAYS} days" +%F)" || return 1
      # Fails if there's no commit in the window: fall back to the whole history.
      if git -C "${dir}" fetch -q --shallow-since="${since}" "${repository}" "${ref}" 2> /dev/null; then
        commit="$(git -C "${dir}" rev-list -1 --first-parent \
                    --before="${UCXX_SOURCES_DATE} 00:00:00 +0000" FETCH_HEAD)"
      fi
      if [[ -z "${commit}" ]]; then
        echo "No commit of ${ref} in the ${UCXX_SOURCES_HISTORY_DAYS} days before ${UCXX_SOURCES_DATE}, fetching its whole history"
        if [[ -f "$(git -C "${dir}" rev-parse --git-dir)/shallow" ]]; then
          _git_fetch_retry "${dir}" --unshallow "${repository}" "${ref}"
        else
          _git_fetch_retry "${dir}" "${repository}" "${ref}"
        fi || {
          echo "ERROR: failed to fetch ${ref} from ${repository}" >&2
          return 1
        }
        commit="$(git -C "${dir}" rev-list -1 --first-parent \
                    --before="${UCXX_SOURCES_DATE} 00:00:00 +0000" FETCH_HEAD)"
        if [[ -z "${commit}" ]]; then
          echo "ERROR: no commit of ${ref} in ${repository} before ${UCXX_SOURCES_DATE}" >&2
          return 1
        fi
      fi
    fi
    git -C "${dir}" -c advice.detachedHead=false checkout -q "${commit}" || return 1
  fi
  echo "Source: ${repository} ${ref}${UCXX_SOURCES_DATE:+ before ${UCXX_SOURCES_DATE}}: $(git -C "${dir}" log -1 --format='%H (%cI)')"
}

# _committed_file DIR FILE: first line of FILE in DIR as committed. The build
# scripts overwrite VERSION in the checkout, which may be reused.
_committed_file() {
  git -C "$1" show "HEAD:./$2" 2> /dev/null | head -n 1
}

# _check_versions NAME DIR: whether VERSION and RAPIDS_VERSION of DIR are the
# ones this branch targets.
_check_versions() {
  local name=$1 dir=$2 version rapids_version
  version="$(_committed_file "${dir}" VERSION)"
  rapids_version="$(_committed_file "${dir}" RAPIDS_VERSION)"
  if [[ "${version}" != "${UCXX_NIGHTLY_VERSION}" ||
        "${rapids_version}" != "${UCXX_NIGHTLY_RAPIDS_VERSION}" ]]; then
    echo "ERROR: ${name} is UCXX ${version} (RAPIDS ${rapids_version}), this branch targets UCXX ${UCXX_NIGHTLY_VERSION} (RAPIDS ${UCXX_NIGHTLY_RAPIDS_VERSION})." >&2
    echo "ERROR: update VERSION, RAPIDS_VERSION, RAPIDS_BRANCH and the RAPIDS version of the workflows, see ci/README.md." >&2
    return 1
  fi
}

# Fetches the UCX tree; sets UCXX_SRC_DIR (the UCXX tree in it) and
# UCXX_SRC_VERSION (its version).
fetch_ucx_tree() {
  fetch_source "${UCXX_UCX_REPOSITORY}" "${UCXX_UCX_REF}" "${UCXX_UCX_SRC_DIR}" || return 1
  UCXX_SRC_DIR="${UCXX_UCX_SRC_DIR}/bindings/ucxx"
  if [[ ! -f "${UCXX_SRC_DIR}/VERSION" ]]; then
    echo "ERROR: no UCXX tree at ${UCXX_SRC_DIR}" >&2
    return 1
  fi
  _check_versions "The UCXX tree in ${UCXX_UCX_REPOSITORY} ${UCXX_UCX_REF}" "${UCXX_SRC_DIR}" || return 1
  UCXX_SRC_VERSION="$(_committed_file "${UCXX_SRC_DIR}" VERSION)"
}

# Fetches the rapidsai/ucxx release branch of distributed-ucxx; sets
# UCXX_DISTRIBUTED_DIR and UCXX_DISTRIBUTED_VERSION.
fetch_ucxx_distributed() {
  fetch_source "${UCXX_DISTRIBUTED_REPOSITORY}" "${UCXX_DISTRIBUTED_REF}" "${UCXX_DISTRIBUTED_SRC_DIR}" || return 1
  UCXX_DISTRIBUTED_DIR="${UCXX_DISTRIBUTED_SRC_DIR}"
  if [[ ! -d "${UCXX_DISTRIBUTED_DIR}/python/distributed-ucxx" ]]; then
    echo "ERROR: no python/distributed-ucxx in ${UCXX_DISTRIBUTED_DIR}" >&2
    return 1
  fi
  _check_versions "${UCXX_DISTRIBUTED_REPOSITORY} ${UCXX_DISTRIBUTED_REF}" "${UCXX_DISTRIBUTED_DIR}" || return 1
  UCXX_DISTRIBUTED_VERSION="$(_committed_file "${UCXX_DISTRIBUTED_DIR}" VERSION)"
}

# rapids-generate-version derives the version from the tags of the repository
# it runs in. The UCX repository carries UCX tags, not UCXX ones, and the
# checkouts here are shallow: report VERSION instead. Nothing built here is
# published, so the versions only have to be consistent with the dependency
# pins, which they are: both trees are checked to be at the same version.
shim_version() {
  local version=$1 shim_dir
  shim_dir="$(mktemp -d)"
  cat > "${shim_dir}/rapids-generate-version" <<EOF
#!/bin/bash
echo -n "${version}\${RAPIDS_VERSION_SUFFIX:-}"
EOF
  chmod +x "${shim_dir}/rapids-generate-version"
  export PATH="${shim_dir}:${PATH}"
}

# Output directories are used after the scripts return, from the workspace:
# keep them valid across changes of directory.
for _ucxx_var in RAPIDS_CONDA_BLD_OUTPUT_DIR RAPIDS_WHEEL_BLD_OUTPUT_DIR RAPIDS_TESTS_DIR; do
  if [[ -n "${!_ucxx_var:-}" && "${!_ucxx_var}" != /* ]]; then
    export "${_ucxx_var}=${PWD}/${!_ucxx_var}"
  fi
done
unset _ucxx_var
