#!/bin/bash
# Run a recipe with Kaldi's decoding lane off and OpenFST unavailable.
#
# **Runs inside the container, which is why it is a file.** The Kaldi
# tree lives in the image rather than the workspace, so the shadowing
# and the recipe have to happen in **one** `docker run`: each one is a
# fresh container and a filesystem change in an earlier step would be
# thrown away. Putting the two in a single inline YAML command would
# mean a multi-line `bash -c` inside a `run:` block, and this
# repository's most expensive defects are shell details in workflow
# YAML -- a comment after a backslash that ran `docker` with no image, a
# `| tee` that made a gate unable to fail, a `grep` under `pipefail`
# that failed a passing run. A checked-in script is testable and has
# none of that.
#
# Arguments
# ---------
# $1  the recipe directory, relative to the workspace
# $2  where to write the log of any shadowed binary that was invoked
# $@  anything further is passed to run.sh
set -eo pipefail

recipe=${1:?usage: no-openfst-run.sh <recipe> <log> [run.sh args...]}
log=${2:?usage: no-openfst-run.sh <recipe> <log> [run.sh args...]}
shift 2

# `tools/kaldi` is a symlink the image's entrypoint creates; the tree it
# points at is the one holding the binaries.
# `|| true` because `set -e` would otherwise abort here on a path that
# does not resolve -- which is the very case the guard below exists to
# report, so without it the message is unreachable and the run exits 1
# saying nothing. A guard that cannot print is the "wrong rather than
# broken" shape, one level down.
root=$(readlink -f /workspace/tools/kaldi 2>/dev/null || true)
if [ -z "${root}" ] || [ ! -d "${root}" ]; then
    echo "no-openfst-run: no Kaldi tree at ${root}, so there is nothing" >&2
    echo "no-openfst-run: to shadow and this would prove nothing." >&2
    exit 1
fi

/workspace/.github/shadow-openfst.sh "${root}" "${log}"

# **`--kaldi_decode false` is passed explicitly rather than relied on as
# the default.** The point of the run is to prove the lane is skippable,
# and a default that had silently changed would make this pass for the
# wrong reason.
#
# **Every stage in one invocation, the training excepted.**
# `--stage`/`--stop_stage` is a range and stage 5 is the training that
# produced the checkpoint being decoded, so `--skip_stages 5` takes it
# out of the middle. It was two invocations -- 0 to 4 and then 6 onwards
# -- which is the shape that cost the nightly three runs by letting a
# flag reach one call and not the other; see run/stage.sh.
#
# This used to cover stages 6 to 10 alone, because stages 1 and 3 took
# `--compile-fsts auto`, which decides by `shutil.which` -- a *stub*
# reads as "OpenFST is available", so `auto` would try to compile and
# the stub would refuse, failing the run on the detection rather than
# on the claim. The recipe now derives `compile_fsts` from
# `kaldi_decode`, so with the lane off it asks for no compiled FSTs at
# all and the proof covers the preparation too.
cd "/workspace/${recipe}"
# Nothing trains here, so the perturbed copy would be made for nobody.
./run.sh --kaldi_decode false --speed_perturb false --skip_stages 5 "$@"
