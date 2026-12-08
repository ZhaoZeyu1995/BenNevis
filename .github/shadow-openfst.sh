#!/bin/bash
# Replace every OpenFST binary and Kaldi's decoder with a stub that
# refuses, so a recipe reaching for one fails loudly.
#
# **This is the proof that `--kaldi_decode false` means what it says.**
# "The flag is off, therefore no OpenFST" is an inference about code I
# wrote; this makes the binaries unavailable and lets the run say
# whether anything reached for them. Same technique as
# `tests/decode/test_pipeline.py`, which proves tier 1 needs no k2 by
# making k2 unimportable -- and the reason to prefer it here is that the
# dependency is reached three different ways: from the lane's shell,
# from `BenNevis.utils.openfst` through `subprocess`, and from
# `Lang.load_lexicon`'s `os.popen` fallback when `k2/L.fst.txt` is
# missing. One flag cannot speak for all three.
#
# **It replaces the binaries in place rather than shadowing `PATH`, and
# that is not a preference.** `path.sh` *prepends*
# `$KALDI_ROOT/tools/openfst/bin` to `PATH`, so a stub directory put at
# the front of `PATH` by the caller is overridden the moment the recipe
# sources it -- the proof would have passed while the real binaries were
# being used, which is a gate that cannot fail. Replacing the file at
# the path `command -v` resolves leaves nothing to win the race.
#
# The container is ephemeral, so nothing is restored; each stub appends
# its own name to the log and exits 1, so a run that touched one leaves
# evidence even if something swallowed the status.
#
# Usage: shadow-openfst.sh <kaldi-root> <log>
set -eo pipefail

root=${1:?usage: shadow-openfst.sh <kaldi-root> <log>}
log=${2:?usage: shadow-openfst.sh <kaldi-root> <log>}

: > "${log}"

# Read off the code rather than scraped. A `fst[a-z]+` scrape reads
# `--compile-fsts` as a binary called `fsts`, which is a false positive
# this project has already recorded; and it misses `fstprint`,
# `fstcompile` and `fstarcsort`, which Python invokes rather than the
# lane's shell.
names=(
    arpa2fst
    decode-faster
    fstarcsort
    fstcompile
    fstcompose
    fstdeterminizestar
    fstinfo
    fstminimizeencoded
    fstprint
    fstrmepslocal
    fstrmsymbols
    fsttablecompose
)

shadowed=0
for name in "${names[@]}"; do
    # Every copy, not the first on PATH: Kaldi builds some binaries into
    # more than one place, and a proof that shadowed one of two would be
    # the vacuous kind.
    while IFS= read -r path; do
        [ -n "${path}" ] || continue
        mv "${path}" "${path}.shadowed"
        cat > "${path}" <<STUB
#!/bin/bash
echo "${name}" >> "${log}"
echo "shadow-openfst: ${name} was invoked, but this run asked for none" >&2
exit 1
STUB
        chmod +x "${path}"
        shadowed=$((shadowed + 1))
    done < <(find "${root}" -type f -name "${name}" -perm -u+x 2>/dev/null)
done

echo "shadow-openfst: replaced ${shadowed} binary file(s) under ${root}"
# **Finding none is a failure.** A proof that shadowed nothing would
# pass whatever the recipe did, which is this project's most-repeated
# defect -- the `G.fst` gate that skipped unconditionally, the graph
# gate that reported `compared LG on 0 sequences`.
if [ "${shadowed}" -eq 0 ]; then
    echo "shadow-openfst: shadowed nothing, so this proves nothing" >&2
    exit 1
fi
