# Stage selection for a recipe: --stage, --stop_stage and --skip_stages.
#
# Sourced by a recipe's run.sh after run/parse_options.sh, because it
# reads the three variables that call sets. It defines one predicate,
# `want_stage`, which every stage guard is written against.
#
# **Why a skip list exists at all.** `--stage`/`--stop_stage` is a
# range, so it cannot express "everything except the training", and that
# is exactly what a decode-only run wants: the nightly's `decode` job
# prepares stages 0 to 4, loads a checkpoint somebody else trained, and
# then predicts, decodes, aligns and scores from stage 6. With a range
# alone that is **two** invocations of run.sh, and a flag given to one
# and not the other is this repository's most-repeated workflow defect:
# `--lm` reached the decode alone and the run died on
# `data/lang_test_tgmed_ctc/words.txt`, `--kaldi_decode` did the same
# and died on that directory's `TLG.fst`, and `--topos` did it a third
# time and died on `data/lang_mmictc/words.txt` -- each one past the
# comment left by the fix before it. One invocation cannot have that
# defect, and `--skip_stages 5` is what makes one invocation possible.
#
# An entry is refused rather than ignored when it is not an integer or
# when it falls outside the range, because the failure to protect
# against is a typo: `--skip_stages 50` for 5 would skip nothing, and
# what it would not skip is hours of training.
#
# Authors:
#  * Zeyu Zhao (The University of Edinburgh) 2026

if [ ${stage} -gt ${stop_stage} ]; then
    echo "$0: --stage ${stage} is past --stop_stage ${stop_stage}; nothing to do" >&2
    exit 1
fi

for skipped in ${skip_stages//,/ }; do
    case "${skipped}" in
        -[0-9]*|[0-9]*) ;;
        *)
            echo "$0: --skip_stages ${skip_stages}: ${skipped} is not a" >&2
            echo "$0: stage number." >&2
            exit 1 ;;
    esac
    if [ "${skipped}" -lt "${stage}" ] || [ "${skipped}" -gt "${stop_stage}" ]; then
        echo "$0: --skip_stages ${skip_stages}: stage ${skipped} is" >&2
        echo "$0: outside --stage ${stage} to --stop_stage" >&2
        echo "$0: ${stop_stage}, so it skips nothing. A skip that does" >&2
        echo "$0: nothing is a typo for one that does." >&2
        exit 1
    fi
done

want_stage() {
    local number=$1
    local skipped
    if [ "${stage}" -gt "${number}" ] || [ "${stop_stage}" -lt "${number}" ]; then
        return 1
    fi
    for skipped in ${skip_stages//,/ }; do
        if [ "${skipped}" = "${number}" ]; then
            return 1
        fi
    done
    return 0
}
