#!/bin/bash
# Stop on the first failing stage.
#
# Most stages below had no `|| exit 1` while a few did, which looks accidental
# rather than intended: a stage could fail and the recipe would carry on to
# the next one with missing or partial inputs. That is how Kaldi printing
# "Probably a serious error" about two unreadable files went unnoticed for as
# long as it did -- the recipe just kept going.
#
# pipefail matters as much as errexit here, because almost everything in a
# Kaldi recipe is a pipeline, and without it only the last command's status
# is seen.
set -eo pipefail

. ./env.sh || exit 1
. ./path.sh || exit 1

# One, not four, and not an arbitrary choice: prepare_data.sh assigns every
# utterance the single speaker "global", and Kaldi's split_scp.pl refuses to
# split data into more parts than there are speakers. With nj=4 this recipe
# cannot get past feature extraction. yesno is sixty files, so there is
# nothing to gain from parallelism here anyway.
nj=1
# Which closure beams stage 10 decodes at. `default` is whatever
# `decode_k2.py` ships with, and is the only entry by default, so the
# stage does exactly one decode as it always has. Adding a number runs a
# second decode of the **same** posteriors beside it, which is how this
# beam came to be the default at all: the non-emitting closure grows the
# token list to some 74,000 where the frame's cap keeps 4,570, so 94% of
# what it expands dies in the same frame, and bounding it at 24 decoded
# mini-librispeech's 1,089 utterances to a **byte-identical**
# `hyp.wrd.trn` in 658.7s of search against 1,073.2s -- run 46313131471,
# one checkpoint, both decodes from the same posteriors. `inf` is the
# unbounded closure, which is what the comparison was against.
closure_beams="default"
# Which acoustic scales stage 10 decodes at, the same shape as
# `closure_beams`. `default` is the only entry by default and passes no
# flag, so this recipe decodes at `decode_k2.py`'s 1.0 as it always has.
# Kept identical to mini-librispeech's so the two do not diverge.
acoustic_scales="default"
# Whether stage 11 decodes against Kaldi's own TLG as well, which is how
# the search is measured with the graph held identical. Off by default: it
# is a second full decode of the same posteriors, and it needs OpenFST.
kaldi_graph=false
# Predict with the mean of the weights of this many epochs instead of the
# single best one. 0 is off, which is what the WER ledger was measured
# with. mini-librispeech's recipe has it on; here it exists so that the
# nightly can test averaging in minutes.
average=0
ngpu=1
topos="ctc mmictc mmictc-1 2state 2state-1 3state-skip 3state-skip-1 3state-skip-2"

train_set=train_yesno
dev_set=test_yesno
recog_sets="test_yesno"
model=rnnp
hydra_opts=""

# Which stages to run, inclusive. Every stage reads what the ones before it
# wrote, so re-running from the middle is only safe when the earlier output
# is still there -- which, after a completed run, it is. Without these, an
# iteration on training re-did data preparation, prepare_lang, feature
# extraction and graph compilation to get there: minutes on yesno and hours
# on a real corpus.
#
#   0  download the corpus          5  train
#   1  data, dict and lang          6  predict
#   2  features and CMVN            7  decode
#   3  topologies                   8  align against the reference
#   4  the LM and the graphs        9  align against the decoding output
#                                  10  decode again with k2, for comparison
stage=0
stop_stage=100

# Which stages to leave out of that range, space or comma separated. The
# range cannot express "everything but the training", and that is exactly
# what a decode-only run wants: prepare stages 0 to 4, load a checkpoint
# somebody else trained, then predict, decode, align and score from stage
# 6. Without this that is two invocations of this script, and a flag
# given to one and not the other has cost the nightly three runs -- see
# run/stage.sh, which holds the rule and the history.
skip_stages=

# run/parse_options.sh, not Kaldi's: utils/ is a symlink into the Kaldi
# checkout, so a recipe could not read its own --stage without one.
. ./run/parse_options.sh || exit 1

# --stage, --stop_stage and --skip_stages, and the `want_stage` predicate
# every stage guard below is written against. Sourced after the options
# are parsed because it reads them, and shared rather than copied because
# two implementations of one selector is how the two come to disagree.
. ./run/stage.sh || exit 1

if want_stage 0; then
    echo "$0: stage 0: download the corpus"
    if [ ! -d waves_yesno ]; then
      wget http://www.openslr.org/resources/1/waves_yesno.tar.gz || exit 1;
      # was:
      # wget http://sourceforge.net/projects/kaldi/files/waves_yesno.tar.gz || exit 1;
      tar -xvzf waves_yesno.tar.gz || exit 1;
    fi
fi

if want_stage 1; then
    echo "$0: stage 1: data, dict and lang"
    local/prepare_data.py waves_yesno || { echo "$0: prepare_data.py failed" >&2; exit 1; }
    local/prepare_dict.sh || { echo "$0: prepare_dict.sh failed" >&2; exit 1; }
    # prepare_lang.sh in Python. The settings must match stage 3's and
    # stage 10's -- tests/recipes/test_lexicon_settings.py checks all
    # three against each other, because a mismatch builds a lexicon that
    # is wrong rather than broken.
    python3 -m BenNevis.lm prepare-lang \
        --position-dependent-phones false --sil-prob 0.0 \
        data/local/dict "<UNK>" data/lang \
        || { echo "$0: prepare-lang failed" >&2; exit 1; }
fi

if want_stage 2; then
    echo "$0: stage 2: features and CMVN"
    fbankdir=fbank
    cmvndir=cmvn
    for x in train_yesno test_yesno; do 
        run/make_fbank.py --conf conf/fbank.conf --compress \
            --write-utt2num-frames --ark-dir data/${x}/${fbankdir} data/${x} \
            || { echo "$0: make_fbank.py failed for ${x}" >&2; exit 1; }
        run/compute_cmvn_stats.py --output data/${x}/$cmvndir data/${x} || exit 1;
        run/fix_data_dir.py data/${x} || exit 1;
        run/apply_cmvn.py data/${x} || exit 1;
    done
fi

if want_stage 3; then
    echo "$0: stage 3: topologies"
    for topo in ${topos}; do
        run/prepare_topo.sh \
            --lexicon data/local/dict/lexicon.txt --sil-prob 0.0 \
            --topo ${topo} data/lang data/lang_${topo} || exit 1;
    done
fi

if want_stage 4; then
    echo "$0: stage 4: the language model and the decoding graphs"
    # local/prepare_lm.sh used to run in stage 1, which made stage 1 need
    # OpenFST -- arpa2fst, fstcompile, fstcompose, fstinfo -- for an
    # artefact only decoding reads. It belongs here, beside the graphs it
    # feeds, so that everything training needs is Kaldi-free.
    local/prepare_lm.sh || { echo "$0: prepare_lm.sh failed" >&2; exit 1; }
    for topo in ${topos}; do
        run/prepare_graph.sh --topo $topo data/lang_test_tg data/local/lang_tg_${topo}_tmp data/lang_test_tg_${topo} || exit 1;
    done
fi

# Which checkpoint stage 6 predicts with, and what stage 5 must save for it.
# Before ${hydra_opts} on the command line, so an explicit value there wins.
checkpoint=best.pt
save_opts=""
if [ ${average} -gt 0 ]; then
    checkpoint=avg${average}.pt
    save_opts="trainer.save_top_k=${average}"
fi

if want_stage 5; then
    echo "$0: stage 5: train"
    for topo in ${topos}; do
        # Epochs an earlier training left here would be averaged in.
        if [ ${average} -gt 0 ] && \
            ls exp/${model}-${topo}/checkpoints/epoch_*.pt >/dev/null 2>&1; then
            echo "$0: exp/${model}-${topo}/checkpoints already holds epochs;"
            echo "$0: move them away, or pass --average 0."
            exit 1
        fi
        if [ $topo == "ctc" ]; then
            torchrun --standalone --nproc_per_node=${ngpu} \
                run/train.py \
                data.lang=data/lang_${topo} \
                data.train_ds=data/${train_set} \
                data.valid_ds=data/${dev_set} \
                model=${model} \
                loss.kwargs.use_den=false \
                logger.name=${model}-${topo} \
                hydra.run.dir=exp/${model}-${topo} \
                ${save_opts} ${hydra_opts} || exit 1;
        else
            torchrun --standalone --nproc_per_node=${ngpu} \
                run/train.py \
                data.lang=data/lang_${topo} \
                data.train_ds=data/${train_set} \
                data.valid_ds=data/${dev_set} \
                model=${model} \
                logger.name=${model}-${topo} \
                hydra.run.dir=exp/${model}-${topo} \
                ${save_opts} ${hydra_opts} || exit 1;
        fi
        if [ ${average} -gt 0 ]; then
            ./run/average_checkpoints.py --count ${average} \
                exp/${model}-${topo}/checkpoints || exit 1;
        fi
    done
fi

if want_stage 6; then
    echo "$0: stage 6: predict"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            ./run/predict.sh --ngpu ${ngpu} \
                data/${x} data/lang_test_tg_${topo} \
                exp/${model}-${topo}/checkpoints/${checkpoint} exp/${model}-${topo}/pred_${x} || exit 1;
        done
    done
fi

if want_stage 7; then
    echo "$0: stage 7: decode"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            ./run/decode_faster.sh --nj ${nj} \
                data/${x} data/lang_test_tg_${topo} \
                exp/${model}-${topo}/pred_${x} exp/${model}-${topo}/dec_${x} || exit 1;
        done
    done
fi

if want_stage 8; then
    echo "$0: stage 8: align against the reference"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            run/align.sh --nj ${nj} data/${x} data/lang_test_tg_${topo} exp/${model}-${topo}/pred_${x} || exit 1;
        done
    done
fi

if want_stage 9; then
    echo "$0: stage 9: align against the decoding output"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            run/align.sh --nj ${nj} data/${x} data/lang_test_tg_${topo} exp/${model}-${topo}/pred_${x} exp/${model}-${topo}/dec_${x}/aw_1.0-ma_5000-bm_32 || exit 1;
        done
    done
fi

# Beside stage 7 rather than in place of it, so one run decodes the same
# models both ways and the two WERs can be compared directly. Two pruned
# searches cannot be compared any other way: decode-faster prunes on the
# arc-cost difference and a token cap, k2 on two beams and a state floor and
# cap, and each returns the best path it found.
#
# The graph is built from the dictionary and the ARPA model by BenNevis.lm,
# not from the language directory's compiled FSTs, so this stage uses no
# OpenFST and no Kaldi binary at all.
#
# data/local/dict/lexicon.txt rather than input/lexicon.txt, which
# prepare_dict.sh copies it from: the two are identical here, but the one
# prepare_lang.sh actually read is the one to rebuild from, and a
# preparation step that ever transformed the lexicon would make them
# differ with nothing to say so.
if want_stage 10; then
    echo "$0: stage 10: decode again with k2, for comparison"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            # One decode per closure beam, so a comparison is of the
            # **same posteriors** rather than of two training runs. The
            # default is `default` alone, which is the single decode this
            # stage has always done, into the directory the WER ledger
            # gate reads; anything else is an extra decode beside it.
            #
            # `default` passes no flag, so the beam is whatever
            # `decode_k2.py` defaults to -- 24 since run 46313131471,
            # which decoded this corpus twice from one checkpoint and got
            # byte-identical hypotheses for 1.63x of the search. Pass
            # `inf` to get the unbounded closure back; it is the same
            # search exactly, so the two are a timing comparison rather
            # than an accuracy one.
            for cb in ${closure_beams}; do
                cb_opt=""
                cb_tag=""
                if [ "${cb}" != "default" ]; then
                    cb_opt="--closure-beam ${cb}"
                    cb_tag="_cb${cb}"
                fi
                # One decode per acoustic scale, for the same reason and
                # from the same posteriors. `default` passes no flag and
                # so decodes at `decode_k2.py`'s 1.0, which is the only
                # scale this project has ever decoded at -- inherited
                # from `decode_faster.sh` and never swept. This corpus
                # cannot resolve it: one word error is 0.43% and it sits
                # at nought to two. The sweep is here so the two recipes
                # do not diverge, and mini-librispeech is where a scale
                # gets chosen.
                for as in ${acoustic_scales}; do
                    as_opt=""
                    as_tag=""
                    if [ "${as}" != "default" ]; then
                        as_opt="--acoustic_scale ${as}"
                        as_tag="_as${as}"
                    fi
                    out="exp/${model}-${topo}/dec_k2_${x}${cb_tag}${as_tag}"
                    echo "$0: stage 10: k2 decode, closure beam ${cb}, acoustic scale ${as}"
                    python3 run/decode_k2.py \
                        data/${x} data/lang_test_tg_${topo} \
                        exp/${model}-${topo}/pred_${x} "${out}" \
                        --lexicon data/local/dict/lexicon.txt \
                        --arpa input/task.arpabo \
                        --topo ${topo} \
                        --nj ${nj} \
                        ${cb_opt} \
                        ${as_opt} \
                        || { echo "$0: decode_k2.py failed for ${topo}/${x} at closure beam ${cb}, acoustic scale ${as}" >&2; exit 1; }
                done
            done
        done
    done
fi

# **Stage 11 holds the graph identical and measures the search alone.**
# Every comparison between the two lanes so far has moved two things at
# once. The search is Kaldi's `FasterDecoder` either way, but our graph is
# 43,263,880 arcs where `prepare_graph.sh` builds 12,878,151 -- Kaldi
# determinises in the log semiring and minimises, and k2 has neither. So
# the 2.9x against `decode-faster` is attributed to the graph by
# elimination rather than by measurement, and the arithmetic that says
# parity is reachable -- 23.8 nanoseconds an arc, 46x as many arcs a frame
# as Kaldi -- rests on that attribution.
#
# This decodes the **same posteriors** against Kaldi's own `TLG.fst`. If
# the search is then at least as quick as stage 7's `decode-faster`, the
# whole remaining gap is the graph and writing `DeterminizeStar` in Python
# is worth what it costs. If it is not, the gap is in the search, and no
# amount of graph work would have found that out.
#
# It passes no `--lexicon` and no `--arpa` on purpose: nothing is built
# here, so the settings trap that stage 10 has to be checked for -- a
# lexicon rebuilt with the wrong silence probability, wrong rather than
# broken -- cannot arise in this stage at all.
#
# It passes no `--closure-beam` either, so it runs the search as shipped,
# which is the comparison this stage wants to make. The beam should
# barely bite here: it bounds the non-emitting closure, and Kaldi's
# determinised graph has few epsilon arcs where ours has 23.8 million
# from label factoring. It remains sound on a graph from elsewhere for
# the reason `SearchGraph.from_fsa` refuses a negative non-emitting arc
# -- a residual that could be negative would break the prefix search too.
#
# Off by default, because it is a second full decode and needs OpenFST for
# `fstprint`. The printed graph is 334MB on mini-librispeech and is
# deleted after, since nothing downstream reads it.
if want_stage 11; then
    echo "$0: stage 11: decode with Kaldi's own TLG, for comparison"
    # The flag is checked here rather than in the guard so the guard keeps
    # the one-line form every other stage has -- which is what
    # tests/recipes/test_run_stages.py reads to check that each stage is
    # guarded and announced, and a compound condition is invisible to it.
    if [ "${kaldi_graph}" != "true" ]; then
        echo "$0: stage 11 is off; pass --kaldi_graph true to run it"
    elif ! command -v fstprint >/dev/null 2>&1; then
        echo "$0: stage 11 needs fstprint, which is OpenFST's. This is" >&2
        echo "$0: Kaldi's decoding lane, and the graph it reads is the one" >&2
        echo "$0: stage 4 built. Pass --kaldi_graph false to skip it." >&2
        exit 1
    else
        for topo in ${topos}; do
            for x in ${recog_sets}; do
                graph_lang=data/lang_test_tg_${topo}
                printed=$(mktemp -t TLG.XXXXXX) || exit 1
                echo "$0: stage 11: printing ${graph_lang}/TLG.fst"
                fstprint "${graph_lang}/TLG.fst" > "${printed}" || {
                    rm -f "${printed}"
                    echo "$0: fstprint failed for ${graph_lang}/TLG.fst" >&2
                    exit 1
                }
                python3 run/decode_k2.py \
                    data/${x} "${graph_lang}" \
                    exp/${model}-${topo}/pred_${x} \
                    exp/${model}-${topo}/dec_k2_${x}_kaldigraph \
                    --topo ${topo} \
                    --nj ${nj} \
                    --kaldi-graph "${printed}" \
                    --kaldi-tokens "${graph_lang}/tokens.txt" || {
                    rm -f "${printed}"
                    echo "$0: decode_k2.py failed on Kaldi's graph for ${topo}/${x}" >&2
                    exit 1
                }
                rm -f "${printed}"
            done
        done
    fi
fi
