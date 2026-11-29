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
# Which closure beams stage 10 decodes at. `none` is the beam the
# decoder ships with -- the emitting pass's own cutoff, as Kaldi hands
# `ProcessNonemitting` its own -- and is the only entry by default, so
# the stage does exactly one decode as it always has. Adding a number
# runs a second decode of the **same** posteriors beside it, which is
# how the beam is measured: the non-emitting closure grows the token
# list to some 74,000 where the frame's cap keeps 4,570, so 94% of what
# it expands dies in the same frame, and bounding it measured 2.0x to
# 2.6x on synthetic acoustics with the words unchanged.
closure_beams="none"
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

# run/parse_options.sh, not Kaldi's: utils/ is a symlink into the Kaldi
# checkout, so a recipe could not read its own --stage without one.
. ./run/parse_options.sh || exit 1

if [ ${stage} -gt ${stop_stage} ]; then
    echo "$0: --stage ${stage} is past --stop_stage ${stop_stage}; nothing to do" >&2
    exit 1
fi

if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    echo "$0: stage 0: download the corpus"
    if [ ! -d waves_yesno ]; then
      wget http://www.openslr.org/resources/1/waves_yesno.tar.gz || exit 1;
      # was:
      # wget http://sourceforge.net/projects/kaldi/files/waves_yesno.tar.gz || exit 1;
      tar -xvzf waves_yesno.tar.gz || exit 1;
    fi
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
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

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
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

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    echo "$0: stage 3: topologies"
    for topo in ${topos}; do
        run/prepare_topo.sh \
            --lexicon data/local/dict/lexicon.txt --sil-prob 0.0 \
            --topo ${topo} data/lang data/lang_${topo} || exit 1;
    done
fi

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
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

if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    echo "$0: stage 5: train"
    for topo in ${topos}; do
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
                ${hydra_opts} || exit 1;
        else
            torchrun --standalone --nproc_per_node=${ngpu} \
                run/train.py \
                data.lang=data/lang_${topo} \
                data.train_ds=data/${train_set} \
                data.valid_ds=data/${dev_set} \
                model=${model} \
                logger.name=${model}-${topo} \
                hydra.run.dir=exp/${model}-${topo} \
                ${hydra_opts} || exit 1;
        fi
    done
fi

if [ ${stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
    echo "$0: stage 6: predict"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            ./run/predict.sh --ngpu ${ngpu} \
                data/${x} data/lang_test_tg_${topo} \
                exp/${model}-${topo}/checkpoints/best.pt exp/${model}-${topo}/pred_${x} || exit 1;
        done
    done
fi

if [ ${stage} -le 7 ] && [ ${stop_stage} -ge 7 ]; then
    echo "$0: stage 7: decode"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            ./run/decode_faster.sh --nj ${nj} \
                data/${x} data/lang_test_tg_${topo} \
                exp/${model}-${topo}/pred_${x} exp/${model}-${topo}/dec_${x} || exit 1;
        done
    done
fi

if [ ${stage} -le 8 ] && [ ${stop_stage} -ge 8 ]; then
    echo "$0: stage 8: align against the reference"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            run/align.sh --nj ${nj} data/${x} data/lang_test_tg_${topo} exp/${model}-${topo}/pred_${x} || exit 1;
        done
    done
fi

if [ ${stage} -le 9 ] && [ ${stop_stage} -ge 9 ]; then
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
if [ ${stage} -le 10 ] && [ ${stop_stage} -ge 10 ]; then
    echo "$0: stage 10: decode again with k2, for comparison"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            # One decode per closure beam, so a comparison is of the
            # **same posteriors** rather than of two training runs. The
            # default is `none` alone, which is the single decode this
            # stage has always done, into the directory the WER ledger
            # gate reads; anything else is an extra decode beside it.
            for cb in ${closure_beams}; do
                cb_opt=""
                out="exp/${model}-${topo}/dec_k2_${x}"
                if [ "${cb}" != "none" ]; then
                    cb_opt="--closure-beam ${cb}"
                    out="${out}_cb${cb}"
                fi
                echo "$0: stage 10: k2 decode, closure beam ${cb}"
                python3 run/decode_k2.py \
                    data/${x} data/lang_test_tg_${topo} \
                    exp/${model}-${topo}/pred_${x} "${out}" \
                    --lexicon data/local/dict/lexicon.txt \
                    --arpa input/task.arpabo \
                    --topo ${topo} \
                    --nj ${nj} \
                    ${cb_opt} \
                    || { echo "$0: decode_k2.py failed for ${topo}/${x} at closure beam ${cb}" >&2; exit 1; }
            done
        done
    done
fi

