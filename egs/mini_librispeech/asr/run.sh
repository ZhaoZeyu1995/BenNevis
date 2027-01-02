#!/bin/bash
# mini-librispeech: five hours of training audio at 16 kHz.
#
# Added for two reasons, both about measurement rather than about the corpus.
#
# yesno sits at nought to two word errors, which makes it a fine regression
# gate and a useless instrument: nothing that improves a model can be shown
# to improve it. And yesno's filterbank is degenerate -- eighty mel bins over
# 20-4000 Hz against a 256-point FFT, so fourteen of them span a single FFT
# bin -- which makes it the worst available corpus on which to judge a
# feature reimplementation. Both problems go away at 16 kHz with real data.
#
# The data preparation is Kaldi's own, through the local symlink to
# egs/mini_librispeech/s5/local, so this recipe does not reimplement what
# Kaldi already does correctly. Everything from the topologies onward is
# BenNevis's, as in egs/yesno/asr.
#
# Stage 0 to 4 need no training and take minutes; that is the path used to
# capture a 16 kHz reference for the Kaldi migration. Stage 5 onward is
# hours, so run it deliberately.
#
# Usage:
#   ./run.sh                              # everything
#   ./run.sh --stage 0 --stop_stage 4     # data, features and graphs only
#   ./run.sh --topos ctc --stage 5        # train one topology and decode
#
# Authors:
#  * Zeyu Zhao (The University of Edinburgh) 2026

set -eo pipefail

. ./env.sh || exit 1
. ./path.sh || exit 1

nj=8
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
# `closure_beams` and for the same reason: an extra decode of the **same
# posteriors** beside the one the ledger gate reads, so a comparison is
# of two weightings rather than of two training runs. `default` is the
# only entry by default and passes no flag, so the stage does exactly
# one decode at `decode_k2.py`'s 1.0 as it always has.
#
# It is worth sweeping because 1.0 came from `decode_faster.sh` and has
# never been examined, while every reading taken at it deletes 19.4% of
# the reference words. The directory gains an `_as<scale>` suffix only
# when a scale is named, so the gate's own path is untouched.
acoustic_scales="default"
# How stage 10's graph and search are set up. `determinise_lg` shares the
# prefixes words have in common, so that they stop competing for the places
# `max_active` allows. It takes this recipe's model from 25.49% to 24.68%, and
# the ledger was measured with it, so changing it means re-anchoring. An empty
# `max_active` takes `decode_k2.py`'s default.
determinise_lg=true
max_active=""
# Which language model to decode with. **`tgmed` now, and that is a
# measured change of operating point rather than a tidy-up.** `tgsmall`
# -- the 3-gram pruned at 3e-7, 13MB -- was this recipe's grammar from
# the beginning and scores 35.22% on the released tuned checkpoint;
# `tgmed`, pruned at 1e-7 and 34MB, scores **33.95%** on the *same*
# checkpoint, so the 1.27 points are the grammar and nothing else: no
# training, no decoder change, the same `best.pt`.
#
# **What it costs, measured in run 47248068726 rather than feared.** The
# `TLG` grows from 43,263,880 arcs to 67,826,662, the fetch from 20MiB
# to 40MiB now that stage 0 asks for one model rather than all of them,
# and the search did all 1,089 utterances in about 195s at `--nj 8`. The
# low-water mark was 9,983MiB available on a 15.6GiB runner, with a
# 5,103MiB peak in the graph build -- so about 10GiB of headroom, which
# is why this is affordable where `tglarge` is not: the unpruned 759MB
# 3-gram exceeds the runner for Kaldi's `fstdeterminizestar` and for our
# graph build alike.
#
# **It does not make the model better and the comparison table says so.**
# Kaldi's `mono` at 49.18%, `tri3b` at 18.10% and its chain TDNN at
# 10.6-10.8% are `tgsmall` figures, so 35.22% is the row to set beside
# them and 33.95% is not. Reverting is this one line.
#
# **This drives both decoders, deliberately.** It picks the suffix
# `run/format_lm.sh` builds Kaldi's `G` from *and* the ARPA stage 10
# hands `decode_k2.py`, so stage 7 and stage 10 stay on one grammar.
# Pointing only the k2 lane at a different model would turn the decoder
# comparison into a comparison of two language models while still
# reporting it as a comparison of two searches.
#
# Anything other than `tgsmall` makes stage 0 pass `--all-lms`, because
# the others are not downloaded otherwise. Note the cost is not only the
# download: a less pruned 3-gram makes a larger `TLG`, and ours is
# already 43,263,880 arcs at `tgsmall`.
lm=tgmed
# **Which model to rescore stage 10's n-best list against, and empty by
# default.** This is the one way a larger grammar can be used at all:
# `tglarge` is the unpruned 3-gram, 2.2GB of ARPA text, and composing it
# into a `TLG` exceeds a 16GiB runner for Kaldi's `fstdeterminizestar`
# and for our graph build alike. Rescoring never composes it -- it reads
# the n-grams the hypotheses ask for and nothing else, a few hundred
# thousand of tens of millions. See `BenNevis.lm.arpa.needed_ngrams` and
# `BenNevis.decode.rescore`.
#
# **What it is worth, from Kaldi's own numbers on this corpus.** Its
# chain TDNN scores 10.64% with `tgsmall` and **7.17%** with `tglarge`:
# a third of its errors, from the grammar alone, with the acoustic model
# untouched. Our own `tgsmall` to `tgmed` step was worth 1.27 points on
# a fixed checkpoint, so the direction is established and the size is
# not.
#
# **`tglarge` by default, and the ledger is anchored on it.** This was
# empty while nothing had measured it; the order is measure, re-anchor,
# then change the default, and all three have now happened. Two
# decode-only readings of the published 60-epoch checkpoint, one Intel
# and one AMD, give 28.56% and 28.57% against 30.05% and 30.06%
# unrescored -- 1.50 points from the grammar alone, on the same
# acoustics, with 695 of 1,089 utterances changing their words and the
# gain mostly in substitutions rather than deletions.
#
# What it costs: stage 0 fetches 759MB it would not otherwise, and the
# decode step grows by about ten minutes -- 31 of the 120 a CI decode
# job has. What it does **not** cost is a tuned knob: `lm_scale` stays
# at 1 and has never been swept, deliberately, because the only test
# set this corpus has is the one every reading is taken on and tuning a
# scale on it is what the acoustic-scale sweep was refused for.
#
# `decode-faster` cannot do this at all -- it keeps no lattice -- so the
# Kaldi cross-check in the ledger stays an unrescored figure, and is
# labelled as one.
rescore_lm=tglarge
# **A neural language model to rescore with instead, as
# `run/train_lm.py` wrote it.** Empty by default and an *alternative* to
# `rescore_lm` rather than an addition: the n-best list is rescored once,
# so two models would subtract the graph's grammar contribution and add
# two, which is not any model's score of anything.
#
# Empty because the ledger anchors at 28.56% with `tglarge`, and a
# default that changes the model is a re-anchoring rather than a knob --
# the order `--lm`, SpecAugment and speed perturbation were all taken in:
# measure, re-anchor, then change the default.
rescore_nn=
# **The weight on the neural model when both are rescoring, which mixes
# them into one model rather than applying two.** Empty means no
# interpolation and the two stay alternatives. Set to a probability in
# [0, 1] with both `rescore_lm` and `rescore_nn` and the n-best list is
# priced against `w * P(neural) + (1 - w) * P(n-gram)` -- linear and not
# log-linear, because a geometric mixture is not a probability
# distribution and the `lm_scale` that multiplies it would stop meaning
# what it means elsewhere.
#
# **Why it is worth the flag: the oracle says the list is not spent.**
# The 20-best holds 4.05 points of headroom against a reading rescoring
# moved 0.09, and the two models fail differently -- an n-gram is sharp
# on the word pairs it counted and blind past its order, a neural model
# generalises and is vaguer locally. Untuned, like `lm_scale`: this
# corpus's only test set is the one every reading is taken on. The ends
# 0 and 1 are exactly the two single-model lanes, so a sweep is a
# superset of both readings rather than a third experiment.
#
# **Several weights, comma-separated, are swept in one decode.** Nothing
# a weight changes is anything either model computes -- not the forward
# pass, not the sparse ARPA read, not the old grammar's weights -- so
# the sweep pays for the pricing once and mixes per weight, and every
# weight reads the *same* lattices, which is what makes a difference
# between two of them the weight rather than the run. The first weight
# is the reading and the rest are written beside it as
# `results.wrd.mix<w>.txt`, the way the oracle's figure is: one decode
# directory, one `_rsmix` tag, and no gate reading a figure it was not
# asked to.
interpolate=
# **Whether `interpolate` mixes the two models' sentence probabilities
# or their per-word ones, which are different quantities rather than two
# settings of one.** `word` is what an interpolated language model means
# in the literature: the per-word probabilities are mixed and the
# *product* over the sentence is the mixture's score, so each model
# contributes where it is confident. `sentence` mixes the two sentence
# probabilities, and a sweep of seven weights showed that to be a
# degenerate rule -- monotone, no interior optimum, every mixture worse
# than the neural model alone -- because a log-sum-exp of two far-apart
# terms is the smaller of them, so it *selects* a model per hypothesis
# rather than blending two opinions.
#
# `sentence` is the default because every interpolated reading on record
# was taken with it, and the order this project takes is measure,
# re-anchor, then change the default. The decode directory's tag says
# which: `_rsmix` for sentence and `_rsmixw` for word, so two runs
# cannot overwrite each other's figures.
interpolate_level=sentence
# **Whether to measure the n-best list's oracle WER as well, which is a
# ceiling and not a reading.** Rescoring can only ever pick a sequence
# the list already holds, so the closest candidate to the reference
# bounds what any re-ranking of that list could achieve -- and nothing
# in this project had measured where that bound is. With this on, the
# decode writes `hyp.wrd.oracle.trn` and `results.wrd.oracle.txt` beside
# its own hypotheses; `hyp.wrd.trn` and `results.wrd.txt` are untouched,
# so the reading the ledger gates is exactly the reading it would have
# been. Off by default because it reads the reference: a figure that
# knows the answer belongs in a dispatch that asked for it, never in a
# run that did not.
oracle=false
# How many distinct word sequences to rescore per utterance. Distinct
# *sequences* and not paths: under a CTC topology one sentence is
# spelled by astronomically many token paths, so a list of paths would
# hold one sentence over and over. Twenty is the order of magnitude
# n-best rescoring is usually done at, and the cost is the enumeration
# rather than the model.
nbest=20
# How far above each generation's best cost a losing arc is kept, which
# is what makes alternatives exist at all. Separate from `--beam`
# because it bounds what the search must *remember* rather than what it
# must consider, and that is the one that costs memory per frame; Kaldi
# sets its own below its beam for the same reason, 8 against 13.
lattice_beam=8
# **Whether to run Kaldi's decoding lane at all, and it is off now.**
# Stage 4's `format_lm.sh` and `prepare_graph.sh` build `G.fst` and
# `TLG.fst` with OpenFST, and stage 7's `decode_faster.sh` is Kaldi's
# decoder reading them. Nothing of BenNevis's reads any of it: the k2
# decode, prediction and alignment were each moved to stage 3's
# `data/lang_${topo}` on a measurement -- see #187, #189, #191 and #193
# -- so with this off **the recipe needs no OpenFST and no Kaldi on the
# decoding path either**, which is goal 2's milestone.
#
# What turning it off gives up is the independent cross-check. Every WER
# in this project has had a second implementation beside it, and
# `decode-faster`'s number is what the ledger records as `kaldi_wer`.
# **So the nightly passes `--kaldi_decode true`**, keeping the
# comparison live where it costs nothing, while a plain `./run.sh` needs
# none of it. That is the arrangement `CLAUDE.md` prescribes for
# retiring an equivalence gate: per stage, deliberately, and recorded --
# not by deleting the gate the moment it becomes inconvenient.
kaldi_decode=false
# Whether stage 11 decodes against Kaldi's own TLG as well, which is how
# the search is measured with the graph held identical. Off by default: it
# is a second full decode of the same posteriors, and it needs OpenFST.
# **It requires `kaldi_decode`**, since the graph it reads is the one
# stage 4 builds -- asking for one without the other is refused below
# rather than left to fail inside `fstprint`.
kaldi_graph=false

# **Three-fold speed perturbation of the training set, on since 27
# December.** Ko et al. (2015): each utterance at 0.9, 1.0 and 1.1, which
# trebles five hours into fifteen. **It pays only with `average` below**:
# over four trainings of each kind it is 1.37 points better on averaged
# weights and 1.68 worse on best epochs, so do not turn one off alone.
#
# Stage 2 writes `data/${train_set}_sp` and stage 5 trains on that;
# `${train_set}` itself is left alone. Only it is ever perturbed:
# a WER on resampled audio is a WER on speech nobody is going to utter.
#
# `trainer.max_epochs` is 30 for the perturbed data. Unperturbed trainings
# were measured at 60, so `--speed_perturb false` wants
# `--hydra_opts trainer.max_epochs=60` beside it.
speed_perturb=true

# Predict with the mean of the weights of this many epochs, the ones with
# the lowest validation loss. 0 predicts with the single best one, which
# is what a decode of a downloaded `best.pt` needs. The WER ledger's
# anchor is measured at these two defaults. See CLAUDE.md.
average=10

# Train with nothing decided by a validation loss: `conf/opts/fixed.yaml`
# cuts the learning rate at set epochs and `average` takes the last ones.
fixed_schedule=false
# Train on all of `${full_set}`, the validation readers included. Their loss
# then chooses nothing, so this needs `fixed_schedule`.
full_data=false
# Train with MMI: the denominator is the topology composed with a phone
# trigram of the training transcripts, which stage 3 writes.
mmi=false
# Give a phone different tokens after different phones. Stage 3 ties the
# pairs by how often each occurs in the training transcripts, so a network
# trained with this needs it again to decode. Kaldi's own decoder is skipped:
# its graph has one token set for each phone.
context_dependent=false
# Whether those tokens also differ by the phone's position in the word, which
# a network trained with it needs again to decode. Nothing without
# `context_dependent`.
context_position=false
ngpu=1
topos="ctc"

corpus=./corpus
data_url=www.openslr.org/resources/31
lm_url=www.openslr.org/resources/11

# **Validation is held-out training readers, not the test set.** The
# validation loss picks the epochs that are averaged and sets the learning
# rate, so validating on `dev_clean_2`, as this did until 28 December, let
# the test set choose the model. Stage 1 splits `${full_set}` in two.
#
# These are the five readers with the least audio, three female and two
# male: 137 of 1,519 utterances and about 9% of the audio, so the most
# voices for the least training data.
full_set=train_clean_5
valid_readers="1737 32 7312 669 2136"
train_set=${full_set}_tr
dev_set=${full_set}_cv
recog_sets="dev_clean_2"
# `conformer-large` at dropout 0.2, which is what the WER ledger anchors
# on. Its best epoch reads 26.10% against `conformer.yaml`'s 28.77%, both
# rescored with `tglarge`. The order is the one CLAUDE.md prescribes -- measure,
# re-anchor, then change the default -- so this line moved after the
# re-anchoring and not before it.
model=conformer-large
hydra_opts=""

# The language directory Kaldi's preparation produces, and the one carrying
# the small 3-gram G.fst that decoding composes against. "nosp" is Kaldi's
# own name for a lexicon without word-position-dependent silence modelling.
lang=data/lang_nosp

#   0  download the corpus and the language model
#   1  data, dict and lang              5  train
#   2  features and CMVN                 6  predict
#   3  topologies                        7  decode
#   4  the LM and the decoding graphs    8  align against the reference
#                                        9  align against the decoding output
#                                       10  decode again with k2, for comparison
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

# **Derived after the options are parsed, not before, and run 47208675051
# is why.** A shell assignment expands immediately, so
# `test_lang=data/lang_nosp_test_${lm}` written above the
# `parse_options.sh` call froze `${lm}` at its default: `--lm tgmed`
# arrived too late, `run/format_lm.sh` wrote
# `data/lang_nosp_test_tgmed` from the flag while `prepare_graph.sh` was
# handed `data/lang_nosp_test_tgsmall` from the stale variable, and the
# run died on a missing `L_disambig.fst`. It failed loudly only by luck:
# had that directory existed, the graph would have composed a tgmed `G`
# against a tgsmall lexicon directory and decoded quietly worse.
#
# Anything derived from an option belongs below this line.
test_lang=data/lang_nosp_test_${lm}

if [ "${full_data}" = "true" ]; then
    if [ "${fixed_schedule}" != "true" ]; then
        echo "$0: --full_data true trains on the validation readers, so it"
        echo "$0: needs --fixed_schedule true."
        exit 1
    fi
    train_set=${full_set}
fi

# **Whether stages 1 and 3 compile the binary FSTs, which follows from
# whether Kaldi's lane will read them.** `prepare-lang` and
# `prepare_topo.sh` default to `--compile-fsts auto`, which decides by
# `shutil.which`: with OpenFST on PATH they write `L.fst`,
# `L_disambig.fst` and `T.fst`, and the **only** consumer of those is
# `run/prepare_graph.sh` -- Kaldi's lane. Nothing of BenNevis's reads a
# compiled FST: training reads `k2/L.fst.txt`, the decode builds its
# graph in k2, and `Lang`'s `fstprint` fallback is reached only when
# `k2/L.fst.txt` is absent, which stage 3's `--lexicon` prevents.
#
# So with the lane off the recipe asks for none, and that is what makes
# **every** stage free of OpenFST rather than only the decode. `auto`
# would otherwise compile them whenever the binaries happened to be
# installed -- work nothing reads, and enough to make a
# no-OpenFST proof fail on the detection rather than on the claim.
compile_fsts=false
if [ "${kaldi_decode}" = "true" ]; then
    compile_fsts=auto
fi

# **Stage 11 reads the graph stage 4 builds, so asking for one without
# the other is incoherent and is refused here.** Left to run it would
# die inside `fstprint` on a missing `TLG.fst`, which says nothing about
# the flags -- the same shape as the stage-10 settings trap, where a
# mismatch produced a plausible-looking failure four stages from its
# cause.
if [ "${kaldi_graph}" = "true" ] && [ "${kaldi_decode}" != "true" ]; then
    echo "$0: --kaldi_graph true needs --kaldi_decode true: stage 11" >&2
    echo "$0: reads the TLG.fst that stage 4 builds with OpenFST." >&2
    exit 1
fi

# Kaldi's decoder, which has no graph for context-dependent tokens.
kaldi_search=${kaldi_decode}
if [ "${context_dependent}" = "true" ]; then
    if [ "${kaldi_graph}" = "true" ]; then
        echo "$0: --kaldi_graph true cannot decode context-dependent tokens" >&2
        exit 1
    fi
    kaldi_search=false
fi

# The training directory stage 5 reads, which is the perturbed copy when
# there is one. Derived here rather than written out at each use, so that
# a stage cannot be converted to the perturbed data while another is left
# on the original -- which would train on fifteen hours and normalise
# against five.
train_data=data/${train_set}
if [ "${speed_perturb}" = true ]; then
    train_data=data/${train_set}_sp
fi

if want_stage 0; then
    echo "$0: stage 0: download the corpus and the language model"
    # local/download.py, not Kaldi's two scripts, and it is handed the
    # model this recipe decodes with rather than a flag meaning "all of
    # them". That used to be `--all-lms` whenever ${lm} was not tgsmall,
    # which priced the one affordable upgrade at the cost of the
    # unaffordable one: tgmed is 34MB and worth 1.27 points, while
    # all-or-nothing also fetched the 759MB tglarge that *cannot be
    # used*, exceeding a 16GiB runner for Kaldi's fstdeterminizestar and
    # for our graph build alike. At openslr's measured 68 KB/s those
    # 759MB are over three hours. `--lms ${lm}` fetches 40MiB for tgmed
    # and 20MiB for tgsmall, so the choice costs what it is worth.
    # shellcheck disable=SC2086
    # `${rescore_lm}` is unquoted so that an empty one asks for
    # nothing: with it set, stage 10 needs that model on disc as well,
    # and discovering it is missing after a twenty-minute decode is the
    # avoidable half of this.
    local/download.py --corpus ${corpus} --data-url ${data_url} \
        --lm-url ${lm_url} --lm-dir data/local/lm --lms ${lm} ${rescore_lm} \
        --parts dev-clean-2 train-clean-5 || exit 1;
fi

if want_stage 1; then
    echo "$0: stage 1: data, dict and lang"
    # local/data_prep.py and local/prepare_dict.py, not Kaldi's. Both
    # were symlinks into egs/librispeech/s5/local/, and with them stage 1
    # needed no Kaldi checkout at all. The dictionary script is stages 3
    # and 4 of Kaldi's: the grapheme-to-phoneme stages need Sequitur and
    # Subversion, only matter for words outside the supplied lexicon, and
    # the recipe already skipped them with --stage 3.
    for part in dev-clean-2 train-clean-5; do
        local/data_prep.py ${corpus}/LibriSpeech/${part} \
            data/$(echo ${part} | sed s/-/_/g) || exit 1;
    done
    # Before stage 2 perturbs the training half, so no resampled copy of a
    # held-out reader is trained on.
    # shellcheck disable=SC2086
    local/hold_out.py data/${full_set} data/${full_set}_tr data/${dev_set} \
        --readers ${valid_readers} || exit 1;
    local/prepare_dict.py data/local/lm data/local/dict_nosp || exit 1;
    # prepare_lang.sh in Python. The settings are prepare_lang.sh's own
    # defaults and are passed explicitly rather than left implicit,
    # because stage 3 and stage 10 both have to state them and
    # tests/recipes/test_lexicon_settings.py checks all three agree -- a
    # mismatch builds a lexicon that is wrong rather than broken.
    python3 -m BenNevis.lm prepare-lang \
        --position-dependent-phones true --sil-prob 0.5 \
        --compile-fsts ${compile_fsts} \
        data/local/dict_nosp "<UNK>" ${lang} || exit 1;
fi

if want_stage 2; then
    echo "$0: stage 2: features and CMVN"
    fbankdir=fbank
    cmvndir=cmvn
    # Before the features, because the perturbed copy is what they are
    # extracted from -- `utt2speed` is read by make_fbank.py, which
    # resamples as it reads each waveform rather than storing three
    # copies of the corpus.
    if [ "${speed_perturb}" = true ]; then
        run/perturb_speed.py data/${train_set} ${train_data} \
            || { echo "$0: perturb_speed.py failed" >&2; exit 1; }
    fi
    # Over **directories** rather than names, because the training one is
    # `${train_data}` and may be the perturbed copy. The previous form
    # looped over names and prefixed `data/`, which would have needed a
    # `basename` here to undo what the variable already holds.
    for x in ${train_data} data/${dev_set} $(printf 'data/%s ' ${recog_sets}); do
        run/make_fbank.py --conf conf/fbank.conf --compress \
            --write-utt2num-frames --ark-dir ${x}/${fbankdir} ${x} \
            || { echo "$0: make_fbank.py failed for ${x}" >&2; exit 1; }
        run/compute_cmvn_stats.py --output ${x}/${cmvndir} ${x} || exit 1;
        run/fix_data_dir.py ${x} || exit 1;
        run/apply_cmvn.py ${x} || exit 1;
    done
fi

if want_stage 3; then
    echo "$0: stage 3: topologies"
    context_opts=""
    if [ "${context_dependent}" = "true" ]; then
        # The unperturbed text, so that the tying is the same with or
        # without `speed_perturb`.
        context_opts="--context-text data/${train_set}/text"
        context_opts="${context_opts} --context-position ${context_position}"
    fi
    for topo in ${topos}; do
        run/prepare_topo.sh \
            --lexicon data/local/dict_nosp/lexicon.txt --sil-prob 0.5 --position-dependent-phones true \
            --compile-fsts ${compile_fsts} ${context_opts} \
            --topo ${topo} ${lang} data/lang_${topo} || exit 1;
        # Without `mmi` as well, because predicting with an MMI checkpoint
        # reads it. The two settings are the lexicon's, as above.
        python3 -m BenNevis.lm phone-lm \
            --sil-prob 0.5 --position-dependent-phones true \
            data/${train_set}/text data/local/dict_nosp/lexicon.txt \
            data/lang_${topo}/k2/phones.txt \
            > data/lang_${topo}/k2/phone_lm.txt || exit 1;
    done
fi

if want_stage 4; then
    echo "$0: stage 4: the language model and the decoding graphs"
    if [ "${kaldi_decode}" != "true" ]; then
        echo "$0: stage 4 is Kaldi's decoding lane and is off; pass"
        echo "$0: --kaldi_decode true to build G.fst and TLG.fst."
    else
    # The LM formatting used to run in stage 1, which made stage 1 need
    # Kaldi and OpenFST for an artefact only decoding reads. It belongs
    # here, beside the graphs it feeds, so that everything training needs
    # is Kaldi-free.
    #
    # run/format_lm.sh, not local/format_lms.sh: Kaldi's ends in
    # utils/validate_lang.pl, which validates a GMM language directory
    # and requires nine files BenNevis does not write because nothing but
    # a decision-tree build and an HMM topology reads them. See that
    # script's header.
    run/format_lm.sh --src-dir ${lang} --suffix ${lm} data/local/lm || exit 1;
    for topo in ${topos}; do
        run/prepare_graph.sh --topo ${topo} ${test_lang} \
            data/local/lang_${lm}_${topo}_tmp \
            data/lang_test_${lm}_${topo} || exit 1;
    done
    fi
fi

# Which checkpoint stage 6 predicts with, and what stage 5 must save for it.
# Before ${hydra_opts} on the command line, so an explicit value there wins.
checkpoint=best.pt
save_opts=""
average_opts=""
if [ ${average} -gt 0 ]; then
    checkpoint=avg${average}.pt
    save_opts="trainer.save_top_k=${average}"
fi
if [ "${fixed_schedule}" = "true" ]; then
    if [ ${average} -eq 0 ]; then
        echo "$0: --fixed_schedule true needs --average, since best.pt is"
        echo "$0: chosen by the validation loss."
        exit 1
    fi
    # Every epoch is kept, because the trainer deletes by validation loss.
    save_opts="opts=fixed trainer.save_top_k=1000"
    average_opts="--last"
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
        if [ "${mmi}" = "true" ]; then
            torchrun --standalone --nproc_per_node=${ngpu} \
                run/train.py \
                data.lang=data/lang_${topo} \
                data.train_ds=${train_data} \
                data.valid_ds=data/${dev_set} \
                model=${model} \
                loss.kwargs.den_lm=data/lang_${topo}/k2/phone_lm.txt \
                logger.name=${model}-${topo} \
                hydra.run.dir=exp/${model}-${topo} \
                ${save_opts} ${hydra_opts} || exit 1;
        elif [ ${topo} == "ctc" ]; then
            torchrun --standalone --nproc_per_node=${ngpu} \
                run/train.py \
                data.lang=data/lang_${topo} \
                data.train_ds=${train_data} \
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
                data.train_ds=${train_data} \
                data.valid_ds=data/${dev_set} \
                model=${model} \
                logger.name=${model}-${topo} \
                hydra.run.dir=exp/${model}-${topo} \
                ${save_opts} ${hydra_opts} || exit 1;
        fi
        if [ ${average} -gt 0 ]; then
            ./run/average_checkpoints.py --count ${average} ${average_opts} \
                exp/${model}-${topo}/checkpoints || exit 1;
        fi
    done
fi

if want_stage 6; then
    echo "$0: stage 6: predict"
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            # **Stage 3's language directory, as the GPU lane has
            # always done.** `tools/kaggle/train.py` passes
            # `data/lang_${topo}` here and says why: "nothing in
            # prediction reads the grammar, and
            # `data/lang_test_tgsmall_<topo>` is stage 4's, which needs
            # OpenFST the image has not got". The recipe simply never
            # followed, so prediction -- which is ours -- depended on
            # Kaldi's lane for four symbol tables stage 3 writes.
            #
            # `Dataset` builds a plain `Lang(lang_dir)`, which reads
            # `words.txt`, `phones.txt`, `k2/tokens.txt` and
            # `phones/align_lexicon.int` -- the last unconditionally,
            # through `load_align_lexicon()`, which is the one the
            # comparison missed until #192.
            #
            # **The two routes have already been compared on one
            # checkpoint and agree to the word.** Run 47186493386
            # predicted from stage 4's directory and scored 35.22% with
            # 4,502 substitutions, 2,335 deletions and 255 insertions;
            # the Kaggle session that trained
            # `mini-librispeech-ctc-tuned-ep47` predicted from stage
            # 3's and reported the same four numbers. Every Kaggle
            # reading in this project was produced this way.
            ./run/predict.sh --ngpu ${ngpu} \
                data/${x} data/lang_${topo} \
                exp/${model}-${topo}/checkpoints/${checkpoint} \
                exp/${model}-${topo}/pred_${x} || exit 1;
        done
    done
fi

if want_stage 7; then
    echo "$0: stage 7: decode"
    if [ "${kaldi_search}" != "true" ]; then
        echo "$0: stage 7 is Kaldi's decode_faster and is off; pass"
        echo "$0: --kaldi_decode true to run it. Stage 10 is ours."
    else
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            ./run/decode_faster.sh --nj ${nj} \
                data/${x} data/lang_test_${lm}_${topo} \
                exp/${model}-${topo}/pred_${x} \
                exp/${model}-${topo}/dec_${x} || exit 1;
        done
    done
    fi
fi

if want_stage 8; then
    echo "$0: stage 8: align against the reference"
    # **Stage 3's language directory, which takes OpenFST out of
    # alignment.** `bin/align.py` builds
    # `Lang(..., load_topo=True, load_lexicon=True)`, and `Lang` reaches
    # the lexicon by one of three routes: the `k2/L_inv.pt` cache, then
    # `k2/L.fst.txt` in pure Python, then `fstprint L.fst` with a
    # warning. Stage 4's directory has **no** `k2/L.fst.txt` -- its
    # `prepare_topo.sh` call passes no `--lexicon`, which the recipe
    # announces every run -- so alignment took the third route and
    # needed OpenFST. Stage 3's directory has the Python one.
    #
    # Safe because the two directories agree on every file either
    # consumer reads, measured in run 47787009421: six tables
    # identical, `L.fst` among them. That one matters most here --
    # it reaches stage 4's directory through three copies, so it is
    # where a chain of `cp` would have shown a difference, and it is
    # what makes `k2/L.fst.txt` and `fstprint L.fst` provably one
    # lexicon rather than two routes anybody hoped agreed.
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            run/align.sh --nj ${nj} data/${x} data/lang_${topo} \
                exp/${model}-${topo}/pred_${x} || exit 1;
        done
    done
fi

if want_stage 9; then
    echo "$0: stage 9: align against the decoding output"
    if [ "${kaldi_search}" != "true" ]; then
        echo "$0: stage 9 aligns Kaldi's decode, which is off. Ours is"
        echo "$0: aligned by stage 10, where the hypothesis exists."
    else
    # Stage 3's directory, for the reason stage 8 gives.
    #
    # **This stage aligns Kaldi's decode, and ours is aligned by stage
    # 10 -- because 9 comes before 10.**
    #
    # #191 pointed this at `dec_k2_${x}`, the output of the search this
    # project keeps, which is the right hypothesis to align. It is also
    # written by **stage 10**, and this is stage 9: the no-OpenFST proof
    # run died here on `Cannot find
    # exp/conformer-ctc/dec_k2_dev_clean_2/aw_1.0/hyp.wrd.txt`. The
    # ordering had been sound only while Kaldi's decode at stage 7 was
    # the only one.
    #
    # No test could have caught it -- every one of them reads this file
    # statically, and nothing in the text says which stage writes what.
    # A run did, which is the third time a stage-order assumption in
    # this recipe has been settled that way.
    #
    # So the alignment of our decode moved to stage 10, next to the
    # decode that produces it, and this stage keeps Kaldi's and is
    # gated on Kaldi's lane. Each hypothesis is aligned by the stage
    # that made it, which is the arrangement that cannot go stale.
    for topo in ${topos}; do
        for x in ${recog_sets}; do
            run/align.sh --nj ${nj} data/${x} data/lang_${topo} \
                exp/${model}-${topo}/pred_${x} \
                exp/${model}-${topo}/dec_${x}/aw_1.0-ma_5000-bm_32 || exit 1;
        done
    done
    fi
fi

# Beside stage 7 rather than in place of it, so one run decodes the same
# models both ways. On yesno the two agreed on all eight topologies, error
# for error -- but yesno has 232 reference words and nought to one error per
# topology, so that showed the pipeline was wired correctly and nothing about
# how the two searches behave when pruning actually bites. This recipe is
# where that gets tested: five hours of audio, a 200k-word lexicon and a real
# 3-gram, so there are errors for the two to disagree about.
#
# The settings are this recipe's, not yesno's, and both differ: stage 1
# builds the lexicon with --sil-prob 0.5 and position-dependent phones,
# so these must say the same. Getting either wrong builds a lexicon FST
# that is wrong rather than one that fails.
#
# The ARPA is the same model `run/format_lm.sh` built Kaldi's `G` from,
# because both follow `${lm}` -- so stage 7 and stage 10 decode against
# one grammar and the comparison stays a comparison of searches.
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
                # scale this project has ever decoded at -- it was
                # inherited from `decode_faster.sh` and never swept,
                # while the readings it produced run at a 19.4% deletion
                # rate. A scale above one trusts the acoustics more
                # relative to the grammar, which is the direction a
                # deletion-heavy lattice wants.
                for as in ${acoustic_scales}; do
                    as_opt=""
                    as_tag=""
                    # `decode_k2.py` writes its output under
                    # `aw_<acoustic_scale>`, so the alignment below has
                    # to name the same scale the decode used. With
                    # `default` the recipe passes no flag and the
                    # decoder's own default applies -- 1.0, which
                    # `test_the_acoustic_weight_matches_the_decoders_default`
                    # couples to `run/decode_k2.py` so this cannot drift
                    # silently.
                    as_dir="1.0"
                    if [ "${as}" != "default" ]; then
                        as_opt="--acoustic_scale ${as}"
                        as_tag="_as${as}"
                        as_dir="${as}"
                    fi
                    # The rescoring flags travel together or not at
                    # all: `--rescore-arpa` without the other two is
                    # refused by `decode_k2.py`, which is the right
                    # place for it -- but refused *there* means after
                    # the graph is built, so passing them as one group
                    # is what keeps that unreachable.
                    rs_opt=""
                    rs_tag=""
                    if [ -n "${rescore_lm}" ] && [ -n "${rescore_nn}" ] \
                        && [ -z "${interpolate}" ]; then
                        echo "$0: rescore_lm and rescore_nn are alternatives:" \
                            "the n-best list is rescored once, and two" \
                            "models applied twice is not any model's score" \
                            "of anything. To use both, set interpolate to a" \
                            "weight in [0, 1] -- or several, comma-separated," \
                            "which sweeps them in one decode -- which prices" \
                            "them as one mixed model" 1>&2
                        exit 1
                    fi
                    if [ -n "${interpolate}" ]; then
                        if [ -z "${rescore_lm}" ] || [ -z "${rescore_nn}" ]; then
                            echo "$0: interpolate needs both rescore_lm and" \
                                "rescore_nn: it mixes two models into one," \
                                "and with a single model there is nothing" \
                                "to mix it with" 1>&2
                            exit 1
                        fi
                        if [ ! -f "${rescore_nn}" ]; then
                            echo "$0: ${rescore_nn} does not exist;" \
                                "discovering that after a twenty-minute" \
                                "decode is the avoidable half of this" 1>&2
                            exit 1
                        fi
                        rs_opt="--rescore-arpa"
                        rs_opt="${rs_opt} data/local/lm/lm_${rescore_lm}.arpa.gz"
                        rs_opt="${rs_opt} --rescore-lm ${rescore_nn}"
                        rs_opt="${rs_opt} --interpolate ${interpolate}"
                        rs_opt="${rs_opt} --interpolate-level"
                        rs_opt="${rs_opt} ${interpolate_level}"
                        # **`_rsmix` and not a weight in the name.** The
                        # WER gate matches stage 10's tag vocabulary --
                        # `_cb`, `_as`, `_rs` -- and `_rs0.5` would put a
                        # full stop in a directory name that the pattern
                        # `_rs[^_]+` does admit but that reads as a
                        # version number. A sweep would write one
                        # directory per weight and the gate takes the
                        # last sorted, so the weight belongs in the log
                        # and the ledger rather than in the path.
                        rs_tag="_rsmix"
                        if [ "${interpolate_level}" = "word" ]; then
                            # Still inside `_rs[^_]+`, which is the tag
                            # vocabulary the WER gate matches, and
                            # distinct so a per-word run and a
                            # sentence-level one keep their own figures.
                            rs_tag="_rsmixw"
                        fi
                    elif [ -n "${rescore_lm}" ]; then
                        rs_opt="--rescore-arpa"
                        rs_opt="${rs_opt} data/local/lm/lm_${rescore_lm}.arpa.gz"
                        rs_tag="_rs${rescore_lm}"
                    elif [ -n "${rescore_nn}" ]; then
                        if [ ! -f "${rescore_nn}" ]; then
                            echo "$0: ${rescore_nn} does not exist;" \
                                "discovering that after a twenty-minute" \
                                "decode is the avoidable half of this" 1>&2
                            exit 1
                        fi
                        rs_opt="--rescore-lm ${rescore_nn}"
                        # **`_rsnn` and not `_nn`.** The WER gate finds a
                        # decode directory by matching stage 10's own tag
                        # vocabulary -- `_cb`, `_as`, `_rs` -- and a tag
                        # outside it would leave `decode_outputs` unable
                        # to see this run's hypotheses, which is #219's
                        # defect exactly: the gate then falls through to
                        # Kaldi's and scores the wrong decoder.
                        rs_tag="_rsnn"
                    fi
                    # **The oracle asks for the same list, so it is added
                    # here and carries no tag of its own.** It writes
                    # `hyp.wrd.oracle.trn` and `results.wrd.oracle.txt`
                    # *inside* the directory the reading is in, so a tag
                    # would do two harmful things at once: put the suffix
                    # outside the gate's own `_cb`/`_as`/`_rs`
                    # vocabulary, which is #219's defect and leaves
                    # `decode_outputs` scoring Kaldi's hypotheses
                    # instead of this run's, and name the directory after
                    # a figure that is a bound rather than a reading.
                    if [ "${oracle}" = "true" ]; then
                        rs_opt="${rs_opt} --oracle"
                    fi
                    # **One place, because three consumers want it.** The
                    # two rescorers and the oracle each need the search to
                    # keep a lattice and enumerate a list, and the pair of
                    # flags was written out once per branch -- which is
                    # how the branches come to disagree about `nbest`.
                    if [ -n "${rs_opt}" ]; then
                        rs_opt="${rs_opt} --nbest ${nbest}"
                        rs_opt="${rs_opt} --lattice-beam ${lattice_beam}"
                    fi
                    search_opt=""
                    if [ "${determinise_lg}" = "true" ]; then
                        search_opt="--determinise-lg"
                    fi
                    if [ -n "${max_active}" ]; then
                        search_opt="${search_opt} --max_active ${max_active}"
                    fi
                    out="exp/${model}-${topo}/dec_k2_${x}${cb_tag}${as_tag}${rs_tag}"
                    echo "$0: stage 10: k2 decode, closure beam ${cb}, acoustic scale ${as}"
                    # **Stage 3's language directory, not stage 4's, and
                    # that is goal 2 rather than tidiness.** This read
                    # `data/lang_test_${lm}_${topo}`, which stage 4
                    # builds with OpenFST -- so our own decode depended
                    # on Kaldi's lane for four symbol tables it could
                    # have had from stage 3. `tools/kaggle/train.py` has
                    # always passed `data/lang_${topo}` and decoded
                    # perfectly well; the conformer's 31.77% came that
                    # way.
                    #
                    # Measured rather than argued, in run 47593176849:
                    # `compare_lang_tables.py` reports all four tables
                    # the decode reads -- words.txt, phones.txt,
                    # k2/tokens.txt and k2/phones.txt -- byte-identical
                    # between the two directories, so this cannot move a
                    # WER. The construction alone was not evidence: the
                    # two `prepare_topo.sh` invocations pass different
                    # lexicon flags.
                    python3 run/decode_k2.py \
                        data/${x} data/lang_${topo} \
                        exp/${model}-${topo}/pred_${x} "${out}" \
                        --lexicon data/local/dict_nosp/lexicon.txt \
                        --arpa data/local/lm/lm_${lm}.arpa.gz \
                        --topo ${topo} \
                        --nj ${nj} \
                        --sil_prob 0.5 \
                        --position_dependent_phones \
                        ${search_opt} \
                        ${cb_opt} \
                        ${as_opt} \
                        ${rs_opt} \
                        || { echo "$0: decode_k2.py failed for ${topo}/${x} at closure beam ${cb}, acoustic scale ${as}" >&2; exit 1; }
                    # **The alignment of our own hypothesis, here rather
                    # than in stage 9.** #191 put it in stage 9, which
                    # runs *first*, so it looked for a directory this
                    # stage had not written yet and the no-OpenFST proof
                    # run died on the missing `hyp.wrd.txt`. Aligning a
                    # decode in the stage that produced it is the
                    # arrangement that cannot go stale, and it needs no
                    # knowledge of which stage number comes first.
                    #
                    # `${out}` rather than a rebuilt path: the decode
                    # was just told to write there, so there is nothing
                    # to keep in step. `aw_1.0` and the sweep tags were
                    # the part that could drift, and this does not
                    # spell them.
                    run/align.sh --nj ${nj} data/${x} data/lang_${topo} \
                        exp/${model}-${topo}/pred_${x} \
                        "${out}/aw_${as_dir}" \
                        || { echo "$0: align.sh failed for ${topo}/${x}" >&2; exit 1; }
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
                graph_lang=data/lang_test_${lm}_${topo}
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
