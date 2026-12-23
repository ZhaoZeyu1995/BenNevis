"""
Every ledger's WER gate, for whichever recipe was actually run.

Tier 3 (`kaldi`): it inspects what a recipe left behind, like
`test_yesno.py`, and runs in the nightly rather than driving anything.

**This exists because `tests/golden/wer/mini_librispeech.json` was a gate
that no run had ever read.** `test_yesno.py` resolves its recipe from
`BENNEVIS_YESNO_DIR`, defaulting to `egs/yesno/asr`, and its ledger path
is a module constant -- so on a mini-librispeech nightly every one of its
tests skipped. Run 46166589174 reported `196 skipped, 1961 deselected`
and a 47.21% WER that nothing compared with the 48.6% the ledger allows.

That is the third time a corpus path as a module constant has left
committed data unread: `test_against_reference.py` needed
`test_corpora.py` written beside it to discover captures, and
`test_ledger.py` had to glob `tests/golden/wer/*.json` for the same
reason. So this discovers ledgers rather than listing them, and a new
corpus is gated by committing its ledger.

**A skip here is a failure when the recipe was run.** The whole defect
being fixed is a silent skip, so pointing `BENNEVIS_RECIPE` at the recipe
the workflow ran makes its ledger mandatory -- absent output then fails
instead of passing quietly. Without that variable every ledger is
optional, which is what a developer running one recipe locally wants.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import json
import os
import re
from pathlib import Path

import pytest
import yaml

from BenNevis.utils.scoring import read_trn, score

TESTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TESTS_DIR.parent
LEDGER_DIR = TESTS_DIR / "golden" / "wer"

#: `decode_faster.sh`'s default parameters, which name its output
#: directory. `decode_k2.py`'s is `aw_1.0` alone.
#: The suffixes stage 10 appends to its output directory, as `run.sh`
#: composes them: `_cb<closure beam>`, `_as<acoustic scale>` and
#: `_rs<rescoring model>`, in that order and any of them absent. Named
#: here so the gate matches the recipe's vocabulary rather than any
#: trailing characters -- see `decode_outputs`.
DECODE_TAGS = re.compile(r"(_cb[^_]+|_as[^_]+|_rs[^_]+)+")

KALDI_DECODE_DIR = "aw_1.0-ma_5000-bm_32"
K2_DECODE_DIR = "aw_1.0"


def ledgers():
    """
    Every committed ledger, as (corpus, path) pairs.

    Returns
    -------
    List[Tuple[str, Path]]
        Byte-sorted by file name, so the parametrise ids are stable.
    """
    return [(path.stem, path) for path in sorted(LEDGER_DIR.glob("*.json"))]


def recipe_for(corpus: str) -> Path:
    """
    The recipe directory a ledger belongs to.

    Arguments
    ---------
    corpus: str
        The ledger's file stem, such as `yesno` or `mini_librispeech`.

    Returns
    -------
    Path
        `egs/<corpus>/asr`. Both recipes with a ledger are named this
        way, and `test_ledger.py` already requires a ledger to match a
        recipe that trains what it records.
    """
    return REPO_ROOT / "egs" / corpus / "asr"


def required_corpus():
    """
    The corpus whose ledger must not skip, or None.

    Returns
    -------
    Optional[str]
        Taken from `BENNEVIS_RECIPE`, which the nightly sets to the
        recipe it ran -- `egs/mini_librispeech/asr` gives
        `mini_librispeech`.
    """
    value = os.environ.get("BENNEVIS_RECIPE", "").strip().rstrip("/")
    if not value:
        return None
    parts = Path(value).parts
    return parts[-2] if len(parts) >= 2 else None


def model_for(corpus: str, ledger: dict) -> str:
    """
    The model whose output is gated: the one dispatched, else the ledger's.

    The nightly takes a `model` input and the recipe writes to
    `exp/<model>-<topology>`, so reading the ledger's name alone looked
    in `exp/conformer-ctc` after run 50675751001 had written
    `exp/conformer-large-ctc`: a finished decode reported as a failure.

    The ceiling stays the ledger's. It belongs to the corpus's default
    model, so another model is asked to be no worse than that one.

    Arguments
    ---------
    corpus: str
        The ledger's corpus.
    ledger: dict
        The parsed ledger.

    Returns
    -------
    str
        `BENNEVIS_MODEL` when it is set and `BENNEVIS_RECIPE` names this
        corpus, since a dispatch says nothing about any other corpus's
        output. The ledger's `model` otherwise.
    """
    dispatched = os.environ.get("BENNEVIS_MODEL", "").strip()
    if dispatched and required_corpus() == corpus:
        return dispatched
    return ledger["model"]


def skip_or_fail(corpus: str, reason: str) -> None:
    """
    Skip, unless this is the corpus the workflow said it ran.

    Arguments
    ---------
    corpus: str
        The ledger's corpus.
    reason: str
        What was missing.

    Raises
    ------
    AssertionError
        When `BENNEVIS_RECIPE` names this corpus, because then the output
        should be there and a skip is the defect this module exists for.
    """
    if required_corpus() == corpus:
        raise AssertionError(
            f"BENNEVIS_RECIPE names {corpus}, so its ledger must be gated, "
            f"but {reason}. A silent skip here is the defect this module "
            f"was written for."
        )
    pytest.skip(reason)


def decode_outputs(recipe: Path, model: str, topology: str, test_set: str):
    """
    Where each decoder left its hypotheses.

    Arguments
    ---------
    recipe: Path
        The recipe directory.
    model: str
        The ledger's model name.
    topology: str
        The topology.
    test_set: str
        The ledger's test set.

    Returns
    -------
    Dict[str, Path]
        `"python"` and/or `"kaldi"` to a `hyp.wrd.trn` that exists.
    """
    experiment = recipe / "exp" / f"{model}-{topology}"
    candidates = {}

    # **Globbed, because stage 10's directory carries the tuning in its
    # name and a default change renames it.** `run.sh` writes
    # `dec_k2_${x}${cb_tag}${as_tag}${rs_tag}`, so making `rescore_lm`
    # default to `tglarge` in #219 moved the output from
    # `dec_k2_dev_clean_2` to `dec_k2_dev_clean_2_rstglarge` -- and this
    # function, which named the first exactly, stopped finding it. The
    # gate then fell through to Kaldi's hypotheses and scored the wrong
    # decoder: it passed once by luck and then failed a run whose own
    # output was well inside the ledger.
    #
    # That is this file's own most-repeated shape -- a path or a name
    # written out in two places and kept in step by hand -- and the same
    # defect as `"G.fst" in name` matching `LG.fst.txt` from the other
    # direction: there a substring matched too much, here an exact name
    # matched too little.
    #
    # **Matched against the recipe's own tag vocabulary, not against any
    # suffix.** A bare `dec_k2_{test_set}*` glob would also match another
    # recognition set whose name begins with this one -- `dec_k2_test`
    # would take `dec_k2_test_clean`'s hypotheses -- and gating one set's
    # WER on another's output is the same "wrong rather than broken"
    # shape as every path defect in this repository. `run.sh` composes
    # the suffix from exactly three tags, `_cb<beam>`, `_as<scale>` and
    # `_rs<model>`, so the remainder after the set's name must be a
    # sequence of those and nothing else.
    #
    # Sorted and last, so a sweep that writes several directories yields
    # the most tuned rather than one chosen by filesystem order; a run
    # with a single directory is unaffected.
    for directory in sorted(experiment.glob(f"dec_k2_{test_set}*")):
        suffix = directory.name[len(f"dec_k2_{test_set}") :]
        if suffix and not DECODE_TAGS.fullmatch(suffix):
            continue
        hypothesis = directory / K2_DECODE_DIR / "hyp.wrd.trn"
        if hypothesis.is_file():
            candidates["python"] = hypothesis

    kaldi = experiment / f"dec_{test_set}" / KALDI_DECODE_DIR / "hyp.wrd.trn"
    if kaldi.is_file():
        candidates["kaldi"] = kaldi
    return candidates


def ceiling_for(ledger: dict, topology: str, which: str):
    """
    The WER this reading is held to, and why it is not always `max_wer`.

    **`decode-faster` cannot reach a rescored anchor's ceiling, and
    judging it against one is a gate that can only fail.** It keeps no
    lattice, so it has no n-best list to rescore: its reading of a set of
    posteriors is systematically about a point and a half worse than
    ours, while `max_wer` is the anchor plus an allowance measured on the
    **rescored** figure. Run 49671337331 failed on exactly that -- 31.74%
    from `decode-faster` against a 31.5 ceiling sized for 28.56% -- while
    our own output scored 30.03% and the gate never looked at it.

    So where the anchor rescores and only Kaldi's hypotheses are present,
    the allowance is taken from `kaldi_wer`, the quantity this reading is
    comparable with. **The reading is still gated** -- a `decode-faster`
    that collapsed would still fail -- against the figure it can actually
    be held to. Everything else keeps `max_wer`.

    Arguments
    ---------
    ledger: dict
        The parsed ledger.
    topology: str
        The topology being gated.
    which: str
        `"python"` or `"kaldi"`, the decoder the hypotheses came from.

    Returns
    -------
    Tuple[float, str]
        The ceiling, and a note naming why it differs from `max_wer`.
    """
    entry = ledger["topologies"][topology]
    ceiling = entry["max_wer"]
    if which != "kaldi" or not ledger.get("measured", {}).get("rescore_lm"):
        return ceiling, ""
    allowance = ceiling - entry["measured_wer"]
    return (
        entry["kaldi_wer"] + allowance,
        (
            f" (judged against kaldi_wer {entry['kaldi_wer']}% plus the "
            f"ledger's {allowance:.2f}-point allowance, because "
            f"decode-faster keeps no lattice and cannot rescore, while "
            f"the anchor does)"
        ),
    )


def cases():
    """
    Every (corpus, topology) the ledgers record.

    Returns
    -------
    List[Tuple[str, Path, str]]
        Corpus, ledger path and topology.
    """
    found = []
    for corpus, path in ledgers():
        with open(path, "r", encoding="utf-8") as handle:
            ledger = json.load(handle)
        for topology in sorted(ledger["topologies"]):
            found.append((corpus, path, topology))
    return found


CASES = cases()


def test_some_ledger_was_discovered():
    """
    A parametrised suite over an empty list passes, which is how the
    `G.fst` gate in #41 became a test that could not fail.
    """
    assert CASES, f"no ledger found under {LEDGER_DIR}"


@pytest.mark.kaldi
@pytest.mark.parametrize(
    "corpus, path, topology",
    CASES,
    ids=[f"{corpus}-{topology}" for corpus, _path, topology in CASES],
)
def test_wer_is_within_the_ledger(corpus, path, topology):
    """
    The gate itself: the Python search's WER against `max_wer`.

    `measured_wer` is BenNevis's own search, so that is what is scored
    when its output is present. Kaldi's is a cross-check recorded beside
    it rather than the measurement, and it disappears with Kaldi.
    """
    with open(path, "r", encoding="utf-8") as handle:
        ledger = json.load(handle)
    model = model_for(corpus, ledger)
    test_set = ledger["test_set"]
    recipe = recipe_for(corpus)

    if not (recipe / "exp").is_dir():
        skip_or_fail(corpus, f"no recipe output at {recipe / 'exp'}")

    reference_path = recipe / "exp" / f"{model}-{topology}" / f"pred_{test_set}"
    reference_path = reference_path / "ref.wrd.trn"
    if not reference_path.is_file():
        skip_or_fail(corpus, f"no reference transcription at {reference_path}")

    outputs = decode_outputs(recipe, model, topology, test_set)
    if not outputs:
        skip_or_fail(corpus, f"no hypotheses for {model}-{topology} on {test_set}")

    which = "python" if "python" in outputs else "kaldi"
    reference = read_trn(reference_path)
    hypothesis = read_trn(outputs[which])
    counts = score(reference, hypothesis)

    entry = ledger["topologies"][topology]
    ceiling, note = ceiling_for(ledger, topology, which)
    assert counts.wer <= ceiling, (
        f"{corpus} {model}-{topology} on {test_set}, scored from the "
        f"{which} decoder: WER {counts.wer:.2f}% ({counts.errors} errors in "
        f"{counts.reference_words} words: {counts.substitutions} sub, "
        f"{counts.deletions} del, {counts.insertions} ins) is above "
        f"{ceiling:.2f}%{note}. measured_wer is "
        f"{entry['measured_wer']}%. Judge the change against that, not "
        f"against max_wer -- raising max_wer to make a run pass is how a "
        f"ledger stops meaning anything."
    )


@pytest.mark.kaldi
@pytest.mark.parametrize(
    "corpus, path, topology",
    CASES,
    ids=[f"{corpus}-{topology}" for corpus, _path, topology in CASES],
)
def test_the_reference_word_count_is_the_one_recorded(corpus, path, topology):
    """
    The denominator. A ledger WER is meaningless if the test set it was
    measured on has changed size -- which is how yesno's 31/29 split came
    to be asserted rather than left to halving.
    """
    with open(path, "r", encoding="utf-8") as handle:
        ledger = json.load(handle)
    recipe = recipe_for(corpus)
    reference_path = (
        recipe
        / "exp"
        / f"{model_for(corpus, ledger)}-{topology}"
        / f"pred_{ledger['test_set']}"
        / "ref.wrd.trn"
    )
    if not reference_path.is_file():
        skip_or_fail(corpus, f"no reference transcription at {reference_path}")
    # `read_trn` returns a list of words per utterance, not a string.
    words = sum(len(text) for text in read_trn(reference_path).values())
    assert words == ledger["reference_words"], (
        f"{corpus}: the test set has {words} reference words where the "
        f"ledger records {ledger['reference_words']}, so its WERs are not "
        f"comparable with what is recorded"
    )


WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"


class TestTheWorkflowMakesTheGateMandatory:
    """
    Tier 1: the wiring, not the gate.

    The gate above skips when a recipe has no output, so the workflow
    passing `BENNEVIS_RECIPE` is the whole difference between a gate and
    a decoration -- and an unasserted call site is exactly how
    `mini_librispeech.json` came to be read by nothing. Same shape as
    `test_stage2_wiring.py`, which found that `run/make_fbank.py` had no
    execute bit on its first run.
    """

    @staticmethod
    def inspection_step():
        workflow = yaml.safe_load(WORKFLOW.read_text())
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                if step.get("name") == "Check what the recipe produced":
                    return step
        raise AssertionError("no step named 'Check what the recipe produced'")

    def test_it_passes_the_recipe_into_the_container(self):
        run = self.inspection_step()["run"]
        assert "BENNEVIS_RECIPE" in run, (
            "the nightly does not pass BENNEVIS_RECIPE, so a recipe with no "
            "output makes the WER gate skip rather than fail -- which is the "
            "defect tests/recipes/test_recipe_wer.py was written for"
        )
        assert "-e BENNEVIS_RECIPE" in run, (
            "BENNEVIS_RECIPE is mentioned but not passed to docker with -e, "
            "so it never reaches pytest"
        )

    def test_it_passes_the_model_into_the_container(self):
        """
        The recipe takes the dispatch's `model`, so the gate must too, or
        it looks for the default model's output after another was decoded.
        """
        assert '-e BENNEVIS_MODEL="${MODEL}"' in self.inspection_step()["run"]

    def test_it_runs_the_kaldi_tier(self):
        """
        The marker that selects the gate. Without it the step runs
        something else and the assertion above is satisfied by a variable
        nothing reads.
        """
        assert "-m kaldi" in self.inspection_step()["run"]
