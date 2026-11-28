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
from pathlib import Path

import pytest
import yaml

from BenNevis.utils.scoring import read_trn, score

TESTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TESTS_DIR.parent
LEDGER_DIR = TESTS_DIR / "golden" / "wer"

#: `decode_faster.sh`'s default parameters, which name its output
#: directory. `decode_k2.py`'s is `aw_1.0` alone.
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
    candidates = {
        "python": experiment / f"dec_k2_{test_set}" / K2_DECODE_DIR / "hyp.wrd.trn",
        "kaldi": experiment / f"dec_{test_set}" / KALDI_DECODE_DIR / "hyp.wrd.trn",
    }
    return {name: path for name, path in candidates.items() if path.is_file()}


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
    model = ledger["model"]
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
    assert counts.wer <= entry["max_wer"], (
        f"{corpus} {model}-{topology} on {test_set}, scored from the "
        f"{which} decoder: WER {counts.wer:.2f}% ({counts.errors} errors in "
        f"{counts.reference_words} words: {counts.substitutions} sub, "
        f"{counts.deletions} del, {counts.insertions} ins) is above the "
        f"ledger's {entry['max_wer']}%. measured_wer is "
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
        / f"{ledger['model']}-{topology}"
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

    def test_it_runs_the_kaldi_tier(self):
        """
        The marker that selects the gate. Without it the step runs
        something else and the assertion above is satisfied by a variable
        nothing reads.
        """
        assert "-m kaldi" in self.inspection_step()["run"]
