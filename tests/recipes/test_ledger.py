"""
Tests for the WER ledgers themselves.

A ledger is the gate the recipe tier measures against, so its shape is
worth pinning even though nothing in it is computed: a typo in a topology
name would silently exclude that topology from the gate, which is the kind
of failure that is noticed a year later.

**The ledgers are discovered rather than listed**, which is the lesson
`tests/reference/test_corpora.py` already carries: this module used to
have yesno's path as a constant, so committing a second ledger would have
added a file no test looked at. A ledger's name gives its recipe, and the
corpus-specific facts live in their own classes below -- yesno's word
count follows from its file names, and mini-librispeech's does not.

Tier 1, because reading a JSON file needs nothing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import json
import re
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TESTS_DIR.parent
LEDGER_DIR = TESTS_DIR / "golden" / "wer"

#: Which recipe each ledger gates. A ledger whose corpus has several
#: recipes would need this to say which; none does yet.
RECIPES = {
    "yesno": "egs/yesno/asr",
    "mini_librispeech": "egs/mini_librispeech/asr",
}

#: The largest allowance a gate may carry, in absolute percentage points.
#: Three points is a few hundred word errors on the largest set here and
#: is never a plausible "noise" band -- the failures these corpora exist
#: to catch are a broken feature pipeline or a decoder that deletes
#: everything, which cost tens of points.
MAX_ALLOWANCE = 3.0


def ledgers():
    if not LEDGER_DIR.is_dir():
        return []
    return sorted(path.stem for path in LEDGER_DIR.glob("*.json"))


def superseded_tolerance(ledger):
    """
    How far a superseded reading may beat the anchor: the spread, or nought.

    **Nought where no spread is recorded**, which is the half that keeps
    the relaxation a gate rather than a hole. Without a measured spread
    there is no principled bound, so the rule stays what it was -- a
    superseded reading must be at or above the anchor. yesno records no
    spread and is held to that.

    Extracted so the bound itself can be asserted. It was written inline
    and a mutation replacing it with 99.0 passed every test in the suite:
    the relaxation was exercised and that it was *bounded* was only
    claimed in a comment.

    Arguments
    ---------
    ledger: dict
        The parsed ledger.

    Returns
    -------
    float
        The points by which a superseded reading may beat the anchor.
    """
    return float((ledger.get("spread") or {}).get("points", 0.0))


def kaldi_band(ledger):
    """
    How far `decode-faster`'s readings of one model generation spread.

    **The bound on the Kaldi half of the superseded check, and it exists
    because that decoder's reading has stopped tracking ours.** Where our
    own figure moves with the model, `decode-faster`'s is nearly flat --
    measured, 4.25 points against 0.30 over the conformer generations --
    so a superseded reading can be *better* than the anchor's on that
    decoder while being points worse on ours, which is not a defect and
    was forbidden.

    Nought where no `kaldi_tracking` block is recorded, for the reason
    `superseded_tolerance` returns nought without a spread: without a
    measured band there is no principled bound, so the rule stays what it
    was.

    Arguments
    ---------
    ledger: dict
        The parsed ledger.

    Returns
    -------
    float
        The points by which a superseded Kaldi reading may beat the
        anchor's.
    """
    return float((ledger.get("kaldi_tracking") or {}).get("kaldi_points", 0.0))


def load(name):
    with open(LEDGER_DIR / f"{name}.json", "r", encoding="utf-8") as handle:
        return json.load(handle)


#: How far a validation loss may rise above its own running minimum
#: before that minimum, in nats.
#:
#: **Measured rather than chosen.** The 60-epoch SpecAugment run's worst
#: such rise is 0.0769, at epoch 33 of a minimum at 47; this is roughly
#: twice that. It is a band for noise, not a licence to climb: a
#: transcription error in a four-figure loss moves it by at least a
#: tenth and usually by a whole nat, so the check still catches what it
#: was written to catch.
CURVE_NOISE_BAND = 0.15


def assert_the_curve_falls_to_its_minimum(losses, best_epoch, where):
    """
    A validation curve must fall, and then it may turn.

    This has now been wrong twice in the same way, and the shape is
    worth stating because the second correction looks like the thing
    this project warns against.

    It began as `losses == sorted(losses, reverse=True)` -- a plain
    monotone fall -- which held only while no recorded run had reached
    its minimum. Run 46313131471 reached one, and asserting monotonicity
    would have forced the entry to drop the epoch that carries the
    information.

    It then required a **strict** fall up to the minimum, which held
    only while no recorded run was regularised. SpecAugment moved the
    minimum from epoch 7 to epoch 47 and flattened everything after
    about epoch 25 into a noisy plateau: the 60-epoch run wanders up by
    as much as 0.0769 nats above its running minimum on the way down. A
    strict fall is simply not a property of a regularised curve, and
    truncating the record at the first wobble would hide the plateau --
    which is *the* thing this curve is recorded to show, since it is
    what says the epoch count is where the gain stops.

    **What survives both corrections is the check the original was
    really making: that the numbers were copied rather than typed.**
    That is a claim about transcription, and it had twice been written
    as a claim about optimisation. The replacement is stronger on
    transcription than either predecessor -- it rejects a repeated value
    anywhere rather than only before the minimum, and it requires the
    first epoch to be the worst, which neither earlier version checked
    -- and it is weaker only about monotonicity, which is the part that
    was never true.
    """
    assert losses, where
    least = min(losses)
    index = losses.index(least)
    head = losses[: index + 1]

    # The first epoch must be the worst. A curve whose maximum sits
    # anywhere else is not a training run, and no earlier version of
    # this checked it.
    assert losses[0] == max(losses), (
        f"{where}: epoch 1 is not the worst epoch, so this is not a " f"loss curve"
    )
    # The descent must be real: whatever the plateau does later, the
    # first three epochs of a from-scratch run fall strictly. Every
    # curve this project has recorded does.
    assert losses[:3] == sorted(
        losses[:3], reverse=True
    ), f"{where}: the first three epochs do not fall"
    # Before the minimum the curve may wander within a band but may not
    # climb out of it. This is what replaces the strict fall.
    running = losses[0]
    for epoch, value in enumerate(head, start=1):
        assert value <= running + CURVE_NOISE_BAND, (
            f"{where}: epoch {epoch} reads {value}, which is more than "
            f"{CURVE_NOISE_BAND} above the running minimum {running} -- "
            f"a curve may wander on a plateau but not climb before its "
            f"minimum"
        )
        running = min(running, value)
    # No value may repeat anywhere. Two identical four-figure losses are
    # a copied line rather than a coincidence, and this now covers the
    # whole curve where it used to cover only the descent.
    assert len(set(losses)) == len(losses), f"{where}: a repeated loss is a copied line"
    assert index > 0, f"{where}: the first epoch cannot be the best one"
    assert best_epoch == index + 1, (
        f"{where}: best_epoch is {best_epoch} and the minimum "
        f"{least} is at epoch {index + 1}"
    )


def test_there_are_ledgers_to_check():
    """
    A parametrised suite over an empty list passes. That is how the
    `G.fst` gate in #41 managed to be a test which could not fail.
    """
    assert ledgers(), f"no ledger found in {LEDGER_DIR}"


@pytest.mark.parametrize("name", ledgers())
class TestEveryLedger:
    def test_it_names_a_recipe_that_exists(self, name):
        assert name in RECIPES, (
            f"{name}.json gates no known recipe; add it to RECIPES so the "
            f"checks below can find its run.sh"
        )
        assert (REPO_ROOT / RECIPES[name]).is_dir()

    def test_it_has_the_required_keys(self, name):
        ledger = load(name)
        for key in (
            "model",
            "test_set",
            "reference_words",
            "utterances",
            "topologies",
            "measured",
        ):
            assert key in ledger, key

    def test_the_test_set_is_one_of_the_splits(self, name):
        ledger = load(name)
        assert ledger["test_set"] in ledger["utterances"]

    def test_every_entry_has_its_numbers(self, name):
        ledger = load(name)
        for topology, entry in ledger["topologies"].items():
            for key in ("measured_wer", "measured_errors", "max_wer"):
                assert isinstance(entry.get(key), (int, float)), f"{topology}.{key}"
            # `reference_wer` must be *present* and may be null: a corpus
            # with no published pre-refactor number has nothing to put
            # there, and leaving the key out would make that
            # indistinguishable from forgetting it.
            assert "reference_wer" in entry, topology

    def test_the_gate_is_above_what_was_measured(self, name):
        """
        A gate below the recorded run would fail on a correct one, which
        trains everyone to raise it -- the one thing that must not happen
        to a ledger.
        """
        for topology, entry in load(name)["topologies"].items():
            assert entry["max_wer"] > entry["measured_wer"], topology

    def test_the_gate_is_not_absurdly_loose(self, name):
        """
        Past a few points the gate stops distinguishing a working
        topology from a broken one, and a ledger that cannot fail is the
        same as no ledger.
        """
        for topology, entry in load(name)["topologies"].items():
            allowance = entry["max_wer"] - entry["measured_wer"]
            assert allowance <= MAX_ALLOWANCE, f"{topology}: {allowance:.2f} points"

    def test_the_measured_value_agrees_with_its_error_count(self, name):
        """
        The two are the same fact twice. If they disagree, one was edited
        by hand.
        """
        ledger = load(name)
        words = ledger["reference_words"]
        for topology, entry in ledger["topologies"].items():
            implied = 100.0 * entry["measured_errors"] / words
            assert abs(entry["measured_wer"] - implied) < 0.01, topology

    def test_a_breakdown_sums_to_the_error_count(self, name):
        """
        Where the substitutions, deletions and insertions are recorded,
        they are the error count split three ways and must add up.
        Optional because yesno's entry predates recording them.
        """
        checked = 0
        for topology, entry in load(name)["topologies"].items():
            breakdown = entry.get("measured_breakdown")
            if breakdown is None:
                continue
            assert set(breakdown) == {"substitutions", "deletions", "insertions"}
            assert sum(breakdown.values()) == entry["measured_errors"], topology
            checked += 1
        if checked == 0:
            pytest.skip(f"{name} records no breakdown")

    def test_the_anchor_names_the_grammar_it_was_measured_with(self, name):
        """
        **A WER is only comparable against the grammar it was decoded
        with, and this file had no field for that.**

        mini-librispeech's anchor moved from a `tgsmall` reading at
        35.22% to a `tgmed` one at 33.95% on the *same* checkpoint -- so
        1.27 points of this ledger's headline is the language model, and
        before `lm` existed nothing here recorded which. A future run
        decoding with `tgsmall` would have been judged against a `tgmed`
        anchor and read as a 1.27-point regression that was nothing of
        the kind.

        The gate is the **coupling**, not the value: whatever `lm` the
        recipe defaults to is what the ledger must say it measured. A
        reading taken at one grammar and a recipe shipping another is
        the defect, in either direction.
        """
        ledger = load(name)
        recorded = ledger["measured"].get("lm")
        run_sh = (REPO_ROOT / RECIPES[name] / "run.sh").read_text(encoding="utf-8")
        default = re.search(r"^lm=(\S+)", run_sh, re.M)
        if default is None:
            # A recipe with no `lm` option decodes with whatever its own
            # stages build, so there is nothing to disagree about.
            assert recorded is None, (
                f"{name} records lm={recorded!r} while its run.sh has no "
                "lm option to agree with"
            )
            pytest.skip(f"{RECIPES[name]} has no lm option")
        assert recorded is not None, (
            f"{name} does not say which language model it was measured "
            f"with, while {RECIPES[name]}/run.sh defaults to "
            f"{default.group(1)} -- add measured.lm"
        )
        assert recorded == default.group(1), (
            f"{name} was measured with {recorded} and the recipe now "
            f"defaults to {default.group(1)}: the anchor and the recipe "
            "are on different grammars, so the gate compares nothing"
        )

    def test_every_other_recorded_run_is_inside_the_gate(self, name):
        """
        A second reading is only a ledger entry if the gate covers it.

        `other_runs` holds the readings that are not the anchor, and the
        reason to record them rather than to note them in a PR body is
        that `max_wer` must hold for all of them: a run inside the band
        the ledger claims is evidence about the band, and one outside it
        is a regression the gate should have caught. So this is the
        assertion that makes the block a gate.
        """
        ledger = load(name)
        runs = ledger.get("other_runs")
        if not runs:
            pytest.skip(f"{name} records one run only")
        for run in runs:
            entry = ledger["topologies"][run["topology"]]
            assert run["wer"] < entry["max_wer"], (
                f"{name}: run {run['run']} scored {run['wer']}% against a "
                f"gate of {entry['max_wer']}%"
            )

    def test_every_other_recorded_run_is_self_consistent(self, name):
        """
        The same checks the anchor gets, because a second reading that
        was typed rather than copied is worse than no second reading --
        it looks like evidence.
        """
        ledger = load(name)
        runs = ledger.get("other_runs")
        if not runs:
            pytest.skip(f"{name} records one run only")
        for run in runs:
            assert run["topology"] in ledger["topologies"], run["topology"]
            implied = 100.0 * run["errors"] / ledger["reference_words"]
            assert abs(run["wer"] - implied) < 0.01, run["run"]
            breakdown = run["breakdown"]
            assert set(breakdown) == {"substitutions", "deletions", "insertions"}
            assert sum(breakdown.values()) == run["errors"], run["run"]
            for key in ("run", "date", "image"):
                assert run.get(key), key
            assert "@sha256:" in run["image"]
            if run.get("decode_only"):
                # **A decode-only reading has no curve to record, and
                # that is the point of it.** The nightly's
                # `checkpoint_url` input skips `train` at the job, so
                # such a run trains nothing and its WER is a reading of
                # the search against fixed weights. Demanding
                # `valid_loss` here would force the entry either to omit
                # the run or to copy the checkpoint's curve into it, and
                # the second is worse: it would read as this run's
                # measurement. What is required instead is the one thing
                # that makes the reading interpretable at all -- which
                # checkpoint it decoded.
                assert run.get("checkpoint"), (
                    f"{run['run']} is decode-only and names no checkpoint, "
                    f"so its WER cannot be attributed to any weights"
                )
                assert "valid_loss" not in run, (
                    f"{run['run']} is decode-only but records a loss curve; "
                    f"it trained nothing, so the curve is another run's"
                )
                continue
            losses = run["valid_loss"]
            assert len(losses) == run["epochs"]
            assert_the_curve_falls_to_its_minimum(losses, run["best_epoch"], run["run"])

    def test_the_spread_is_what_the_recorded_runs_say(self, name):
        """
        `spread` is derived, so it cannot be allowed to drift from the
        runs it is derived from -- the same reason `measured_wer` and
        `measured_errors` are checked against each other above.
        """
        ledger = load(name)
        spread = ledger.get("spread")
        if spread is None:
            pytest.skip(f"{name} records no spread")
        wers = sorted(
            [entry["measured_wer"] for entry in ledger["topologies"].values()]
            + [run["wer"] for run in ledger.get("other_runs", [])]
        )
        assert spread["runs"] == len(wers)
        assert sorted(spread["wer"]) == wers
        assert abs(spread["points"] - (wers[-1] - wers[0])) < 0.01

    def test_the_gate_covers_the_spread_it_recorded(self, name):
        """
        A gate narrower than the run-to-run spread the ledger itself
        records would fail on a correct run, which is the one thing that
        must not happen to a ledger -- it is how `max_wer` comes to be
        raised. This is the check that makes recording a second reading
        safe: tightening the gate below the measured spread fails here
        rather than in a five-hour nightly.
        """
        ledger = load(name)
        spread = ledger.get("spread")
        if spread is None:
            pytest.skip(f"{name} records no spread")
        for topology, entry in ledger["topologies"].items():
            allowance = entry["max_wer"] - entry["measured_wer"]
            assert allowance >= spread["points"], (
                f"{topology}: {allowance:.2f} points of gate against a "
                f"measured spread of {spread['points']:.2f}"
            )

    def test_the_measurement_records_where_it_came_from(self, name):
        """
        A number with no provenance cannot be reproduced or doubted.
        """
        measured = load(name)["measured"]
        for key in ("run", "date", "image"):
            assert measured.get(key), key
        assert "@sha256:" in measured["image"]

    def test_it_says_which_features_it_was_measured_on(self, name):
        """
        Dropping pitch moved every recipe's input from 83 dimensions to
        80, so a WER with no feature era attached cannot be compared with
        one taken after. Both eras are legitimate; silence is not.
        """
        features = load(name).get("features")
        assert features, "no `features` block"
        for key in ("measured_at", "current"):
            assert "dimension" in features.get(key, ""), key

    def test_it_covers_every_topology_the_recipe_trains(self, name):
        """
        The gate must cover what the recipe actually runs. A topology in
        run.sh but not here would be trained and never checked -- and one
        here that the recipe does not train would be a gate on nothing.
        """
        run = REPO_ROOT / RECIPES[name] / "run.sh"
        line = next(
            line
            for line in run.read_text(encoding="utf-8").splitlines()
            if line.startswith("topos=")
        )
        topologies = line.split("=", 1)[1].strip().strip('"').split()
        assert sorted(topologies) == sorted(load(name)["topologies"])

    def test_every_topology_has_a_spec(self, name):
        """
        Each entry must still exist as a topology, so a renamed spec
        cannot leave a stale ledger entry behind. Read off the spec
        directory rather than through `BenNevis.topos`, which would make
        this tier 1b.
        """
        available = {
            path.stem
            for path in (REPO_ROOT / "BenNevis" / "topos" / "specs").glob("*.yaml")
        }
        assert available, "no topology specs found"
        assert set(load(name)["topologies"]) <= available

    def test_the_model_matches_the_recipe_default(self, name):
        run = REPO_ROOT / RECIPES[name] / "run.sh"
        line = next(
            line
            for line in run.read_text(encoding="utf-8").splitlines()
            if line.startswith("model=")
        )
        assert line.split("=", 1)[1].strip() == load(name)["model"]


class TestYesno:
    """
    What is true of yesno and of no other corpus.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def ledger():
        return load("yesno")

    def test_the_word_count_follows_from_the_split(self, ledger):
        """
        Every yesno utterance is eight words -- the file name is eight
        binary digits, one per spoken word -- so the two numbers cannot
        move independently.
        """
        assert ledger["reference_words"] == 8 * ledger["utterances"]["test_yesno"]

    def test_the_split_covers_the_whole_corpus(self, ledger):
        """
        Sixty waves, all used, none twice. A split that lost some would
        make the baseline quietly easier.
        """
        assert sum(ledger["utterances"].values()) == 60

    def test_the_measurement_is_close_to_the_published_result(self, ledger):
        """
        The point of the exercise: this repository still reproduces the
        author's pre-refactor numbers. Three word errors of latitude,
        across a change of device, torch version and most of the toolkit.
        """
        allowance = 3 * 100.0 / ledger["reference_words"]
        for name, entry in ledger["topologies"].items():
            drift = abs(entry["measured_wer"] - entry["reference_wer"])
            assert drift <= allowance, (
                f"{name}: measured {entry['measured_wer']}% against the "
                f"published {entry['reference_wer']}%"
            )


class TestMiniLibrispeech:
    """
    What is true of mini-librispeech and of no other corpus.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def ledger():
        return load("mini_librispeech")

    def test_it_has_no_published_reference(self, ledger):
        """
        yesno's entry is judged against the author's own CUDA runs. This
        recipe has never published a WER, so `reference_wer` is null and
        `measured_wer` is the only anchor -- which is why the gate is
        wider and why the file says so.
        """
        assert "none" in ledger["reference_source"]
        for name, entry in ledger["topologies"].items():
            assert entry["reference_wer"] is None, name

    def test_the_python_decoder_is_what_is_gated(self, ledger):
        """
        `measured_wer` must be BenNevis's own search, not Kaldi's. Both
        scored the same checkpoint and the Kaldi number is a cross-check
        that will leave with Kaldi; gating on it would make the ledger
        depend on a dependency being deleted.
        """
        for name, entry in ledger["topologies"].items():
            assert "kaldi_wer" in entry, name
            assert entry["measured_wer"] != entry["kaldi_wer"], name
            # The run this records: the Python search deletes less than
            # decode-faster and scores better overall.
            assert entry["measured_wer"] < entry["kaldi_wer"], name
            assert (
                entry["measured_breakdown"]["deletions"] / ledger["reference_words"]
                < entry["kaldi_breakdown"]["deletions"] / 100.0
            ), name

    def test_the_python_decoder_won_on_every_comparable_run(self, ledger):
        """
        Where both decoders read one checkpoint, the Python search is
        better overall and **deletes less** -- 19.1 against 22.2 and 20.3
        against 22.9 of the reference words. That is a property of the
        two searches rather than of one model.

        **A rescored reading has no `decode-faster` counterpart, and the
        gate skips the *comparison* rather than inventing one.**
        `decode-faster` is `FasterDecoder`: it keeps no lattice, so it
        cannot produce an n-best list and cannot be rescored at all.
        Comparing our *rescored* WER with its *unrescored* one would
        credit the search with a larger grammar -- the error this project
        already refused when it kept the cross-toolkit table on `tgsmall`
        rather than putting a `tgmed` reading beside Kaldi's.
        So the like-for-like comparison is made on the runs where it
        exists, and the ledger must say why it does not exist elsewhere.
        **The skip is bounded in both directions**: an unrescored entry
        is still *required* to carry the Kaldi figure, so this cannot
        quietly stop checking everything -- it stops checking exactly the
        runs where the comparison is undefined.

        **A rescored reading may now *record* that figure, and until this
        was extended it was forbidden to.** The rule was that a rescored
        run must carry no `kaldi_wer` at all, which made the anchor the
        one exception -- it carries one with a `kaldi_note` saying why --
        and left `other_runs` unable to record a measurement that had
        been taken. That is backwards: recording a figure is never the
        error, and reading it as a comparison is. So a rescored reading
        may carry it provided it says in its own `kaldi_note` that the
        two are not of the same thing, and what is asserted of it is the
        **necessary** condition alone -- ours below Kaldi's, since a
        rescored reading that could not beat an unrescored one would mean
        something is wrong -- and not the deletion comparison, which is
        the half that was reading a property of the model as a property
        of the search. See `kaldi_tracking` and the test below it.
        """
        compared = 0
        for run in ledger["other_runs"]:
            if run.get("rescore_lm"):
                if "kaldi_wer" in run:
                    assert run.get("kaldi_note"), (
                        f"{run['run']} is rescored and carries a "
                        f"decode-faster figure with no note; that decoder "
                        f"keeps no lattice and cannot rescore, so a reader "
                        f"cannot tell the figure is not of the same thing"
                    )
                    assert run["wer"] < run["kaldi_wer"], (
                        f"{run['run']} scored {run['wer']}% rescored "
                        f"against decode-faster's {run['kaldi_wer']}% "
                        f"unrescored -- the comparison is not like for "
                        f"like, but losing it is still a defect"
                    )
                continue
            assert "kaldi_wer" in run, (
                f"{run['run']} is unrescored and carries no decode-faster "
                f"reading, so the cross-check on the graph and search "
                f"chain is missing where it was available"
            )
            assert run["wer"] < run["kaldi_wer"], run["run"]
            assert (
                100.0 * run["breakdown"]["deletions"] / ledger["reference_words"]
                < run["kaldi_breakdown"]["deletions"]
            ), run["run"]
            compared += 1
        if compared == 0:
            # Every recorded run is rescored, so the claim rests on the
            # superseded readings -- which must then still carry it.
            assert ledger["topologies"]["ctc"].get("kaldi_note"), (
                "no recorded run can be compared with decode-faster and "
                "the ledger does not say why, so a reader cannot tell a "
                "considered asymmetry from a lost measurement"
            )

    def test_the_band_the_kaldi_gates_rest_on_is_measured(self, ledger):
        """
        **The band two gates in this file are bounded by, checked against
        the readings it is derived from -- and the assertion it used to
        make has been retracted by a measurement.**

        This test asserted that our figure had moved across the conformer
        readings by more than `decode-faster`'s **by more than the
        training spread**, which was true when it was written: 4.25
        points against 0.30. Run 51705394868 then read 32.7% on that
        decoder against 30.7%, 30.7% and 31.1% for the other three runs
        of one configuration, taking its span to 2.10 -- and the spread
        those readings sit in to 2.22. So the flatness was an artefact of
        comparing configurations that differ by less than their own
        noise, and two spans over a set that mixes rescored and
        unrescored readings of ours was the wrong instrument for the
        claim anyway.

        **What replaces it is the like-for-like pair**, which holds the
        grammar still: `unrescored` names two readings where *both*
        columns are unrescored, and there our search gains 1.40 points
        for the capacity step where `decode-faster` gains 0.10 in the
        wrong direction. One checkpoint pair, measured properly, against
        eight readings measured across a confound.

        So what is asserted here is: the block exists and says why, each
        reading it names is a reading this file records with those two
        figures, the spans are the arithmetic of them, the like-for-like
        pair shows our search moving further than Kaldi's, and the band
        is **smaller than the training spread** -- which is what stops
        `kaldi_band` becoming a hole, since a bound wider than the noise
        would admit a real regression in the one figure that cannot be
        ours.
        """
        tracking = ledger.get("kaldi_tracking")
        assert tracking, (
            "mini-librispeech records no kaldi_tracking block, so nothing "
            "says whether decode-faster's reading still moves with ours -- "
            "and two gates in this file are bounded by that band"
        )
        assert tracking.get("note"), (
            "a recorded band with no reason is indistinguishable from a "
            "tolerance widened to make something pass"
        )
        readings = tracking["readings"]
        assert len(readings) >= 3, "a band over two readings is not a band"

        # Every reading must be one this file records, with these two
        # figures. Without this the block is a pair of numbers typed into
        # a gate -- the shape `spread` is checked against its own runs to
        # avoid.
        recorded = {}
        measured = ledger["measured"]
        anchor = ledger["topologies"][
            measured.get("topology", next(iter(ledger["topologies"])))
        ]
        recorded[measured["run"]] = (anchor["measured_wer"], anchor.get("kaldi_wer"))
        for run in ledger["other_runs"] + ledger["superseded_runs"]["runs"]:
            recorded[run["run"]] = (run["wer"], run.get("kaldi_wer"))
        for reading in readings:
            assert reading["run"] in recorded, (
                f"{reading['run']} is named in kaldi_tracking and is not a "
                f"reading this ledger records"
            )
            ours, kaldi = recorded[reading["run"]]
            assert abs(reading["ours"] - ours) < 0.01, reading["run"]
            assert kaldi is not None and abs(reading["kaldi"] - kaldi) < 0.01, (
                f"{reading['run']} is named in kaldi_tracking with "
                f"decode-faster at {reading['kaldi']}% and the reading "
                f"itself records {kaldi}"
            )

        ours = [reading["ours"] for reading in readings]
        kaldi = [reading["kaldi"] for reading in readings]
        assert abs(tracking["ours_points"] - (max(ours) - min(ours))) < 0.01
        assert abs(tracking["kaldi_points"] - (max(kaldi) - min(kaldi))) < 0.01

        # **The like-for-like pair, which is what licences the band now
        # that the two spans above do not.** Both columns unrescored on
        # the same checkpoints, so the grammar is held still and what is
        # left is the searches.
        pair = tracking.get("unrescored")
        assert pair and pair.get("note"), (
            "kaldi_tracking records no unrescored pair, so the only "
            "like-for-like comparison of the two decoders is not in this "
            "file and the band rests on two spans over a mixed set"
        )
        assert len(pair["runs"]) >= 2, "a comparison needs two readings"
        for reading in pair["runs"]:
            assert reading["run"] in recorded, (
                f"{reading['run']} is named in kaldi_tracking.unrescored "
                f"and is not a reading this ledger records"
            )
            ours_here, kaldi_here = recorded[reading["run"]]
            assert abs(reading["ours"] - ours_here) < 0.01, reading["run"]
            assert kaldi_here is not None, reading["run"]
            assert abs(reading["kaldi"] - kaldi_here) < 0.01, reading["run"]
        mine = [reading["ours"] for reading in pair["runs"]]
        theirs = [reading["kaldi"] for reading in pair["runs"]]
        assert (max(mine) - min(mine)) > (max(theirs) - min(theirs)), (
            f"our unrescored search moves {max(mine) - min(mine):.2f} "
            f"points across these checkpoints and decode-faster's moves "
            f"{max(theirs) - min(theirs):.2f} -- with the grammar held "
            f"still the two track, so nothing here licences a band"
        )

        spread = float(ledger["spread"]["points"])
        assert tracking["kaldi_points"] < spread, (
            f"the band this block licences, {tracking['kaldi_points']} "
            f"points, is not smaller than the {spread}-point training "
            f"spread; a bound wider than the noise would admit a real "
            f"regression in the one figure that cannot be our search"
        )

    def test_the_anchor_was_measured_at_the_recipes_own_grammar(self, ledger):
        """
        The ledger anchors on **what the recipe produces by default**, so
        the anchor's grammar and the recipe's declared default are one
        fact in two files.

        This is the coupling the order "measure, re-anchor, then change
        the default" exists to protect, and until now it was written down
        rather than checked: `--lm`, SpecAugment, the third time mask and
        speed perturbation were each taken in that order by hand. A
        default changed without re-anchoring leaves the gate describing
        something the recipe no longer produces -- which is the quiet
        half of the failure, since the gate still passes.
        """
        import re

        recipe = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"
        text = recipe.read_text(encoding="utf-8")
        for name in ("lm", "rescore_lm"):
            found = re.search(rf"^{name}=(\S*)", text, re.M)
            assert found, f"run.sh declares no {name}="
            declared = found.group(1).strip("\"'")
            recorded = ledger["measured"].get(name) or ""
            assert declared == recorded, (
                f"run.sh defaults {name}={declared!r} while the anchor was "
                f"measured at {name}={recorded!r}; the ledger would gate a "
                f"configuration the recipe does not produce"
            )

    def test_the_anchor_was_measured_at_the_recipes_own_training_settings(self, ledger):
        """
        The grammar's coupling, extended to what the recipe *trains*
        with.

        `max_sum_dur`, `accum_grad_steps`, `amp` and `warmup_steps`
        decide the model, so a default changed without re-anchoring
        leaves the gate describing a configuration the recipe does not
        produce -- the same quiet failure as a grammar changed without
        re-anchoring, and the one that took the ledger from 30.05% to
        28.56% to 28.77% in three deliberate steps rather than by drift.

        **`warmup_steps` was the one missing from this list and it had
        already drifted.** The anchor was measured with warmup 500 and
        the recipe declared 0, so `./run.sh` trained a conformer with no
        warmup while every conformer figure on record had one -- the
        recipe not reproducing its own ledger entry, with the figure
        recorded in the `training` note where nothing compares it. Three
        settings checked and a fourth left out is how a coupling test
        comes to pass over the thing that moved.

        **And the dropout is the fifth, added for the same reason the
        fourth was.** The anchor is `conformer-large` at dropout 0.2,
        which is worth 1.51 points over the 0.1 the file declared -- and
        it reached that run as a Hydra override on the dispatch, so for
        as long as the override existed the recipe trained 0.1 while the
        measurement was of 0.2. The ledger records it and this reads it
        out of the model's own config, which is the only file that
        decides what `./run.sh` trains.
        """
        import yaml as yaml_module

        recipe = REPO_ROOT / "egs" / "mini_librispeech" / "asr"
        data = yaml_module.safe_load(
            (recipe / "conf" / "data" / "mini.yaml").read_text(encoding="utf-8")
        )
        trainer = yaml_module.safe_load(
            (recipe / "conf" / "trainer" / "default.yaml").read_text(encoding="utf-8")
        )
        model = yaml_module.safe_load(
            (recipe / "conf" / "model" / f"{ledger['model']}.yaml").read_text(
                encoding="utf-8"
            )
        )
        measured = ledger["measured"]
        for key, declared in (
            ("max_sum_dur", data["max_sum_dur"]),
            ("accum_grad_steps", trainer["accum_grad_steps"]),
            ("amp", trainer["amp"]),
            ("warmup_steps", trainer["warmup_steps"]),
            ("dropout", model["kwargs"]["dropout"]),
            ("attention_dropout", model["kwargs"]["attention_dropout"]),
        ):
            assert key in measured, (
                f"the anchor does not record {key}, so nothing can say "
                f"whether it was measured at the settings the recipe "
                f"trains with"
            )
            assert measured[key] == declared, (
                f"the recipe trains at {key}={declared!r} while the anchor "
                f"was measured at {measured[key]!r}; the ledger would gate "
                f"a configuration the recipe does not produce"
            )

    def test_a_decode_only_anchor_names_its_checkpoint(self, ledger):
        """
        The anchor is a decode of the released
        models/mini-librispeech-ctc-ep8 rather than a run that trained
        its own model, so `measured_wer` is a reading of the search
        against fixed weights. Without the checkpoint recorded that
        number cannot be attributed to anything, and the ledger would
        read as though the recipe had been run end to end.
        """
        measured = ledger["measured"]
        if not measured.get("decode_only"):
            pytest.skip("the anchor trained its own checkpoint")
        assert measured.get("checkpoint"), (
            "the anchor is decode-only and names no checkpoint, so its "
            "WER cannot be attributed to any weights"
        )
        assert "releases/download/" in measured["checkpoint"], (
            "the checkpoint must be a durable URL: a CI artefact is "
            "retained for seven days and `checkpoints` for seven, so a "
            "link to one makes the anchor unreproducible within a week"
        )

    def test_every_superseded_reading_is_worse_than_the_anchor(self, ledger):
        """
        **The claim the re-anchoring rests on, asserted rather than
        written down.** Every reading in `superseded_runs` was taken
        with dropout active at prediction time -- `F.dropout`'s
        `training` argument defaults to True and `RNNP.forward` did not
        pass it -- so each was measured with 10% of the encoder's
        inter-layer activations zeroed. Removing noise from the
        posteriors cannot make the search worse, so every superseded
        reading must be at or above the new anchor, on both decoders.

        This is also what stops the block being data nothing reads,
        which is this repository's most-repeated defect: a committed
        reference that no test looks at.
        """
        superseded = ledger.get("superseded_runs")
        assert superseded, "mini-librispeech records no superseded runs"
        runs = superseded["runs"]
        assert runs, "the superseded block is empty"
        assert superseded.get("reason"), (
            "a superseded reading without a recorded reason is "
            "indistinguishable from one deleted because it was awkward"
        )
        # **A superseded reading may beat the anchor by less than the
        # recorded spread, and by no more.** The assertion below used to
        # be unconditional, on the reasoning that a superseded reading
        # which beats the anchor means either the anchor or the reason is
        # wrong. That held for every generation it was written against --
        # the dropout fix, the 60-epoch schedule, rescoring -- because
        # each of them *improved* the WER.
        #
        # It does not hold for a change taken for **speed** at parity.
        # The large-batch, mixed-precision configuration is 3.3x quicker
        # and scores 28.77% where its predecessor scored 28.56%; a gate
        # that forbade that would forbid ever adopting a faster recipe
        # whose WER is unchanged within what the corpus can resolve.
        #
        # **The bound is the measured training spread and nothing
        # looser.** 1.26 points, from two runs of one configuration -- so
        # 0.21 is admitted and a reading better by two points still
        # fails, which is the half that keeps this a gate. Without a
        # measured spread there is no principled bound and the assertion
        # stays unconditional, which is what `tolerance` being nought
        # means for every ledger that records no spread.
        tolerance = superseded_tolerance(ledger)
        for run in runs:
            entry = ledger["topologies"][run["topology"]]
            assert run["wer"] >= entry["measured_wer"] - tolerance, (
                f"{run['run']} scored {run['wer']}%, which beats the "
                f"anchor's {entry['measured_wer']}% by more than the "
                f"{tolerance:.2f}-point spread this ledger records -- a "
                f"superseded reading that beats the anchor by more than "
                f"the noise means either the anchor or the reason for "
                f"superseding it is wrong"
            )
            # The Kaldi half, where it exists. A reading superseded by a
            # *default* rather than by a defect can be unrescored while
            # the anchor is rescored, and then there is no comparable
            # figure -- `decode-faster` keeps no lattice. What is
            # required instead is that the entry says which it was, so
            # an absent figure cannot be mistaken for a lost one.
            #
            # **And that half is bounded rather than absolute now,
            # because Kaldi's reading has stopped tracking ours.** It was
            # unconditional, and it was sound while the two moved
            # together -- through the `rnnp` era every step moved both.
            # It stopped at the conformer: `decode-faster` reads the
            # 6.74M checkpoints at 30.6% and the 29.4M dropout-0.2 ones
            # at 30.7%, so three superseded readings are *better* than
            # the anchor's on that decoder while being 2.67 points worse
            # on ours. An unchanged reading of an improved model is
            # exactly what `kaldi_tracking` measures, so the bound is
            # that recorded band and nothing looser -- the same
            # distinction `superseded_tolerance` rests on, and a reading
            # genuinely better by points still fails.
            if "kaldi_wer" in run:
                band = kaldi_band(ledger)
                assert run["kaldi_wer"] >= entry["kaldi_wer"] - band, (
                    f"{run['run']}'s decode-faster reading "
                    f"{run['kaldi_wer']}% beats the anchor's "
                    f"{entry['kaldi_wer']}% by more than the "
                    f"{band:.2f}-point band that decoder's readings span "
                    f"over this model; it reads the posteriors and never "
                    f"sees our graph, so this is the half of the claim "
                    f"that cannot be our search"
                )
            else:
                assert "rescore_lm" in run, (
                    f"{run['run']} carries no decode-faster figure and "
                    f"does not say whether it was rescored, so it cannot "
                    f"be told from a reading whose cross-check was lost"
                )
            for key in ("run", "date", "note"):
                assert run.get(key), f"{run['run']}: {key}"

    def test_the_anchor_is_the_best_reading_on_record(self, ledger):
        """
        This corpus anchors on a **best case**, deliberately and on the
        author's decision: `measured_wer` is the best of the recorded
        readings rather than a mean or a typical one, because a mean is
        a figure no run produces and `measured_errors`, the breakdown
        and `checkpoint` would then describe a run that is not the
        anchor.

        That is only safe in conjunction with two checks that already
        exist -- the allowance covers the whole recorded spread, and
        every recorded reading is inside the gate -- so what this adds
        is the leg neither of them states: that the anchor really is
        the best reading. Re-anchoring on a middling reading passes
        both of those and fails here, which matters because the
        ledger's own comment asserts the best case in prose and prose
        is what goes stale.

        It is a claim about `other_runs`, which hold readings of the
        anchor's own configuration. `superseded_runs` is a different
        question and has its own check, since a reading superseded by
        a change taken for speed at parity may legitimately be better.
        """
        anchor = {
            topology: entry["measured_wer"]
            for topology, entry in ledger["topologies"].items()
        }
        for run in ledger["other_runs"]:
            best = anchor[run["topology"]]
            assert run["wer"] >= best, (
                f"{run['run']} reads {run['wer']}% against the "
                f"{run['topology']} anchor's {best}%, so the anchor is "
                f"not the best reading on record -- either re-anchor on "
                f"this run or stop claiming a best case in `_comment`"
            )

    def test_the_superseded_readings_are_not_in_the_spread(self, ledger):
        """
        `spread` is derived from the anchor and `other_runs`, and the
        superseded readings must not reach it: mixing a dropout-on with
        a dropout-off reading would make "spread" a measurement of the
        fix rather than of run-to-run variation, which is exactly the
        confound the block exists to keep out.
        """
        recorded = {run["wer"] for run in ledger["superseded_runs"]["runs"]}
        live = {run["wer"] for run in ledger["other_runs"]}
        assert not (recorded & live) or ledger["spread"]["points"] == 0.0
        assert ledger["spread"]["runs"] == 1 + len(ledger["other_runs"])

    def test_the_validation_loss_is_recorded_per_epoch(self, ledger):
        """
        The loss curve is what says whether more epochs would help, and
        it is the first thing wanted when a later run scores differently.
        """
        training = ledger["training"]
        losses = training["valid_loss"]
        assert len(losses) == training["epochs"]
        assert_the_curve_falls_to_its_minimum(
            losses, training["best_epoch"], "the anchor"
        )
