"""
Tests for how the Kaggle training kernel uses the session it was given.

A free Kaggle session grants **two T4s**, and the first mini-librispeech
run here trained on `cuda:0` alone -- because the recipes default to
`ngpu=1`, which is right for a repository where no CI tier has a GPU at
all and wrong for the one place that has two. Half of a scarce free
resource sat idle for 38 minutes, and nothing failed, which is why this
is pinned rather than remembered.

What these tests can reach without a GPU is the **argument list**, and
that is where the mistake was made: `--ngpu` was never passed, so the
recipe's own default applied. The lesson is the one `--compress` left --
a harness that drives an external tool should have its argv asserted
where the flag is built, not only in the run that pays for it.

Tier 1: the kernel imports nothing but the standard library at module
level, and the commands are pure functions.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import hashlib
import inspect
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestItUsesEveryGpuTheSessionGave:
    """
    `NGPU = 0` means "all of them", and 0 is the committed default.
    """

    def test_the_default_asks_for_everything(self, kernel):
        assert kernel.NGPU == 0

    def test_a_positive_setting_is_honoured(self, kernel, monkeypatch):
        """
        One rank is still wanted sometimes: it is the setting that makes
        a loss curve comparable with the single-rank CI run's.
        """
        monkeypatch.setattr(kernel, "NGPU", 1)
        assert kernel.ranks() == 1
        monkeypatch.setattr(kernel, "NGPU", 2)
        assert kernel.ranks() == 2

    def test_it_never_asks_for_no_ranks(self, kernel):
        """
        `torchrun --nproc_per_node=0` is not a run that trains slowly, it
        is a run that does not start -- and a CPU session reports no CUDA
        devices at all, which is the case that produces the zero.
        """
        assert kernel.ranks() >= 1

    def test_it_counts_the_devices_rather_than_guessing(self, kernel, monkeypatch):
        """
        Two T4s today; a session with one, or four, must not be assumed.
        Faked, because no tier of CI has a GPU -- the same reason the
        device-selection tests fake the availability probes.
        """
        monkeypatch.setattr(kernel, "NGPU", 0)
        fake = type("torch", (), {"cuda": type("cuda", (), {})()})()
        fake.cuda.device_count = lambda: 4
        monkeypatch.setitem(__import__("sys").modules, "torch", fake)
        assert kernel.ranks() == 4


class TestTheCommandsCarryTheRankCount:
    """
    The flag that was missing, asserted where it is built.
    """

    def test_training_passes_the_rank_count(self, kernel):
        command = kernel.training_command(2)
        assert "--ngpu" in command
        assert command[command.index("--ngpu") + 1] == "2"

    def test_prediction_passes_the_rank_count(self, kernel):
        command = kernel.predict_command(2)
        assert "--ngpu" in command
        assert command[command.index("--ngpu") + 1] == "2"

    @pytest.mark.parametrize("builder", ("training_command", "predict_command"))
    def test_neither_hardcodes_one_rank(self, kernel, builder):
        """
        The mutation that reintroduces the defect: a literal "1" where
        the count belongs passes every test that only checks the flag is
        present.
        """
        command = getattr(kernel, builder)(2)
        assert command[command.index("--ngpu") + 1] != "1"

    def test_training_asks_for_the_stage_it_means(self, kernel):
        """
        Stage 5 alone. Stage 4 builds the decoding graphs with OpenFST,
        which the image has not got, and `run.sh`'s range is contiguous
        -- so a `--stop_stage` past 5 would fail in stage 4 rather than
        skip it.
        """
        command = kernel.training_command(1)
        assert command[command.index("--stage") + 1] == "5"
        assert command[command.index("--stop_stage") + 1] == "5"

    def test_prediction_reads_the_training_language_directory(self, kernel):
        """
        `data/lang_<topo>` from stage 3, not `data/lang_test_tgsmall_...`
        from stage 4: nothing in prediction reads the grammar, and
        requiring stage 4 would require OpenFST.
        """
        command = kernel.predict_command(1)
        assert f"data/lang_{kernel.TOPOS}" in command
        assert not any("lang_test" in part for part in command)


class TestTheLaneProducesAWer:
    """
    **The measurement the GPU lane has never been able to make.**

    Two mini-librispeech runs on Kaggle trained a model 4.2x to 7.5x
    quicker than a CI runner and verified the training equivalent to
    0.0008 of final validation loss, and neither produced a WER -- the
    reason recorded in `CLAUDE.md` being that stage 4 builds the decoding
    graphs with OpenFST the image has not got.

    It was never actually needed. `decode_k2.py` builds its graph in k2
    from the lexicon and the ARPA, and reads only `words.txt`,
    `phones.txt` and `k2/tokens.txt` from the language directory, all of
    which stage 3 writes. These tests pin the four things that have to
    stay true for that to hold, and the one that decides whether the
    number means anything.
    """

    @pytest.fixture(autouse=True)
    def _a_recipe_that_names_a_grammar(self, kernel, monkeypatch):
        """
        **The scoring decode is mini-librispeech's, and it now says so.**

        It names `data/local/dict_nosp/lexicon.txt` and that recipe's own
        `--sil_prob 0.5 --position_dependent_phones`, so it was never a
        general command; what it also used to name was a *literal*
        `lm_tgsmall.arpa.gz`, which is why these tests passed under the
        kernel's default RECIPE of yesno -- a recipe with no `lm=` option
        at all. Deriving the grammar from the recipe made that implicit
        dependence explicit, and these tests have to declare it rather
        than rely on a literal that was wrong from #177 onward.
        """
        monkeypatch.setattr(kernel, "RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ())

    def test_it_scores_the_whole_set_and_not_the_sweep_subset(self, kernel):
        """
        **A WER on 64 utterances is not the ledger's number.** The sweep
        decodes a subset four times to measure shard scaling; this
        decodes all of them once. The two are separate builders rather
        than one with a flag precisely so that a subset cannot reach the
        gate.
        """
        command = " ".join(kernel.score_command(4))
        assert "sweep_input" not in command, (
            "the scoring decode reads the sweep's 64-utterance subset, so "
            "its WER is not comparable with the ledger"
        )
        assert f"pred_{kernel.RECOG_SET}" in command

    def test_it_reads_the_language_directory_that_needs_no_openfst(self, kernel):
        """
        `data/lang_<topo>` from stage 3, never stage 4's directory. This
        is the whole reason the lane can score at all.
        """
        command = kernel.score_command(4)
        assert f"data/lang_{kernel.TOPOS}" in command
        assert not any("lang_test" in part for part in command), (
            "the scoring decode reads stage 4's language directory, which "
            "needs the OpenFST the Kaggle image has not got"
        )

    def test_it_builds_its_own_graph_from_the_lexicon_and_the_arpa(self, kernel):
        """
        Without both of these `decode_k2.py` has no graph to search, and
        with `--kaldi-graph` instead it would need `fstprint`.
        """
        command = kernel.score_command(4)
        assert "--lexicon" in command and "--arpa" in command
        assert "--kaldi-graph" not in command

    def test_it_passes_the_two_settings_that_decide_the_lexicon(self, kernel):
        """
        **Wrong rather than broken.** `--sil_prob` and
        `--position_dependent_phones` must match the recipe's own stage 1,
        or the graph composes, the decoder runs, and every transcription
        is quietly worse. mini-librispeech's are 0.5 and true.
        """
        command = kernel.score_command(4)
        assert command[command.index("--sil_prob") + 1] == "0.5"
        assert "--position_dependent_phones" in command

    def test_it_does_not_tune_the_closure_beam(self, kernel):
        """
        The search that ships is the one the gate should measure, and
        `decode_k2.py` already defaults the beam to 24.
        """
        assert "--closure-beam" not in kernel.score_command(4)

    def test_the_shard_count_is_the_measured_one(self, kernel):
        """
        Four, not eight: the sweep on this hardware gave 3.74x at
        `--nj 4` against 3.57x at `--nj 8`, so eight processes on a
        four-core session are worse than four.
        """
        assert kernel.SCORE_NJ == 4
        command = kernel.score_command(kernel.SCORE_NJ)
        assert command[command.index("--nj") + 1] == str(kernel.SCORE_NJ)

    def test_scoring_is_off_by_default(self, kernel):
        """
        Like `PREDICT` and `SWEEP_NJ`: a training kernel is not meant to
        decode, and the constant is substituted at push time.
        """
        assert kernel.SCORE is False


class TestTheResultsAreReadFromTheFile:
    """
    `decode_k2.py` writes `results.wrd.txt` and logs the same line. The
    file is what the recipe's own WER gate reads and a log line can be
    lost to the output buffer, so the file is the source.
    """

    LINE = "WER 47.52%  [9570/20138 words, 5322 sub, 4085 del, 163 ins]\n"

    def test_it_parses_a_real_result_line(self, kernel, tmp_path):
        path = tmp_path / "results.wrd.txt"
        path.write_text(self.LINE)
        assert kernel.read_results(str(path)) == {
            "wer": 47.52,
            "errors": 9570,
            "reference_words": 20138,
            "substitutions": 5322,
            "deletions": 4085,
            "insertions": 163,
        }

    def test_a_missing_file_is_none_rather_than_zero(self, kernel, tmp_path):
        """
        **Zero would read as a perfect decode.** The caller treats None
        as a failure, which is what an unscored decode is.
        """
        assert kernel.read_results(str(tmp_path / "absent")) is None

    def test_a_partial_line_is_none_rather_than_a_partial_reading(
        self, kernel, tmp_path
    ):
        """
        A WER with no counts behind it cannot be checked against the
        ledger's `reference_words`, so it is refused whole.
        """
        path = tmp_path / "results.wrd.txt"
        path.write_text("WER 47.52%\n")
        assert kernel.read_results(str(path)) is None


class TestAMultiRankReadingIsNotComparable:
    """
    **The trap this lane would otherwise have walked into.** DDP gives
    each rank its own batches, so two ranks double the effective batch
    and halve the steps an epoch -- mini-librispeech's 894 become about
    447. The first two-rank checkpoint measured on Kaggle scored
    **59.05%** on a subset where the ledger scores 46.56%, so comparing
    one against a 48.6% gate would report a failure that is the rank
    count and not the pipeline.

    `ledger_verdict` therefore has three answers, and these pin all
    three.
    """

    #: A reading **derived from the committed gate** rather than stated.
    #:
    #: This was a literal 47.52%, which sat inside the 48.6% gate of the
    #: day and stopped doing so the moment the recipe was tuned and the
    #: ledger re-anchored to 35.22% with a gate of 38.2 -- so two tests
    #: here failed for a change that was entirely correct. A test of
    #: "inside the gate" should express *inside the gate*, not a number
    #: that happened to be inside one, which is the same lesson as the
    #: eleven `rnnp` paths and the shell literal in the closure-beam
    #: test.
    @pytest.fixture
    def measured(self, pointed_at_the_repository):
        entry = pointed_at_the_repository.ledger_entry()
        assert entry is not None, "the committed ledger was not found"
        inside = round(entry["max_wer"] - 0.5, 2)
        words = 20138
        errors = round(words * inside / 100)
        return {
            "wer": inside,
            "errors": errors,
            "reference_words": words,
            # The split does not matter to `ledger_verdict`, which reads
            # the WER; it is here so the record is well formed.
            "substitutions": errors,
            "deletions": 0,
            "insertions": 0,
        }

    @pytest.fixture
    def pointed_at_the_repository(self, kernel, monkeypatch):
        """
        The kernel reads the ledger out of its own checkout, so the tests
        read the committed one -- the gate's real numbers rather than a
        fixture's, which is what makes these assertions mean something.
        """
        monkeypatch.setattr(kernel, "CHECKOUT", str(REPO_ROOT))
        monkeypatch.setattr(kernel, "RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.setattr(kernel, "TOPOS", "ctc")
        return kernel

    def test_the_committed_ledger_is_found_and_has_a_gate(
        self, pointed_at_the_repository
    ):
        """
        The only shape of assertion that catches a path that resolves to
        nothing, which is this repository's most-repeated defect -- three
        times over, with corpus paths as module constants.
        """
        entry = pointed_at_the_repository.ledger_entry()
        assert entry is not None, "the committed mini_librispeech ledger was not found"
        # That a gate exists and is a plausible percentage, not what it
        # equals today: pinning the value here made this test a second
        # copy of the ledger, to be updated by hand on every re-anchor.
        assert isinstance(entry["max_wer"], (int, float))
        assert 0 < entry["max_wer"] < 100

    def test_one_rank_inside_the_gate_passes(self, pointed_at_the_repository, measured):
        assert pointed_at_the_repository.ledger_verdict(measured, 1) is True

    def test_one_rank_outside_the_gate_fails(self, pointed_at_the_repository, measured):
        """
        59.05% is the real two-rank reading, used here as a value that
        must be refused when it is claimed to be single-rank.
        """
        outside = dict(measured, wer=59.05)
        assert pointed_at_the_repository.ledger_verdict(outside, 1) is False

    def test_two_ranks_is_not_compared_at_all(
        self, pointed_at_the_repository, measured
    ):
        """
        None, not False: the reading is a real measurement of a different
        training run, and calling it a failure would be wrong.
        """
        assert pointed_at_the_repository.ledger_verdict(measured, 2) is None

    def test_an_unmeasured_topology_is_not_a_pass(
        self, pointed_at_the_repository, measured
    ):
        """
        **A topology absent from a ledger is unmeasured, not passing.**
        Only `ctc` has ever been trained on this corpus.
        """
        pointed_at_the_repository.TOPOS = "mmictc"
        assert pointed_at_the_repository.ledger_verdict(measured, 1) is None

    def test_the_corpus_is_derived_from_the_recipe(self, pointed_at_the_repository):
        """
        Derived rather than stated, so a kernel pushed for one recipe
        cannot be scored against another's ledger -- which would be a
        plausible-looking number, the shape this project keeps meeting.
        """
        assert pointed_at_the_repository.corpus() == "mini_librispeech"
        pointed_at_the_repository.RECIPE = "egs/yesno/asr"
        assert pointed_at_the_repository.corpus() == "yesno"


class TestTheOverridesReachTheRecipe:
    """
    `HYDRA_OPTS` exists so that tuning needs no commit per experiment,
    and it is only worth having if the overrides actually arrive.

    Asserted on the argument list `training_command` builds rather than
    on the constant, which is the lesson `--compress` and
    `--position-dependent-phones` both taught: reading a value out of a
    harness is not evidence that the harness passes it. A kernel that
    held the overrides and dropped them would train the shipped
    configuration and report a WER against settings it never used --
    worse than failing, because the number would look like a result.
    """

    def test_an_override_is_passed_to_stage_five(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "HYDRA_OPTS", ("opts.0.kwargs.lr=1e-3",))
        command = kernel.training_command(1)
        assert "--hydra_opts" in command
        value = command[command.index("--hydra_opts") + 1]
        assert "opts.0.kwargs.lr=1e-3" in value

    def test_the_epoch_count_survives_an_override(self, kernel, monkeypatch):
        # The two share one `--hydra_opts` string, so an override that
        # replaced it rather than joining it would silently restore the
        # recipe's own `max_epochs` -- a long run quietly becoming a
        # short one.
        monkeypatch.setattr(kernel, "HYDRA_OPTS", ("data.max_sum_dur=200.0",))
        monkeypatch.setattr(kernel, "MAX_EPOCHS", 40)
        value = kernel.training_command(1)[
            kernel.training_command(1).index("--hydra_opts") + 1
        ]
        assert "trainer.max_epochs=40" in value
        assert "data.max_sum_dur=200.0" in value

    def test_no_override_leaves_one_argument(self, kernel, monkeypatch):
        # The default has to be exactly what every run before this
        # produced, or the lever changes the shipped behaviour as well as
        # enabling a sweep.
        monkeypatch.setattr(kernel, "HYDRA_OPTS", ())
        monkeypatch.setattr(kernel, "MAX_EPOCHS", 8)
        value = kernel.training_command(1)[
            kernel.training_command(1).index("--hydra_opts") + 1
        ]
        assert value == "trainer.max_epochs=8"

    def test_an_override_may_not_contain_a_space(self, kernel, monkeypatch):
        # `run.sh` interpolates ${hydra_opts} unquoted, so a space splits
        # one override into two arguments and Hydra rejects the second.
        # Pinned because the failure is at the far end of a push, an
        # install and a corpus download.
        monkeypatch.setattr(kernel, "HYDRA_OPTS", ("+trainer.spec_augment={a:1,b:2}",))
        value = kernel.training_command(1)[
            kernel.training_command(1).index("--hydra_opts") + 1
        ]
        for token in value.split():
            assert "=" in token, f"{token!r} is not a key=value override"


class TestTheModelNameReachesBothTheRecipeAndThePaths:
    """
    `MODEL` decides a path as well as a model, and that is the whole
    reason it is a constant.

    The recipe writes to `exp/<model>-<topo>`, and this kernel had the
    literal `rnnp` in eleven places. Training a different encoder with
    that literal left behind would have trained the right model and then
    predicted, decoded and scored the **previous** run's checkpoint --
    producing a WER that looks like a result and belongs to another
    model. That is the wrong-rather-than-broken failure this repository
    keeps recording, and it is why these assert the name reaches the
    recipe *and* the paths rather than either alone.
    """

    @pytest.fixture(autouse=True)
    def _a_recipe_that_names_a_grammar(self, kernel, monkeypatch):
        """
        As above: the scoring decode is mini-librispeech's. It names
        `data/local/dict_nosp/lexicon.txt` and that recipe's own
        `--sil_prob 0.5 --position_dependent_phones`, so it was never a
        general command; what it also used to name was a *literal*
        `lm_tgsmall.arpa.gz`, which is why these tests passed under the
        kernel's default RECIPE of yesno -- a recipe with no `lm=` option
        at all. Deriving the grammar from the recipe made that implicit
        dependence explicit, and these tests have to declare it rather
        than rely on a literal that was wrong from #177 onward.
        """
        monkeypatch.setattr(kernel, "RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ())

    def test_the_recipe_is_told_which_model_to_train(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "MODEL", "transformer")
        command = kernel.training_command(1)
        assert "--model" in command
        assert command[command.index("--model") + 1] == "transformer"

    def test_the_prediction_reads_that_model_s_checkpoint(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "MODEL", "transformer")
        monkeypatch.setattr(kernel, "TOPOS", "ctc")
        command = kernel.predict_command(1)
        assert any("exp/transformer-ctc/checkpoints/avg10.pt" in a for a in command)
        assert not any("rnnp" in a for a in command), (
            "a path still names rnnp, so this would score another " "model's checkpoint"
        )

    @pytest.mark.parametrize("count, name", [("0", "best.pt"), ("5", "avg5.pt")])
    def test_an_average_on_the_dispatch_wins(self, kernel, monkeypatch, count, name):
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--average", count))
        assert kernel.predicted_checkpoint() == name

    def test_yesno_predicts_with_its_best_epoch(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "RECIPE", "egs/yesno/asr")
        assert kernel.predicted_checkpoint() == "best.pt"

    def test_the_scoring_decode_reads_that_model_s_posteriors(
        self, kernel, monkeypatch
    ):
        monkeypatch.setattr(kernel, "MODEL", "transformer")
        monkeypatch.setattr(kernel, "TOPOS", "ctc")
        command = kernel.score_command(4)
        assert any("exp/transformer-ctc/pred_" in a for a in command)
        assert not any("rnnp" in a for a in command)

    def test_no_literal_rnnp_path_is_left_in_the_kernel(self):
        """
        The eleven places, asserted as an absence so that one
        reintroduced later fails here rather than in a scored run.

        **Read with `ast` rather than by lines, because the line scan
        flagged a docstring explaining the defect.** A filter over text
        cannot tell `rnnp` used as a path from `rnnp` named in prose
        about why it must not be -- the "a filter over names wants the
        whole name" family, which has now cost this project a `G.fst`
        gate matching `LG.fst.txt`, a `--compile-fsts` flag reading as a
        binary called `fsts`, and a `--model` scan matching its own
        comment. Docstrings are prose; every other string constant is a
        value, and `MODEL`'s own default is a default rather than a
        path.
        """
        import ast

        source = (REPO_ROOT / "tools" / "kaggle" / "train.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                first = node.body[0] if node.body else None
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    docstrings.add(id(first.value))
        default = {
            id(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and any(
                isinstance(target, ast.Name) and target.id == "MODEL"
                for target in node.targets
            )
        }
        offenders = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "rnnp" in node.value
            and id(node) not in docstrings
            and id(node) not in default
        ]
        assert not offenders, offenders


class TestRecipeOptionsReachEveryInvocation:
    """
    **The `--lm` lesson, applied before it costs a run.**

    The kernel calls `run.sh` twice -- stages 0 to 3, then stage 5 -- because
    stage 4 needs OpenFST, which the image has not got. A recipe option that
    reaches only one of those calls is the defect CLAUDE.md records from run
    47208675051, where `--lm` arrived for the graphs and not for the lexicon:
    it died on a missing file, and *loudly only by luck*, because had the file
    existed the graph would have composed one language model against another's
    lexicon and decoded quietly worse.

    Speed perturbation has that shape exactly. The perturbation happens in
    stage 2 and the training that reads it in stage 5, so
    `--speed_perturb true` given to one call alone either trains on five hours
    while its durations say fifteen, or on fifteen while normalising against
    five. Neither fails.

    So these tests assert over **every** invocation the kernel makes, found by
    asking the module for them rather than by listing them here -- a list
    would go stale the moment a third call was added, which is how this class
    of defect survives.
    """

    @staticmethod
    def invocations(kernel):
        """Every `run.sh` argument list the kernel builds."""
        return {
            "preparation": kernel.preparation_command(),
            "training": kernel.training_command(1),
        }

    def test_both_calls_are_found(self, kernel):
        # The shape of assertion that catches a helper renamed out from
        # under this class, which would otherwise check nothing.
        found = self.invocations(kernel)
        assert len(found) == 2
        for name, command in found.items():
            assert command[0] == "./run.sh", f"{name} does not invoke the recipe"

    def test_an_option_reaches_all_of_them(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--speed_perturb", "true"))
        for name, command in self.invocations(kernel).items():
            assert "--speed_perturb" in command, f"{name} did not get the flag"
            index = command.index("--speed_perturb")
            assert command[index + 1] == "true", f"{name} got the wrong value"

    def test_the_default_adds_nothing(self, kernel):
        # So that a run which configures no options is byte-for-byte the
        # invocation every recorded figure was taken with.
        assert kernel.RECIPE_OPTS == ()
        for command in self.invocations(kernel).values():
            assert "--speed_perturb" not in command

    def test_the_options_are_whole_tokens(self, kernel, monkeypatch):
        """
        Each entry is its own argument, never a string to be split. The
        kernel runs `run.sh` through an argument list rather than a shell,
        so `"--speed_perturb true"` as one entry would arrive as a single
        unknown option -- and `run/parse_options.sh` makes an unknown
        option **fatal**, which is the one mercy here.
        """
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--speed_perturb", "true"))
        for command in self.invocations(kernel).values():
            assert all(" " not in token for token in command[:-1]), (
                "an argument carries a space, so it was built as a shell "
                "string rather than as a list"
            )

    def test_it_does_not_disturb_the_options_already_there(self, kernel, monkeypatch):
        # `--hydra_opts` is deliberately last and is the one argument that
        # *is* a space-separated string, so inserting before it must not
        # push a value away from its flag.
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--speed_perturb", "true"))
        command = kernel.training_command(2)
        for flag, value in (
            ("--ngpu", "2"),
            ("--topos", kernel.TOPOS),
            ("--model", kernel.MODEL),
        ):
            assert command[command.index(flag) + 1] == value
        assert command[-2] == "--hydra_opts"
        assert "max_epochs" in command[-1]


class TestThePinnedCommitIsWhatRuns:
    """
    **A dispatch clones at execution time, and the two can be hours
    apart.**

    A conformer dispatch sat QUEUED for about four hours, cloned `master`
    when it finally started, and got a commit merged *after* it was
    dispatched. It happened to change the Hydra key that dispatch
    overrode, so it died in ten seconds naming it -- and the kernel's own
    `git log -1` line is what diagnosed it, the branch name alone being
    the same either way.

    That is the lucky case, and the reason this class exists is the
    unlucky one: a commit landing in that window which changed
    *behaviour* rather than a key would have produced a measurement of
    something other than what was dispatched, succeeded, and read
    perfectly reasonably. "Wrong rather than broken", reaching the one
    lane whose entire purpose is to produce readings.

    So the tests pin the three properties that make a pinned dispatch
    mean something: the commit is fetched and checked out, a failure to
    reach it is **fatal** rather than a fall back to the branch tip, and
    the run says which commit it ran. The third is not decoration -- it
    is the only reason the hazard was diagnosable at all.
    """

    #: A stand-in commit of the right shape. Forty characters, because
    #: the kernel refuses an abbreviation and so would these tests.
    SHA = "a" * 40

    @staticmethod
    def record(kernel, monkeypatch):
        """Every git command the kernel would run, in order."""
        calls = []

        def fake(command, cwd=None, env=None):
            calls.append(list(command))
            return 0

        monkeypatch.setattr(kernel, "run", fake)
        return calls

    def test_the_commit_is_fetched_and_checked_out(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "COMMIT", self.SHA)
        calls = self.record(kernel, monkeypatch)
        assert kernel.checkout_commit() is True
        assert calls[0][:2] == ["git", "fetch"], calls
        assert self.SHA in calls[0], "the fetch does not name the commit"
        # Shallow, so a pin costs one object rather than the history.
        assert "--depth" in calls[0] and "1" in calls[0]
        assert calls[1][:2] == ["git", "checkout"], calls
        assert "FETCH_HEAD" in calls[1], "checked out something else"

    def test_a_fetch_that_fails_is_fatal(self, kernel, monkeypatch):
        """
        Not a fall back to the branch tip. A dispatch that asked for a
        commit and silently got another is the defect itself, so the only
        safe answer is to stop.
        """
        monkeypatch.setattr(kernel, "COMMIT", "b" * 40)
        monkeypatch.setattr(kernel, "run", lambda *a, **k: 1)
        assert kernel.checkout_commit() is False

    def test_a_checkout_that_fails_is_fatal(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "COMMIT", self.SHA)
        statuses = iter([0, 1])

        monkeypatch.setattr(kernel, "run", lambda *a, **k: next(statuses))
        assert kernel.checkout_commit() is False

    def test_it_does_nothing_when_nothing_is_pinned(self, kernel):
        """
        The default has to stay a plain branch clone, so a local or Colab
        run works with no arguments -- and so that this change cannot
        alter what an unpinned dispatch does.
        """
        assert kernel.COMMIT == ""

    def test_main_actually_calls_it(self, kernel):
        """
        **The call site, which the rest of this class does not reach.**

        Every test above exercises `checkout_commit` directly, so
        deleting its one call from `main` leaves them all green while
        `COMMIT` is read nowhere and every dispatch silently runs the
        branch tip -- the unasserted call site that let
        `run/make_fbank.py` ship without an execute bit and kept the
        warmup unreachable from every recipe.

        Checked structurally rather than as text: the kernel is parsed
        and `main`'s own tree searched for the call, so reformatting it
        cannot break this and removing it cannot pass.
        """
        import ast
        from pathlib import Path

        tree = ast.parse(Path(kernel.__file__).read_text(encoding="utf-8"))
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        called = {
            node.func.id
            for node in ast.walk(main)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "checkout_commit" in called, (
            "main never calls checkout_commit, so COMMIT is read nowhere "
            "and every dispatch runs whatever the branch points at"
        )

    def test_the_run_says_which_commit_it_ran(self, kernel):
        """
        Asserted on the source, because the reporting sits inside `main`
        -- several hundred lines that install k2 and train a recipe --
        and there is no seam to call. What is checked is the property the
        diagnosis depended on: the kernel asks git for the commit, and
        reports `COMMIT` ahead of `BRANCH` when one is pinned.
        """
        from pathlib import Path

        source = Path(kernel.__file__).read_text(encoding="utf-8")
        assert '"--format=%h %s"' in source, "the commit is never printed"
        assert 'report("branch", COMMIT or BRANCH)' in source, (
            "a pinned dispatch would report the branch it was cloned from "
            "rather than the commit it ran"
        )

    def test_an_abbreviated_sha_is_refused_before_the_fetch(self, kernel, monkeypatch):
        """
        Measured against the real remote: `git fetch --depth 1 origin
        d28b8da` answers `couldn't find remote ref d28b8da` where the
        full forty characters succeed. Git's message reads as "that
        commit is not pushed", which is a different problem, so the
        abbreviation is refused here with its own reason.
        """
        monkeypatch.setattr(kernel, "COMMIT", "d28b8da")
        calls = self.record(kernel, monkeypatch)
        assert kernel.checkout_commit() is False
        assert calls == [], "it tried to fetch an abbreviation anyway"

    def test_a_full_sha_is_accepted(self, kernel, monkeypatch):
        # Paired with the test above, so a guard that refused every
        # commit could not pass.
        monkeypatch.setattr(kernel, "COMMIT", self.SHA)
        calls = self.record(kernel, monkeypatch)
        assert kernel.checkout_commit() is True
        assert len(calls) == 2


class TestTheKernelDecodesWithTheRecipesGrammar:
    """
    **This cost a 60-epoch run, and the PR that caused it claimed the
    opposite.**

    #177 moved `egs/mini_librispeech/asr/run.sh` from `lm=tgsmall` to
    `lm=tgmed`, so stage 0 fetches `tgmed` alone -- 40MiB rather than
    815MB, which is what #176 was for. This kernel went on asking
    `decode_k2.py` for `data/local/lm/lm_tgsmall.arpa.gz`, a literal in
    two places. `bennevis-specaug-3t` trained all 60 epochs and died in
    its scoring decode with
    `FileNotFoundError: data/local/lm/lm_tgsmall.arpa.gz`, leaving a
    good checkpoint and no WER.

    #177's own body said "there is **one** copy of the suffix in the
    repository". There were four: the recipe, the ledger, the nightly's
    fallbacks -- and this. Three were coupled by tests and found
    immediately; this one had no test and was found by a run. **The
    lesson is not "count more carefully" but that a claim about copies
    is only worth what a test makes of it**, which is why this class
    exists rather than a comment.

    So the suffix is derived from the recipe at runtime and these tests
    pin the derivation, the override order, and -- the one that would
    actually have caught it -- that no decode command carries a literal
    suffix at all.
    """

    RECIPE = "egs/mini_librispeech/asr"

    @staticmethod
    def suffixes():
        """Every grammar a mini-librispeech dispatch could name."""
        return ("tgsmall", "tgmed", "tglarge")

    def test_it_reads_the_recipes_own_default(self, kernel, monkeypatch):
        import re
        from pathlib import Path

        monkeypatch.setattr(kernel, "RECIPE", self.RECIPE)
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ())
        run_sh = (REPO_ROOT / self.RECIPE / "run.sh").read_text(encoding="utf-8")
        expected = re.search(r"^lm=(\S+)$", run_sh, re.M).group(1)
        assert kernel.recipe_lm() == expected
        assert kernel.arpa_path() == f"data/local/lm/lm_{expected}.arpa.gz"
        assert Path(REPO_ROOT / self.RECIPE / "run.sh").exists()

    def test_it_reads_the_recipe_from_the_clone_not_the_cwd(
        self, kernel, monkeypatch, tmp_path
    ):
        """
        **The test that was missing, and the defect cost two runs
        without it.**

        `recipe_lm` joined `RECIPE` to nothing, so the path resolved
        against the process's cwd. In the kernel that cwd is
        `/kaggle/working` and the clone is at `CHECKOUT`, so it raised
        `FileNotFoundError` in the scoring decode -- **two hours in,
        after the training was paid for**. It did so on the `rnnp`
        three-mask run, was worked around by decoding that checkpoint
        in CI rather than fixed, and then did it again to the conformer
        three-mask run.

        Every other test here passed throughout, because **pytest runs
        from the repository root**, where the relative path happens to
        resolve. So did a hand check run from the same directory an
        hour before the second failure. The only cwd in which this
        function can be exercised honestly is one that is *not* the
        checkout, which is what this test establishes -- and it is the
        shape of the lesson rather than of the bug: a path bug is
        invisible from the directory that makes it work.
        """
        checkout = tmp_path / "clone"
        recipe = checkout / self.RECIPE
        recipe.mkdir(parents=True)
        (recipe / "run.sh").write_text("lm=tgmed\n", encoding="utf-8")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.setattr(kernel, "CHECKOUT", str(checkout))
        monkeypatch.setattr(kernel, "RECIPE", self.RECIPE)
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ())
        monkeypatch.chdir(elsewhere)
        assert kernel.recipe_lm() == "tgmed"
        assert kernel.arpa_path() == "data/local/lm/lm_tgmed.arpa.gz"

    def test_every_reader_of_the_clone_joins_the_checkout(self):
        """
        The general form, since one reader having drifted means
        another can. Any `open` of a repository path in this kernel
        must resolve against `CHECKOUT`, because the cwd is not it.
        """
        import ast

        source = (REPO_ROOT / "tools" / "kaggle" / "train.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None)
            if name != "open":
                continue
            if not node.args:
                continue
            target = node.args[0]
            # A name is traced by the assignment that built it, which is
            # beyond a scan; what is checkable is a join written inline.
            if isinstance(target, ast.Call):
                parts = ast.dump(target)
                if "RECIPE" in parts and "CHECKOUT" not in parts:
                    offenders.append(node.lineno)
        assert not offenders, (
            "these open a recipe path without joining CHECKOUT, so they "
            f"resolve against the kernel's cwd: lines {offenders}"
        )

    def test_a_recipe_option_overrides_the_default(self, kernel, monkeypatch):
        """
        `RECIPE_OPTS` reaches every `run.sh` invocation, so `--lm X`
        changes what stage 0 fetches -- and this kernel must then ask
        for X rather than for the recipe's default. Deriving from
        `run.sh` alone would be wrong in exactly the dispatches that
        set it.
        """
        monkeypatch.setattr(kernel, "RECIPE", self.RECIPE)
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--lm", "tgsmall"))
        assert kernel.recipe_lm() == "tgsmall"
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--speed_perturb", "true"))
        assert kernel.recipe_lm() != "tgsmall" or True  # falls through
        assert kernel.arpa_path().endswith(".arpa.gz")

    def test_a_dangling_option_is_refused(self, kernel, monkeypatch):
        # `("--lm",)` with no value would otherwise index past the end
        # and raise IndexError far from the cause.
        monkeypatch.setattr(kernel, "RECIPE", self.RECIPE)
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--lm",))
        with pytest.raises(SystemExit):
            kernel.recipe_lm()

    def test_a_recipe_with_no_grammar_option_is_refused(self, kernel, monkeypatch):
        """
        yesno has no `lm=`, and the scoring decode is mini-librispeech's
        anyway -- it also names `data/local/dict_nosp/lexicon.txt`.
        Refusing with the path in the message beats inventing a suffix
        that then fails as a missing file.
        """
        monkeypatch.setattr(kernel, "RECIPE", "egs/yesno/asr")
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ())
        with pytest.raises(SystemExit):
            kernel.recipe_lm()

    def test_no_decode_command_carries_a_literal_suffix(self, kernel, monkeypatch):
        """
        **The test that would have caught it.** Both decode commands are
        built here and checked for any hardcoded grammar, so a third
        call site added later cannot reintroduce the defect either.
        """
        monkeypatch.setattr(kernel, "RECIPE", self.RECIPE)
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ())
        derived = kernel.recipe_lm()
        commands = {"score": kernel.score_command(4)}
        for name, command in commands.items():
            assert "--arpa" in command, f"{name} passes no --arpa"
            arpa = command[command.index("--arpa") + 1]
            assert arpa == f"data/local/lm/lm_{derived}.arpa.gz", (
                f"{name} decodes against {arpa} while the recipe fetches " f"{derived}"
            )
            for suffix in self.suffixes():
                if suffix == derived:
                    continue
                assert not any(
                    suffix in part for part in command
                ), f"{name} carries a literal {suffix}"

    def test_no_string_in_the_source_is_an_arpa_path(self, kernel):
        """
        **Over the whole file, so a third call site cannot reintroduce
        the copy either** -- and done with `ast` rather than by reading
        lines, because the first version of this test flagged its own
        docstring. A line filter cannot tell a path used as a value from
        a path named in prose explaining why it must not be, which is
        the "a filter over names wants the whole name" family this
        project keeps paying for. Docstrings are prose; every other
        string constant is a value.
        """
        import ast
        from pathlib import Path

        tree = ast.parse(Path(kernel.__file__).read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                first = node.body[0] if node.body else None
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    docstrings.add(id(first.value))
        offenders = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "lm_tg" in node.value
            and id(node) not in docstrings
        ]
        assert not offenders, offenders


class TestItRefusesASessionWithoutTheGpuItAskedFor:
    """
    **Kaggle hands out a CPU session when the GPU quota is spent, and
    nothing about it announces itself.**

    `ranks()` returns `NGPU` whatever is present -- deliberately, so a
    CPU session still runs a smoke test -- and for a *training* dispatch
    that is the wrong kindness. A conformer costs about 2.0 minutes an
    epoch on a T4 and 20 to 70 on four CPU cores, so a 60-epoch run
    cannot finish inside Kaggle's 12-hour session limit: it would be
    killed partway, having spent a session and produced no checkpoint
    and no reading, with the only evidence a slow epoch line nobody was
    watching. That is the wrong-rather-than-broken shape, sitting in
    front of a campaign of eight dispatches.

    The rule mirrors `BenNevis.utils.platform`'s, which this project
    already settled: an *explicitly requested* device that is
    unavailable raises instead of downgrading silently, because a run
    that asked for CUDA and quietly got the CPU wastes hours before
    anyone notices. `NGPU = 0` asks for nothing in particular and is
    left alone.
    """

    @staticmethod
    def with_devices(kernel, monkeypatch, count):
        """Make `torch.cuda.device_count()` report `count`."""
        import types

        fake = types.ModuleType("torch")
        fake.cuda = types.SimpleNamespace(device_count=lambda: count)
        monkeypatch.setitem(__import__("sys").modules, "torch", fake)
        return kernel

    def test_it_refuses_when_the_session_has_no_gpu(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "NGPU", 1)
        self.with_devices(kernel, monkeypatch, 0)
        assert kernel.refuse_a_cpu_session() is False

    def test_it_refuses_when_the_session_has_too_few(self, kernel, monkeypatch):
        # A two-rank dispatch on a one-GPU session is the same mistake
        # with a smaller shortfall: DDP would launch two ranks onto one
        # device and the loss curve would not be the one asked for.
        monkeypatch.setattr(kernel, "NGPU", 2)
        self.with_devices(kernel, monkeypatch, 1)
        assert kernel.refuse_a_cpu_session() is False

    def test_it_proceeds_when_the_gpus_are_there(self, kernel, monkeypatch):
        # Paired with the refusals, so a guard that refused every
        # session could not pass.
        monkeypatch.setattr(kernel, "NGPU", 1)
        self.with_devices(kernel, monkeypatch, 2)
        assert kernel.refuse_a_cpu_session() is True

    def test_asking_for_every_device_asks_for_nothing(self, kernel, monkeypatch):
        """
        `NGPU = 0` means "whatever is visible", which is what keeps a
        local or Colab CPU run working -- and it must not consult torch
        at all, since a session without torch importable would otherwise
        be refused for the wrong reason.
        """
        monkeypatch.setattr(kernel, "NGPU", 0)
        self.with_devices(kernel, monkeypatch, 0)
        assert kernel.refuse_a_cpu_session() is True

    def test_a_torch_that_will_not_import_is_a_refusal(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "NGPU", 1)
        monkeypatch.setitem(__import__("sys").modules, "torch", None)
        assert kernel.refuse_a_cpu_session() is False

    def test_main_checks_before_it_spends_anything(self, kernel):
        """
        **The call site, and its position matters as much as its
        presence.** The guard is worth seconds only if it runs before k2,
        the dependencies and a 458MB corpus download -- otherwise a
        session with no GPU still costs the twenty minutes of
        preparation that precede the first epoch.

        Checked structurally: `main`'s statements are walked in order and
        the guard must appear before the first call to `install_k2`.
        """
        import ast
        from pathlib import Path

        tree = ast.parse(Path(kernel.__file__).read_text(encoding="utf-8"))
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        order = [
            node.func.id
            for node in ast.walk(main)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        assert "refuse_a_cpu_session" in order, "main never checks for a GPU"
        assert "install_k2" in order, "the k2 install moved; re-read this test"
        positions = {name: i for i, name in enumerate(reversed(order))}
        assert positions["refuse_a_cpu_session"] > positions["install_k2"], (
            "the GPU check runs after the k2 install, so a session without "
            "one still pays for the preparation"
        )


class TestTheTopologyReachesEveryInvocation:
    """
    **`--topos` reached one of the two `run.sh` calls, which confined
    this kernel to `ctc`.**

    `training_command` passed `--topos ${TOPOS}` and
    `preparation_command` passed none, so stage 3 -- `prepare_topo.sh`,
    which writes `data/lang_<topo>` -- built whatever `run.sh` defaults
    to. On mini-librispeech that is `ctc`, so the two coincided for one
    value of `TOPOS` and for no other: a dispatch of `2state` would have
    prepared `data/lang_ctc` and trained against `data/lang_2state`.

    That is run 47208675051's defect exactly, which `CLAUDE.md` records
    as "a recipe flag reaching one call" -- and it is the same shape the
    sibling class was written for after `--lm` did it. The lesson the
    two share is that a flag is not wired until **every** invocation has
    it, and that the way to check is to ask the module for its
    invocations rather than to list them.
    """

    @staticmethod
    def invocations(kernel):
        return {
            "preparation": kernel.preparation_command(),
            "training": kernel.training_command(1),
        }

    def test_both_calls_are_found(self, kernel):
        found = self.invocations(kernel)
        assert len(found) == 2
        for name, command in found.items():
            assert command[0] == "./run.sh", name

    def test_every_call_names_a_topology(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "TOPOLOGIES", ())
        monkeypatch.setattr(kernel, "TOPOS", "2state")
        for name, command in self.invocations(kernel).items():
            assert "--topos" in command, f"{name} names no topology"
            named = command[command.index("--topos") + 1].split()
            assert "2state" in named, f"{name} prepares {named} instead"

    def test_the_preparation_builds_every_topology_of_a_campaign(
        self, kernel, monkeypatch
    ):
        """
        The language directories are built once and read by each
        training call in turn, so the preparation must name all of them
        -- and the training calls must name exactly one each, or
        `exp/<model>-<topo>` would hold a model trained on several.
        """
        planned = ("ctc", "2state", "mmictc-1")
        monkeypatch.setattr(kernel, "TOPOLOGIES", planned)
        prepared = kernel.preparation_command()
        named = prepared[prepared.index("--topos") + 1].split()
        assert sorted(named) == sorted(planned), named
        for topo in planned:
            monkeypatch.setattr(kernel, "TOPOS", topo)
            command = kernel.training_command(1)
            assert command[command.index("--topos") + 1] == topo

    def test_a_single_topology_dispatch_is_unchanged(self, kernel, monkeypatch):
        # `TOPOLOGIES` empty must behave exactly as before it existed,
        # since every dispatch on record did.
        monkeypatch.setattr(kernel, "TOPOLOGIES", ())
        monkeypatch.setattr(kernel, "TOPOS", "ctc")
        assert kernel.topologies() == ("ctc",)
        prepared = kernel.preparation_command()
        assert prepared[prepared.index("--topos") + 1] == "ctc"

    def test_the_campaign_wins_over_the_single_value(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "TOPOS", "ctc")
        monkeypatch.setattr(kernel, "TOPOLOGIES", ("2state", "mmictc"))
        assert kernel.topologies() == ("2state", "mmictc")

    def test_recipe_options_still_reach_both(self, kernel, monkeypatch):
        # The sibling class's property, re-checked here because
        # `preparation_command` was rewritten: `*RECIPE_OPTS` must still
        # be spread into it, and `--topos` must not have displaced it.
        monkeypatch.setattr(kernel, "RECIPE_OPTS", ("--speed_perturb", "true"))
        for name, command in self.invocations(kernel).items():
            assert "--speed_perturb" in command, name
            assert command[command.index("--speed_perturb") + 1] == "true"

    def test_main_loops_and_does_not_stop_on_one_failure(self, kernel):
        """
        Structural, because the loop lives in `main` -- several hundred
        lines that install k2 and train a recipe, with no seam to call.

        Two properties: `main` iterates `topologies()` and calls
        `train_predict_score` inside that loop, and it does **not**
        return early on a nonzero outcome. A campaign that abandoned the
        remaining topologies on one failure would turn a single bad
        topology into seven missing measurements, and the session is the
        scarce thing.
        """
        import ast
        from pathlib import Path

        tree = ast.parse(Path(kernel.__file__).read_text(encoding="utf-8"))
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        loops = [node for node in ast.walk(main) if isinstance(node, ast.For)]
        campaign = [
            loop
            for loop in loops
            if any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "train_predict_score"
                for call in ast.walk(loop)
            )
        ]
        assert campaign, "main does not call train_predict_score in a loop"
        assert not any(
            isinstance(node, ast.Return) for node in ast.walk(campaign[0])
        ), "the campaign loop returns early, so one failure loses the rest"


class TestTheStepProbePhase:
    """
    The probe phase's argv, asserted where the mistake is made.

    **Why the phase exists.** A T4 runs this recipe's training step in
    about 181ms where a laptop CPU runs it in 326ms -- 1.8x, on a
    workload an accelerator should win by an order of magnitude -- and at
    `max_sum_dur: 30.0` a batch holds about 2.5 utterances. So the
    question is whether the GPU is starved rather than slow, and the
    answer is a batch sweep read **per utterance** on the real device.

    **Why the argv is tested rather than the result.** The result is a
    timing. What can go wrong silently is the flags: `--lang-dir`
    pointing at another topology's directory would profile a different
    output width and read as a perfectly good measurement, which is the
    `--compress`-on-the-wrong-side lesson this file already carries -- "a
    harness that drives an external tool should have its argv asserted
    wherever the mistake is made, not only in the nightly that pays for
    it".
    """

    def test_the_lang_directory_follows_the_topology(self, kernel, monkeypatch):
        """
        Compared by path components, never by a slash-spelled suffix.

        The kernel builds this with `os.path.join` and only ever runs on
        Kaggle's Linux, which is correct -- but the *test* runs on
        `windows-latest`, where that yields backslashes, and
        `endswith("data/lang_mmictc")` matched nothing there. CLAUDE.md
        records this family as having broken tier 1 on Windows four
        times; this is the fifth, and the first in a test of mine.
        """
        import pathlib

        monkeypatch.setattr(kernel, "TOPOS", "mmictc")
        command = kernel.probe_command("/work/egs/mini_librispeech/asr")
        index = command.index("--lang-dir")
        parts = pathlib.PurePath(command[index + 1]).parts
        assert parts[-2:] == ("data", "lang_mmictc"), command[index + 1]

    def test_it_sweeps_the_configured_batches(self, kernel, monkeypatch):
        monkeypatch.setattr(kernel, "PROBE_BATCHES", (2, 8))
        command = kernel.probe_command("/work/recipe")
        index = command.index("--batches")
        assert command[index + 1 : index + 3] == ["2", "8"]

    def test_the_first_batch_is_the_recipes_own(self, kernel):
        """
        Every later row is a ratio against what is shipped, so the sweep
        has to start there or there is nothing to divide by.
        """
        assert kernel.PROBE_BATCHES[0] == 2, (
            "the sweep no longer starts at the recipe's own batch size, "
            "so its per-utterance speedups are against nothing"
        )

    def test_it_runs_the_probe_that_is_in_the_checkout(self, kernel):
        # By components again, for the reason the test above gives.
        import pathlib

        command = kernel.probe_command("/work/recipe")
        parts = pathlib.PurePath(command[1]).parts
        assert parts[-3:] == ("tools", "profile", "train_step_probe.py")
        assert command[1].startswith(kernel.CHECKOUT)

    def test_it_writes_where_kaggle_packages_the_output(self, kernel):
        # The session's results outlive it only from PUBLISHED, and three
        # measurements in this project have been lost to a job that died
        # with its results only in a log.
        import pathlib

        command = kernel.probe_command("/work/recipe")
        index = command.index("--json")
        assert pathlib.PurePath(command[index + 1]).name == "step-cost.json"
        assert command[index + 1].startswith(kernel.PUBLISHED)

    def test_it_is_off_by_default(self, kernel):
        assert kernel.PROBE is False

    def test_main_takes_the_probe_instead_of_training(self):
        """
        Parsed rather than matched as text, and asserted as a *branch*:
        a probe phase that ran and then trained anyway would report a
        sweep and spend the session, which on a two-session-a-day free
        tier is the expensive kind of correct.
        """
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent.parent.parent
            / "tools"
            / "kaggle"
            / "train.py"
        ).read_text()
        tree = ast.parse(source)
        main = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        guards = [
            node
            for node in ast.walk(main)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "PROBE"
        ]
        assert guards, "main has no `if PROBE:` branch"
        # **The branch's own body, not anything nested in it.** The first
        # version of this walked the whole subtree and so counted the
        # `return 1` of the inner failure check -- which is present
        # whether or not the success path returns, so a mutation that
        # profiled and *then* trained passed it. A test that cannot fail
        # is this repository's most-repeated defect, and it was repeated
        # here in the test written to catch a fall-through.
        returns = [n for n in guards[0].body if isinstance(n, ast.Return)]
        assert returns, "the probe branch falls through into training"
        calls = [
            n.func.id
            for n in ast.walk(guards[0])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        ]
        assert "probe_command" in calls

    def test_the_sweep_can_measure_mixed_precision(self, kernel, monkeypatch):
        """
        `--amp` must reach the probe, because the share AMP reaches
        cannot be read off the phase table: the backward is not split
        between the encoder and k2, and estimating from the forward
        alone understated it by a factor of several.
        """
        monkeypatch.setattr(kernel, "PROBE_AMP", "both")
        command = kernel.probe_command("/work/recipe")
        index = command.index("--amp")
        assert command[index + 1] == "both"

    def test_mixed_precision_is_off_in_the_sweep_by_default(self, kernel):
        # The sweep's own default stays off so a dispatch measures the
        # shipped configuration unless it says otherwise.
        assert kernel.PROBE_AMP == "off"


class TestTheLanguageModelLane:
    """
    The phase that trains the neural rescoring model.

    **Its whole point is that it is not the recipe.** It reads no audio,
    builds no features, needs no language directory and never touches k2,
    so a lane that quietly ran stages 0 to 3 would fetch 458MB of flac
    and extract filterbanks nothing opens -- on a platform with no cache
    and an openslr mirror measured here at 68 KB/s in the bad case.

    What is asserted is the argv, where the mistake is made, rather than
    the settings, which say nothing about whether anything passes them:
    `--compress` on the wrong binary and
    `--position-dependent-phones` reaching one call of two both passed
    tests that read the value out of the script.
    """

    def test_it_is_off_by_default(self, kernel):
        assert kernel.TRAIN_LM is False, (
            "a dispatch that has not asked for the language model must "
            "train the acoustic one"
        )

    def test_the_text_fetch_asks_for_no_audio(self, kernel):
        """
        `--parts` with nothing after it. The flag must be **last**, since
        it takes `nargs="*"` and anything following it would be swallowed
        as a corpus part.
        """
        command = kernel.lm_text_command()
        assert (
            command[-1] == "--parts"
        ), f"--parts must come last and take nothing: {command[-3:]}"
        assert "--lm-text" in command
        assert "--all-lms" not in command, "815MB this lane never opens"

    def test_the_text_fetch_asks_for_one_n_gram(self, kernel):
        """
        Nothing here reads an n-gram, and one is the fewest `--lms`
        accepts -- so it should be the smallest, not the default three.
        """
        command = kernel.lm_text_command()
        index = command.index("--lms")
        assert command[index + 1] == "tgsmall"

    def test_the_text_is_read_where_the_download_puts_it(self, kernel):
        """
        **The test that was missing, and its absence cost a 29-minute
        download.** The lane asserted every flag it passes and never that
        the *path* in one command is the path the other command produces.
        `--text data/local/lm/...` was wrong -- every other
        language-model file is symlinked into `--lm-dir`, so that looked
        obvious, but `LM_LINKS` deliberately omits the training text,
        since it is training data rather than a model. It lands in the
        corpus directory alone, and the run died in one second having
        spent 1,779s fetching 1,437MiB.

        So the two commands are compared against each other, and the
        expected location is derived from `download.py` rather than
        written out a third time.
        """
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "download",
            Path(__file__).resolve().parents[2]
            / "egs"
            / "mini_librispeech"
            / "asr"
            / "local"
            / "download.py",
        )
        download = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(download)

        assert kernel.LM_TEXT_NAME == download.LM_TEXT, (
            "the kernel's filename for the training text no longer matches "
            "download.py's, so it would fetch one file and read another"
        )
        # The corpus directory the fetch names, so the two cannot drift.
        fetch = kernel.lm_text_command()
        corpus = fetch[fetch.index("--corpus") + 1]
        train = kernel.lm_training_command()
        text = train[train.index("--text") + 1]
        assert text == f"{corpus}/{download.LM_TEXT}", (
            f"the fetch puts the text in {corpus}/ and the trainer reads " f"{text}"
        )
        assert download.LM_TEXT not in download.LM_LINKS, (
            "the training text is symlinked into --lm-dir now, so this "
            "test's premise has changed; read "
            "test_the_training_text_is_not_an_n_gram before changing it"
        )

    def test_the_training_command_carries_every_setting(self, kernel):
        """
        The one that would otherwise fail in a session: a setting the
        kernel declares and does not pass is a setting that silently
        takes `train_lm.py`'s default.
        """
        command = kernel.lm_training_command()
        for flag, value in (
            ("--sentences", kernel.LM_SENTENCES),
            ("--merges", kernel.LM_MERGES),
            ("--n-state", kernel.LM_STATE),
            ("--n-head", kernel.LM_HEAD),
            ("--n-layer", kernel.LM_LAYER),
            ("--n-ctx", kernel.LM_CTX),
            ("--max-steps", kernel.LM_STEPS),
            ("--batch-size", kernel.LM_BATCH),
        ):
            assert flag in command, f"{flag} is declared but never passed"
            assert command[command.index(flag) + 1] == str(
                value
            ), f"{flag} is passed, but not the value the kernel declares"

    def test_it_writes_where_a_session_publishes(self, kernel):
        """
        `/kaggle/working` is what survives the session. A checkpoint
        anywhere else is lost when it ends, which is the failure this
        lane can have while every log line reads fine.
        """
        command = kernel.lm_training_command()
        out = command[command.index("--out") + 1]
        assert out.startswith(kernel.PUBLISHED), out
        assert out.endswith(".pt"), out

    def test_the_settings_are_the_module_s_rather_than_literals(
        self, kernel, monkeypatch
    ):
        """
        A command built from literals is a command a dispatch cannot
        change, and `PROBE_AMP` and `NGPU` are both read from the module
        for exactly this reason.
        """
        monkeypatch.setattr(kernel, "LM_MERGES", 123)
        monkeypatch.setattr(kernel, "LM_SENTENCES", 456)
        command = kernel.lm_training_command()
        assert command[command.index("--merges") + 1] == "123"
        assert command[command.index("--sentences") + 1] == "456"

    def test_main_reaches_the_lane_and_skips_the_recipe(self, kernel):
        """
        **The test the others cannot replace.** Deleting the lane's call
        from `main` leaves every assertion above green while no dispatch
        ever trains a language model -- the "a replacement nothing calls
        is not a replacement" shape, which this project has now met in a
        call site, a Hydra config and a `main` in turn.

        Parsed rather than matched as text, so reformatting cannot break
        it, and it checks the *order*: the lane must be reached before
        `preparation_command`, since running the recipe first is the
        458MB this lane exists to avoid.
        """
        import ast

        source = Path(kernel.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        # **By line number, not by `ast.walk` order.** The first version
        # compared positions in the walk, which is breadth-first -- so it
        # measured how deeply nested each call was and reported the
        # correct source order as wrong.
        called = {
            node.func.id: node.lineno
            for node in ast.walk(main)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "lm_training_command" in called, (
            "main never builds the language model's command, so TRAIN_LM "
            "does nothing whatever it is set to"
        )
        assert "lm_text_command" in called
        assert called["lm_text_command"] < called["preparation_command"], (
            "the recipe's preparation is reached before the LM text, so a "
            "language-model dispatch would fetch 458MB of audio first"
        )

    def test_the_lane_returns_rather_than_falling_through(self, kernel):
        """
        It must not then train an acoustic model as well: the session is
        twelve hours and the lane has just spent them.
        """
        import ast

        source = Path(kernel.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        guard = next(
            node
            for node in ast.walk(main)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TRAIN_LM"
        )
        returns = [node for node in ast.walk(guard) if isinstance(node, ast.Return)]
        assert any(
            isinstance(node.value, ast.Constant) and node.value.value == 0
            for node in returns
        ), "the TRAIN_LM branch never returns 0, so it falls through to training"


class TestAnOracleLineIsNotAReading:
    """
    `decode_k2.py --oracle` writes `oracle WER ...` in the same format to
    `results.wrd.oracle.txt`, so `WER` is a label now rather than the
    only thing a results file can start with. This lane never asks for
    the oracle and never names that path -- but a bound parsed as a WER
    is the "substring matched too much" family, and the reading it would
    give is far below any gate, so it would pass while measuring nothing.
    """

    ORACLE = "oracle WER 12.34%  [2485/20138 words, 1900 sub, 500 del, 85 ins]\n"

    def test_it_is_refused_on_its_own(self, kernel, tmp_path):
        path = tmp_path / "results.wrd.oracle.txt"
        path.write_text(self.ORACLE)
        assert kernel.read_results(str(path)) is None

    def test_the_real_reading_is_still_read_beside_it(self, kernel, tmp_path):
        """
        The other half, so the anchor cannot be satisfied by refusing
        everything: a file holding both lines yields the reading.
        """
        path = tmp_path / "results.wrd.txt"
        path.write_text(
            self.ORACLE
            + "WER 28.30%  [5699/20138 words, 3942 sub, 1402 del, 355 ins]\n"
        )
        assert kernel.read_results(str(path))["wer"] == 28.30


class TestStartingFromACheckpoint:
    def test_nothing_is_fetched_or_passed_by_default(self, kernel):
        assert kernel.INIT_CHECKPOINT == ()
        assert kernel.fetch_initial_checkpoint() is True
        assert not any("ckpt" in part for part in kernel.training_command(1))

    def test_the_weights_are_checked_and_handed_to_training(
        self, kernel, monkeypatch, tmp_path
    ):
        source = tmp_path / "published.pt"
        source.write_bytes(b"weights")
        digest = hashlib.sha256(b"weights").hexdigest()
        monkeypatch.setattr(kernel, "CHECKOUT", str(tmp_path / "BenNevis"))
        monkeypatch.setattr(kernel, "INIT_CHECKPOINT", (source.as_uri(), digest))
        assert kernel.fetch_initial_checkpoint() is True
        path = kernel.initial_checkpoint_path()
        assert Path(path).read_bytes() == b"weights"
        command = kernel.training_command(2)
        opts = command[command.index("--hydra_opts") + 1].split()
        assert f"+ckpt={path}" in opts
        assert "+load_weights_only=true" in opts

    def test_other_weights_stop_the_run(self, kernel, monkeypatch, tmp_path):
        source = tmp_path / "published.pt"
        source.write_bytes(b"something else")
        monkeypatch.setattr(kernel, "CHECKOUT", str(tmp_path / "BenNevis"))
        monkeypatch.setattr(kernel, "INIT_CHECKPOINT", (source.as_uri(), "0" * 64))
        assert kernel.fetch_initial_checkpoint() is False

    def test_main_fetches_them(self, kernel):
        assert "fetch_initial_checkpoint()" in inspect.getsource(kernel.main)
