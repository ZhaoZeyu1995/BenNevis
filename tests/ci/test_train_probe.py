"""
The training throughput probe, and the workflow that runs it.

Tier 1 for everything that reads the workflow and the probe's source;
the two tests that build a real encoder carry the `torch` marker and
`importorskip` inside themselves, so this module stays collectible where
torch is absent.

**Why the probe exists.** mini-librispeech costs 20 to 70.4 minutes an
epoch with no predictor, and nothing said where that went. A single
utterance's forward and backward through the recipe's own encoder is
about 1,938ms at one thread, and 1,519 of those is some forty minutes --
so the encoder is nearly the whole epoch. The two knobs that might buy
it back, `OMP_NUM_THREADS=1` and `max_sum_dur: 30.0`, are both set to
values nobody has measured, and a BLSTM's cost does not follow from core
count, so they have to be measured on the hardware that trains.

**What these tests are for.** The probe's own numbers cannot be asserted
-- they are timings, and this project's record is full of reasons not to
trust a timing from an unlabelled machine. What can be asserted is that
the probe measures the shape the recipe really trains, that a measurement
survives the job, and that the workflow cannot affect a pull request.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "train-probe.yml"
PROBE = REPO_ROOT / "tools" / "profile" / "encoder_probe.py"
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr"


def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def triggers():
    """
    The workflow's `on:` block.

    YAML 1.1 reads a bare `on` as the boolean true, so a workflow's
    triggers live under `True` rather than under `"on"` -- which is a
    trap worth one helper rather than one `try` per test.
    """
    parsed = workflow()
    return parsed[True] if True in parsed else parsed["on"]


def inputs():
    return triggers()["workflow_dispatch"]["inputs"]


def job():
    (only,) = workflow()["jobs"].values()
    return only


def step(name):
    for candidate in job()["steps"]:
        if name in (candidate.get("name") or ""):
            return candidate
    raise AssertionError(f"no step whose name contains {name!r}")


class TestItIsADispatchOnlyMeasurement:
    """
    The same standard `determinize.yml` is held to: a measurement must
    not be able to fail somebody's pull request, and must not run on a
    schedule where nobody asked for it.
    """

    def test_it_has_no_other_trigger(self):
        assert set(triggers()) == {"workflow_dispatch"}, (
            f"the probe triggers on {sorted(triggers())}; a measurement "
            f"that runs on a push or a schedule is a gate"
        )

    def test_it_is_not_scheduled(self):
        text = WORKFLOW.read_text()
        assert "schedule:" not in text
        assert "cron" not in text

    def test_it_only_reads_the_repository(self):
        assert workflow()["permissions"] == {"contents": "read"}


class TestItMeasuresWhatTheRecipeTrains:
    """
    **The property that makes the probe worth anything.** A probe
    measuring an encoder the recipe does not train would be worse than
    no probe, so the shape is read out of the recipe's own
    `conf/model/*.yaml` rather than restated -- the same reason
    `test_decode_k2_settings.py` reads the recipe's flags instead of
    keeping a copy of them.
    """

    def test_the_probe_reads_the_recipe_configuration(self):
        text = PROBE.read_text()
        assert "conf" in text and "config.yaml" in text, (
            "the probe does not read a recipe's configuration, so the "
            "encoder it measures can drift from the one trained"
        )
        assert "def read_model_conf" in text

    def test_the_probe_hardcodes_no_encoder_shape(self):
        """
        The shapes that decide the cost -- layers, units, projections,
        the subsampling -- must appear nowhere as literals, or a config
        change would leave the probe measuring the old model while
        looking correct.
        """
        source = PROBE.read_text()
        # Comments and docstrings quote measured figures deliberately;
        # it is executable lines that must not name a shape.
        code = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("#")
        )
        body = re.sub(r'""".*?"""', "", code, flags=re.DOTALL)
        for forbidden in ("elayers", "eunits", "eprojs", "subsample"):
            assert forbidden not in body, (
                f"the probe names {forbidden!r} in its code, so it does "
                f"not take the encoder from the recipe"
            )

    def test_the_configuration_it_reads_really_names_an_encoder(self):
        """
        Reading the right file is not enough: this asserts the file that
        exists today contains what the probe needs, so a recipe
        reorganisation fails here rather than inside a dispatched job.
        """
        default = RECIPE / "conf" / "config.yaml"
        chosen = None
        for entry in yaml.safe_load(default.read_text()).get("defaults", []):
            if isinstance(entry, dict) and "model" in entry:
                chosen = entry["model"]
        assert chosen, f"{default} names no model"
        conf = yaml.safe_load(
            (RECIPE / "conf" / "model" / f"{chosen}.yaml").read_text()
        )
        assert conf["module"] and conf["name"]
        assert conf["kwargs"]["idim"] is None, (
            "idim is derived from the features at training time, so the "
            "probe has to supply it -- if that changed, the probe's "
            "defaults are now a second source of truth"
        )

    @pytest.mark.torch
    def test_it_builds_the_recipe_encoder_for_real(self):
        """
        Not that the configuration parses, but that the thing it names
        instantiates and runs -- which is what a dispatched job does
        five minutes in.
        """
        pytest.importorskip("torch")
        import importlib.util

        spec = importlib.util.spec_from_file_location("probe", PROBE)
        probe = importlib.util.module_from_spec(spec)
        # Compiled from the source text rather than exec'd from the
        # cache: `SourceFileLoader` validates `__pycache__` on size and
        # modification time, and a mutation here can change neither.
        # The same trap `tests/kaggle/conftest.py` records.
        code = compile(PROBE.read_text(), str(PROBE), "exec")
        exec(code, probe.__dict__)

        conf = probe.read_model_conf(RECIPE)
        model = probe.build_encoder(conf, idim=8, odim=5)
        assert sum(p.numel() for p in model.parameters()) > 0

    @pytest.mark.torch
    def test_a_measured_row_is_a_time_per_utterance(self):
        """
        The probe's arithmetic, on a shape small enough to run here: a
        step's cost divided by its batch. Asserted as an ordering rather
        than a value, because a timing is not a thing to pin.
        """
        pytest.importorskip("torch")
        import importlib.util

        spec = importlib.util.spec_from_file_location("probe", PROBE)
        probe = importlib.util.module_from_spec(spec)
        exec(compile(PROBE.read_text(), str(PROBE), "exec"), probe.__dict__)

        conf = probe.read_model_conf(RECIPE)
        model = probe.build_encoder(conf, idim=8, odim=5)
        secs = probe.time_steps(
            model, batch=1, frames=6, idim=8, steps=1, backward=False
        )
        assert secs > 0, "a step cannot take no time"


class TestAMeasurementSurvivesTheJob:
    """
    Three measurements in this project have been lost to a job that died
    with its results only in a log, which is why the probe prints and
    rewrites as it goes and the upload is unconditional.
    """

    def test_the_probe_prints_each_row_as_it_finishes(self):
        text = PROBE.read_text()
        body = text[text.index("for threads in") :]
        assert "print(" in body, "the probe prints nothing per row"

    def test_the_probe_rewrites_its_json_per_row(self):
        text = PROBE.read_text()
        body = text[text.index("for threads in") :]
        assert "write_text" in body, (
            "the probe writes its JSON only after every row, so a job "
            "killed on the largest configuration yields nothing"
        )

    def test_a_crashed_probe_cannot_report_success(self):
        """
        **The defect this workflow shipped with.** The probe step ends in
        `| tee`, so without `set -eo pipefail` the pipeline's status is
        tee's and a traceback reports `success` -- which is exactly what
        the first dispatch did, and exactly what CLAUDE.md records for
        the graph gate and the `G.fst` gate. A measurement that cannot
        report its own failure is worse than no measurement.
        """
        run = step("Probe the encoder")["run"]
        assert "| tee" in run, (
            "this test assumes the step tees its output; if that "
            "changed, check whether pipefail is still what protects it"
        )
        assert "set -eo pipefail" in run, (
            "the probe step pipes into tee without pipefail, so a "
            "crashed probe reports success"
        )

    def test_the_probe_can_import_what_it_needs(self):
        """
        The other half of that first dispatch: it installed torch and
        pyyaml and died on `import numpy as np`, which
        `BenNevis.models.rnnp` has at module level. Asserted against the
        model module's own imports rather than against a list, so a new
        dependency there fails here rather than in a dispatched job.
        """
        rnnp = REPO_ROOT / "BenNevis" / "models" / "rnnp.py"
        install = step("Install torch")["run"]
        for module in ("numpy", "yaml"):
            source = "numpy" if module == "numpy" else "yaml"
            needed = f"import {source}" in rnnp.read_text() or module == "yaml"
            if needed:
                wheel = "pyyaml" if module == "yaml" else module
                assert wheel in install, (
                    f"the probe imports {module} but the workflow does "
                    f"not install {wheel}"
                )

    def test_the_upload_is_unconditional(self):
        assert step("Upload")["if"] == "always()"

    def test_the_runner_is_recorded(self):
        """
        A timing from a machine whose cores are unknown cannot be
        compared with anything, and the 3.5x epoch spread on nominally
        identical hardware is the standing reason to distrust one.
        """
        assert "nproc" in step("Record what the runner is")["run"]


class TestTheSweepSpansWhatWeShip:
    """
    The defaults have to include the configuration in use, or the
    measurement cannot say what changing it would buy.
    """

    def test_the_thread_sweep_includes_the_nightly_setting(self):
        threads = inputs()["threads"]
        assert "1" in threads["default"].split(), (
            "the sweep omits 1, which is what the nightly passes as "
            "OMP_NUM_THREADS, so nothing in the table is the baseline"
        )

    def test_the_batch_sweep_includes_what_max_sum_dur_produces(self):
        batches = inputs()["batches"]
        values = batches["default"].split()
        assert "1" in values and "2" in values, (
            "max_sum_dur 30.0 against a mean utterance of 11.85s gives "
            "one or two utterances a batch; the sweep must cover them"
        )

    def test_the_two_jobs_differ_on_threads_for_a_measured_reason(self):
        """
        **The premise the probe questioned, now answered, and the
        asymmetry it produced.**

        This test used to assert the nightly "still passes one thread",
        meaning the training baseline. After the training job moved to
        two it went on passing -- because the *decode* job still passes
        one -- so it was green while checking something it did not
        claim. That is the stale-assertion shape CLAUDE.md records, and
        the fix is to name the job.

        Training gets 2: run 46555326663 measured 1,575.6 ms an
        utterance at one thread against 1,181.8 at two, and 1,416.2
        against 899.4 at the batch of two `max_sum_dur` produces -- so
        one thread cost 1.57x of the lane that is nearly the whole
        epoch. Four was worse than two, because a 4-vCPU runner is two
        physical cores.

        Decoding keeps 1, and that is measured too rather than
        inherited: `decode_shards` forks, four processes being 3.3x
        where four threads were 1.44x, and `viterbi.py` calls
        `torch.set_num_threads(1)` in each shard, so threads there would
        contend with `--nj`.
        """
        nightly = yaml.safe_load(
            (REPO_ROOT / ".github" / "workflows" / "nightly.yml").read_text()
        )

        def threads_in(job):
            found = set()
            for candidate in nightly["jobs"][job]["steps"]:
                run = candidate.get("run") or ""
                for value in ("1", "2", "4"):
                    if f"OMP_NUM_THREADS={value}" in run:
                        found.add(value)
            return found

        assert threads_in("train") == {"2"}, (
            f"the training job passes OMP_NUM_THREADS="
            f"{sorted(threads_in('train'))}; the probe measured two as "
            f"1.57x one and four as worse than two"
        )
        assert threads_in("decode") == {"1"}, (
            f"the decode job passes OMP_NUM_THREADS="
            f"{sorted(threads_in('decode'))}; decoding forks with --nj "
            f"and viterbi.py pins each shard to one thread, so threads "
            f"there contend rather than help"
        )
