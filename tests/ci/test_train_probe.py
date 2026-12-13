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


def _load_probe():
    """
    The probe module, compiled from its source text.

    Compiled rather than imported for the reason the tests above give:
    `SourceFileLoader` validates `__pycache__` on size and modification
    time, and a mutation can change neither -- a restored file was
    served from stale bytecode twice in one day.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    exec(compile(PROBE.read_text(), str(PROBE), "exec"), module.__dict__)
    return module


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
        reading = probe.time_steps(
            model, batch=1, frames=6, idim=8, steps=1, backward=False
        )
        assert reading["seconds"] > 0, "a step cannot take no time"

    @pytest.mark.torch
    def test_the_heap_is_trimmed_before_the_baseline_is_read(self):
        """
        The ordering that makes one row's peak comparable with another's.

        glibc does not return a free block in a secondary arena to the
        kernel of its own accord, so without the trim each row inherits
        the previous row's released memory and the absolute peaks climb
        across the sweep whatever the encoder does. Reading the baseline
        first would record the inherited size as this row's own.

        Driven rather than read off the source, because this file already
        records a test that asserted a setting's presence in a script and
        went green while the script was not passing it.
        """
        pytest.importorskip("torch")
        import importlib.util

        spec = importlib.util.spec_from_file_location("probe", PROBE)
        probe = importlib.util.module_from_spec(spec)
        exec(compile(PROBE.read_text(), str(PROBE), "exec"), probe.__dict__)

        calls = []
        import BenNevis.utils.memory as memory

        real_trim, real_rss = memory.trim_malloc, memory.rss_bytes
        memory.trim_malloc = lambda: calls.append("trim")
        memory.rss_bytes = lambda: calls.append("rss") or 1
        try:
            conf = probe.read_model_conf(RECIPE)
            model = probe.build_encoder(conf, idim=8, odim=5)
            probe.time_steps(model, batch=1, frames=6, idim=8, steps=1, backward=False)
        finally:
            memory.trim_malloc, memory.rss_bytes = real_trim, real_rss

        assert "trim" in calls, "the heap is never trimmed"
        assert "rss" in calls, "the baseline is never read"
        assert calls.index("trim") < calls.index("rss"), (
            "the baseline was read before the trim, so it carries the "
            "previous configuration's freed arenas"
        )

    @pytest.mark.torch
    def test_a_row_reports_its_sample_count_so_a_glance_is_visible(self):
        """
        A peak is only as good as the number of reads behind it, and the
        sampler cannot see a spike shorter than its interval. Reporting
        the count is what distinguishes a measured row from a glanced-at
        one; a row with one sample should not read the same as a row with
        four hundred.
        """
        pytest.importorskip("torch")
        import importlib.util

        spec = importlib.util.spec_from_file_location("probe", PROBE)
        probe = importlib.util.module_from_spec(spec)
        exec(compile(PROBE.read_text(), str(PROBE), "exec"), probe.__dict__)

        conf = probe.read_model_conf(RECIPE)
        model = probe.build_encoder(conf, idim=8, odim=5)
        sampled = probe.time_steps(
            model,
            batch=1,
            frames=6,
            idim=8,
            steps=1,
            backward=False,
            rss_interval=0.001,
        )
        off = probe.time_steps(
            model,
            batch=1,
            frames=6,
            idim=8,
            steps=1,
            backward=False,
            rss_interval=0.0,
        )
        assert off["peak"] is None and off["samples"] == 0, (
            "a zero interval must not sample, which is what a platform "
            "with no readable resident size is given"
        )
        if sampled["baseline"] is None:
            pytest.skip("resident size is not readable on this platform")
        assert sampled["samples"] >= 1
        assert sampled["peak"] is not None and sampled["peak"] > 0

    @pytest.mark.torch
    def test_an_unreadable_size_is_reported_as_nothing_not_as_zero(self):
        """
        Zero MiB would read as "this configuration needed no memory" on a
        platform where the question was never put -- the rule
        `trim_malloc` follows for a missing `malloc_trim`, and the reason
        it returns None rather than False.
        """
        pytest.importorskip("torch")
        import importlib.util

        spec = importlib.util.spec_from_file_location("probe", PROBE)
        probe = importlib.util.module_from_spec(spec)
        exec(compile(PROBE.read_text(), str(PROBE), "exec"), probe.__dict__)

        assert probe.mib(None) is None
        assert probe.mib(2 * 2**20) == 2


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


class TestItMeasuresTheModelTheRecipeActuallyTrains:
    """
    The recipe's default model and Hydra's are different things, and
    they disagreed -- so the probe measured an encoder the recipe does
    not train, which is the one thing its docstring promised it could
    not do.

    `egs/mini_librispeech/asr/run.sh` declares `model=conformer` and
    passes it as an override; `conf/config.yaml`'s `defaults:` still
    names `rnnp`. The probe took Hydra's, so it built a **BLSTM** and
    reported it as "the recipe's own encoder" -- and the figures that
    came of it are in CLAUDE.md as though they described the model being
    trained, including the 1,416ms step and the conclusion that the
    encoder is nearly a whole epoch. Measured after the fix, on the same
    machine and the same 1,185 frames: the conformer's step is
    **325.8ms** against the `rnnp`'s **2,825.6ms**.

    The old test here re-derived Hydra's default and checked the probe
    agreed with it, so it confirmed the probe was consistent with the
    wrong authority. **Reading a value out of a script is not evidence
    that the script uses it** -- this file's own most-repeated lesson,
    and the fix is to compare the two authorities against each other.
    """

    def test_the_probe_builds_what_run_sh_declares(self):
        probe = _load_probe()
        chosen = probe.recipe_model(RECIPE)
        assert chosen, "run.sh declares no model= default"
        conf = probe.read_model_conf(RECIPE)
        declared = yaml.safe_load(
            (RECIPE / "conf" / "model" / f"{chosen}.yaml").read_text()
        )
        assert conf["module"] == declared["module"]
        assert conf["name"] == declared["name"]

    def test_it_prefers_run_sh_over_the_hydra_default(self):
        """
        The mutation this forbids is falling back to Hydra first, which
        is the code as it was and is green while the two agree.
        """
        probe = _load_probe()
        hydra = None
        for entry in yaml.safe_load((RECIPE / "conf" / "config.yaml").read_text()).get(
            "defaults", []
        ):
            if isinstance(entry, dict) and "model" in entry:
                hydra = entry["model"]
        chosen = probe.recipe_model(RECIPE)
        if hydra == chosen:
            pytest.skip("the two authorities agree today, so this cannot discriminate")
        conf = probe.read_model_conf(RECIPE)
        wrong = yaml.safe_load(
            (RECIPE / "conf" / "model" / f"{hydra}.yaml").read_text()
        )
        assert conf["name"] != wrong["name"], (
            f"the probe built {conf['name']}, which is Hydra's default "
            f"{hydra!r} rather than run.sh's {chosen!r}"
        )

    def test_the_width_goes_under_the_name_the_model_declares(self):
        """
        `rnnp` calls the feature width `idim` and the conformer
        `n_mels`, so setting `idim` unconditionally hands the conformer
        an argument it does not take -- which is the same aliasing that
        made the input-width guard become `resolve_input_width`.
        """
        pytest.importorskip("torch")
        probe = _load_probe()
        conf = probe.read_model_conf(RECIPE)
        model = probe.build_encoder(conf, idim=80, odim=347)
        assert sum(p.numel() for p in model.parameters()) > 0

    def test_a_named_model_overrides_both(self):
        probe = _load_probe()
        conf = probe.read_model_conf(RECIPE, model="rnnp")
        assert conf["module"].endswith("rnnp")
