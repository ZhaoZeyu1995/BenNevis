"""
Check every recipe's optimiser configuration against the installed torch.

A recipe config names a class and a dictionary of keyword arguments, and
`run/train.py` passes the second to the first. Nothing verifies the two agree
until a training run starts, which for a real corpus is a long way in. When
torch removes a parameter the config becomes a crash that only a full recipe
run can find: `ReduceLROnPlateau` lost `verbose`, and all four recipes in
this repository carried it, so every one of them was broken against current
torch while every test passed.

This reads the configs and compares them with the signatures of the classes
they name. It is a second, not a recipe, and it would have caught that.

What it cannot check is whether a value is sensible -- only that the argument
exists. That is the right boundary: a wrong learning rate is a research
decision, a nonexistent argument is a defect.

Marked `torch`, since the whole point is to compare against the installed
torch rather than against a list written down here.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import inspect
from pathlib import Path

import pytest

pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

pytestmark = pytest.mark.torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EGS = REPO_ROOT / "egs"


def opt_configs():
    """Every optimiser config file in every recipe, as (id, path) pairs."""
    paths = sorted(EGS.glob("*/*/conf/opts/*.yaml"))
    return [pytest.param(path, id=path.relative_to(EGS).as_posix()) for path in paths]


CONFIGS = opt_configs()


def load(path: Path):
    """The parsed config, which is a list of optimiser entries."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(module_name: str, class_name: str):
    """
    Import a class the way `BenNevis.utils.misc.dynamic_import` does.

    Imported here rather than called, because the point is to check the
    config against torch rather than to exercise the import helper.
    """
    import importlib

    module = importlib.import_module(module_name)
    assert hasattr(module, class_name), f"{module_name} has no {class_name}"
    return getattr(module, class_name)


def accepted(cls):
    """
    The keyword arguments a class's constructor accepts.

    Returns None when the signature takes arbitrary keywords, in which case
    there is nothing to check.
    """
    signature = inspect.signature(cls.__init__)
    parameters = signature.parameters
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return None
    return {
        name
        for name, parameter in parameters.items()
        if name != "self"
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }


def check(cls, kwargs, where):
    """Assert every configured keyword exists on the class."""
    allowed = accepted(cls)
    if allowed is None:
        return
    unknown = sorted(set(kwargs or {}) - allowed)
    assert not unknown, (
        f"{where}: {cls.__module__}.{cls.__qualname__} does not accept "
        f"{unknown}. The installed torch is {__import__('torch').__version__}; "
        f"it accepts {sorted(allowed)}. A removed parameter here is a crash "
        f"that only a full recipe run would otherwise find."
    )


class TestOptimisers:
    @pytest.mark.parametrize("path", CONFIGS)
    def test_the_config_is_a_list_of_entries(self, path):
        config = load(path)
        assert isinstance(config, list), f"{path}: expected a list"
        assert config, f"{path}: no optimisers configured"

    @pytest.mark.parametrize("path", CONFIGS)
    def test_every_optimiser_exists_and_accepts_its_kwargs(self, path):
        for index, entry in enumerate(load(path)):
            where = f"{path.relative_to(REPO_ROOT)} [{index}]"
            for key in ("module", "name", "nickname"):
                assert key in entry, f"{where}: missing {key!r}"
            cls = resolve(entry["module"], entry["name"])
            check(cls, entry.get("kwargs"), where)

    @pytest.mark.parametrize("path", CONFIGS)
    def test_every_scheduler_exists_and_accepts_its_kwargs(self, path):
        """
        The one that matters: ReduceLROnPlateau's `verbose` was removed from
        torch, and every recipe passed it.
        """
        for index, entry in enumerate(load(path)):
            for position, scheduler in enumerate(entry.get("lr_schedulers", [])):
                where = (
                    f"{path.relative_to(REPO_ROOT)} "
                    f"[{index}].lr_schedulers[{position}]"
                )
                for key in ("module", "name"):
                    assert key in scheduler, f"{where}: missing {key!r}"
                cls = resolve(scheduler["module"], scheduler["name"])
                check(cls, scheduler.get("kwargs"), where)


class TestTheCheckItself:
    """
    The check has to reject something, or it is decoration.
    """

    def test_a_removed_parameter_is_caught(self):
        import torch

        with pytest.raises(AssertionError, match="does not accept"):
            check(
                torch.optim.lr_scheduler.ReduceLROnPlateau,
                {"mode": "min", "verbose": True},
                "synthetic",
            )

    def test_a_valid_parameter_passes(self):
        import torch

        check(
            torch.optim.lr_scheduler.ReduceLROnPlateau,
            {"mode": "min", "factor": 0.5, "patience": 4},
            "synthetic",
        )

    def test_a_class_taking_arbitrary_keywords_is_not_second_guessed(self):
        class Anything:
            def __init__(self, required, **kwargs):
                pass

        assert accepted(Anything) is None
        check(Anything, {"whatever": 1}, "synthetic")

    def test_the_message_names_the_torch_version(self):
        import re

        import torch

        # Escaped: `match` is a regular expression, and a CPU wheel reports
        # "2.15.0+cpu", whose `+` is a quantifier. The message was right and
        # the pattern was wrong -- it passed locally on a build whose version
        # happens to contain no metacharacters.
        with pytest.raises(AssertionError, match=re.escape(torch.__version__)):
            check(
                torch.optim.lr_scheduler.ReduceLROnPlateau,
                {"verbose": True},
                "synthetic",
            )


def trainer_configs():
    """
    Every recipe's trainer config, de-duplicated through symlinks.

    `egs/librispeech/asr{2,3}/conf` are symlinks to asr1's, so globbing
    the paths alone would check one file three times and report three
    failures for one defect.
    """
    paths = sorted({path.resolve() for path in EGS.glob("*/*/conf/trainer/*.yaml")})
    return [
        pytest.param(path, id=path.relative_to(REPO_ROOT / "egs").as_posix())
        for path in paths
    ]


TRAINER_CONFIGS = trainer_configs()


class TestTheTrainerConfigs:
    """
    `run/train.py` splats a recipe's trainer config into `Trainer`, so the
    config's keys and the constructor's parameters are one interface with
    its two halves in different files.

    Both directions fail, and they fail differently. An unknown key is a
    `TypeError` from `Trainer(**cfg.trainer)` -- loud, and a long way in
    on a real corpus. A key `Trainer` accepts and the config omits is
    worse than loud: **it cannot be set at all.** Hydra's struct mode
    refuses `trainer.warmup_steps=500` for a key the config does not
    hold, so a setting that is implemented and tested is unreachable
    from every recipe until the config declares it -- which is what
    happened to the warmup, and cost a dispatched GPU run that died in
    seven seconds.
    """

    @pytest.mark.parametrize("path", TRAINER_CONFIGS)
    def test_every_key_is_a_parameter_of_the_trainer(self, path):
        from BenNevis.core.trainer import Trainer

        names = set(inspect.signature(Trainer.__init__).parameters)
        with open(path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        unknown = sorted(set(config) - names)
        assert not unknown, (
            f"{path.name} configures {unknown}, which Trainer.__init__ does "
            "not take -- run/train.py would raise TypeError once training "
            "started"
        )

    @pytest.mark.parametrize("path", TRAINER_CONFIGS)
    def test_the_warmup_is_declared_so_it_can_be_overridden(self, path):
        with open(path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        assert "warmup_steps" in config, (
            f"{path.name} does not declare warmup_steps, so Hydra's struct "
            "mode will refuse trainer.warmup_steps=N and no run of this "
            "recipe can use a warmup. Declare it, with zero for none."
        )

    def test_the_warmup_is_a_parameter_the_trainer_takes(self):
        """
        The other half of the coupling, which is what makes the test above
        a check rather than a restatement: declaring a key no constructor
        reads would satisfy it and reach nothing.
        """
        from BenNevis.core.trainer import Trainer

        assert "warmup_steps" in inspect.signature(Trainer.__init__).parameters

    @pytest.mark.parametrize("path", TRAINER_CONFIGS)
    def test_mixed_precision_is_declared_so_it_can_be_overridden(self, path):
        """
        The same coupling as the warmup, for the same reason: a setting
        absent from the config cannot be switched on from a recipe at
        all, however well it is implemented and tested.
        """
        with open(path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        assert "amp" in config, (
            f"{path.name} does not declare amp, so Hydra's struct mode "
            "will refuse trainer.amp=true and no run of this recipe can "
            "use mixed precision. Declare it, false for none."
        )

    @pytest.mark.parametrize("path", TRAINER_CONFIGS)
    def test_mixed_precision_is_on_only_where_the_ledger_says_so(self, path):
        """
        **A coupling now, where it was a prohibition.** This asserted
        `amp is False` everywhere, on the reasoning that every figure in
        both ledgers was measured without it -- true until
        mini-librispeech's anchor was re-anchored to a run that used it,
        at which point a flat prohibition would forbid the measured
        default rather than protecting it.

        What the rule really was, and is now checked as: a recipe may
        train in mixed precision **only if its ledger's anchor was
        measured that way**. A recipe with no ledger has nothing to
        anchor against and keeps it off. That is the same coupling as
        the grammar's, and it fails in the direction that matters --
        switching `amp` on without re-anchoring.
        """
        import json

        with open(path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)

        # `parents[3]`, the corpus, not `parents[2]`, the recipe: both
        # `egs/yesno/asr` and `egs/mini_librispeech/asr` yield "asr", so
        # the shallower index would look up one corpus's ledger for the
        # other's recipe. The ledgers are named by corpus.
        corpus = path.parents[3].name
        ledger = REPO_ROOT / "tests" / "golden" / "wer" / f"{corpus}.json"
        anchored = False
        if ledger.is_file():
            with open(ledger, "r", encoding="utf-8") as handle:
                anchored = bool(json.load(handle).get("measured", {}).get("amp"))

        if config["amp"]:
            assert anchored, (
                f"{path.name} enables amp while {corpus}'s ledger anchor "
                f"was not measured with it -- that is a change to what "
                f"the recipe trains with no reading to judge it by"
            )
        else:
            assert not anchored, (
                f"{corpus}'s anchor was measured with amp while "
                f"{path.name} has it off, so the ledger gates a "
                f"configuration the recipe does not train"
            )

    def test_mixed_precision_is_a_parameter_the_trainer_takes(self):
        from BenNevis.core.trainer import Trainer

        assert "amp" in inspect.signature(Trainer.__init__).parameters

    def test_it_found_some_configs(self):
        # The glob is two levels of wildcard; one that matched nothing would
        # parametrise to nothing and pass silently.
        assert len(TRAINER_CONFIGS) >= 5
