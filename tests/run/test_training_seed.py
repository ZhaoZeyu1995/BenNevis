"""
Tests for the training seed.

It has to reach two places. `setup_seed` covers the initial weights and the
dropout, but the samplers reseed themselves every epoch from a seed of their
own. The default must leave both as they were, or no result recorded before
the option existed could be compared with one after it.

The order of the batches is asserted for fixed-size batches alone. The dynamic
sampler's seed decides which process gets which utterances and not the order
each process reads them in, so on one process it changes nothing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2027
"""

from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("k2")
omegaconf = pytest.importorskip("omegaconf")

from BenNevis.run import train  # noqa: E402
from BenNevis.utils.random import DEFAULT_SEED, sampler_seed  # noqa: E402

pytestmark = pytest.mark.k2

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((REPO_ROOT / "egs").glob("*/*/conf/config.yaml"))


class Reached(Exception):
    """Raised by a stub to stop `main` once the seed has been recorded."""


class TinyDataset(torch.utils.data.Dataset):
    """What the sampler and `get_dl` read from a dataset, and no more."""

    load_wav, load_feats, ctc_target, sort = False, True, False, "ascending"
    uttids = [f"utt{i:02d}" for i in range(40)]
    utt2dur = {f"utt{i:02d}": 1.0 + i % 3 for i in range(40)}

    def __init__(self, *args, **kwargs):
        pass

    def __len__(self):
        return len(self.uttids)


def data_conf(**extra):
    conf = dict(
        train_ds="train",
        valid_ds="valid",
        lang="lang",
        ratio_th=4,
        load_wav=False,
        load_feats=True,
        sort=None,
        min_dur=0.5,
        max_dur=30.0,
        max_sum_dur=6.0,
        num_workers=0,
        val_batch_size=2,
        pin_memory=False,
    )
    conf.update(extra)
    return omegaconf.OmegaConf.create(conf)


@pytest.fixture
def order(monkeypatch, tmp_path):
    """The order `get_dl` would read the training data in, for a seed."""
    monkeypatch.setattr(train, "Dataset", TinyDataset)
    # The sampler needs a group, and another test may have left one up.
    ours = not torch.distributed.is_initialized()
    if ours:
        torch.distributed.init_process_group(
            "gloo",
            store=torch.distributed.FileStore(str(tmp_path / "store"), 1),
            rank=0,
            world_size=1,
        )

    def read(*args):
        loader, _ = train.get_dl(data_conf(train_batch_size=2), *args)
        return [list(batch) for batch in loader.batch_sampler]

    yield read
    if ours:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("fixed", [False, True], ids=["dynamic", "fixed"])
class TestTheSeedReachesTheSampler:
    def sampler(self, *args, fixed):
        extra = {"train_batch_size": 2} if fixed else {}
        loader, _ = train.get_dl(data_conf(**extra), *args)
        return loader.sampler if fixed else loader.batch_sampler

    def test_another_seed(self, order, fixed):
        assert self.sampler(7, fixed=fixed).seed == 7

    def test_the_default_keeps_the_seed_it_always_had(self, order, fixed):
        """The samplers' own default is 0, and nothing used to pass one."""
        assert self.sampler(fixed=fixed).seed == 0
        assert self.sampler(DEFAULT_SEED, fixed=fixed).seed == 0


class TestTheOrderOfFixedSizeBatches:
    def test_another_seed_reads_the_data_in_another_order(self, order):
        assert order(1) != order(2)
        assert order(1) != order(DEFAULT_SEED)

    def test_one_seed_repeats(self, order):
        assert order(7) == order(7)


def test_the_default_sampler_seed_is_the_old_one():
    assert DEFAULT_SEED == 1368
    assert sampler_seed(DEFAULT_SEED) == 0
    assert sampler_seed(5) == 5


class TestMainPassesTheSeedOn:
    """`main` is undecorated here, since Hydra would read the command line."""

    @pytest.mark.parametrize("conf, want", [({"seed": 5}, 5), ({}, DEFAULT_SEED)])
    def test_to_setup_seed(self, monkeypatch, conf, want):
        seen = []

        def record(seed):
            seen.append(seed)
            raise Reached

        monkeypatch.setattr(train, "setup_seed", record)
        cfg = omegaconf.OmegaConf.create(conf)
        omegaconf.OmegaConf.set_struct(cfg, True)  # as Hydra hands it over
        with pytest.raises(Reached):
            train.main.__wrapped__(cfg)
        assert seen == [want]

    def test_to_the_loaders(self, monkeypatch):
        """Everything between the two calls is stubbed out."""
        seen = []

        def record(data, *args, **kwargs):
            seen.append((args, kwargs))
            raise Reached

        class Lang:
            num_nn_output = 3

            def __init__(self, *args, **kwargs):
                pass

        def build(*args, **kwargs):
            return torch.nn.Linear(1, 1)

        monkeypatch.setattr(train, "setup_seed", lambda seed: None)
        monkeypatch.setattr(
            train, "resolve_device", lambda *a, **k: torch.device("cpu")
        )
        monkeypatch.setattr(train.dist, "init_process_group", lambda **k: None)
        monkeypatch.setattr(train, "Lang", Lang)
        monkeypatch.setattr(train, "dynamic_import", lambda *a: build)
        monkeypatch.setattr(train, "resolve_input_width", lambda *a, **k: None)
        monkeypatch.setattr(train, "get_dl", record)
        part = {"module": "m", "name": "n", "kwargs": {}}
        conf = {"data": {"lang": "l"}, "loss": part, "model": part, "opts": []}
        with pytest.raises(Reached):
            train.main.__wrapped__(omegaconf.OmegaConf.create({**conf, "seed": 5}))
        assert seen == [((5,), {})]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.parents[1].as_posix()[-20:])
def test_every_recipe_declares_the_default(path):
    """Hydra refuses `seed=2` for a key the configuration does not hold."""
    assert yaml.safe_load(path.read_text())["seed"] == DEFAULT_SEED


def test_there_are_recipes_to_check():
    assert CONFIGS
