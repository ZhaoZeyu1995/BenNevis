"""
Blocking the tokens that MMI training never penalises.

Tier 2.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")
k2 = pytest.importorskip("k2")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from BenNevis.core.lang import Lang  # noqa: E402
from BenNevis.core.losses import untrained_tokens  # noqa: E402
from BenNevis.core.trainer import BLOCKED_LOG_PROB  # noqa: E402
from BenNevis.lm.phone import build_phone_lm_text, expected_counts  # noqa: E402
from BenNevis.run.predict import blocked_tokens  # noqa: E402

PHONE_IDS = {"<eps>": 0, "a": 1, "b": 2, "c": 3}

pytestmark = pytest.mark.k2

PRONS = {"A": [("a",)], "B": [("b",)], "C": [("c",)]}
MMI = OmegaConf.create({"loss": {"kwargs": {"den_lm": "data/elsewhere/lm.txt"}}})


def write_lm(lang_dir, text):
    counts = expected_counts(text, PRONS, 3, 0.0, "SIL", "A")
    path = lang_dir / "k2/phone_lm.txt"
    path.write_text(build_phone_lm_text(counts, PHONE_IDS))
    return str(path)


@pytest.mark.parametrize(
    "text, expected",
    [
        ([["A", "B"], ["B"]], [3]),
        ([["B", "B"]], [1, 3]),
        ([["A", "B"], ["C"]], []),
    ],
)
def test_only_the_phones_missing_from_the_text_are_untrained(lang_dir, text, expected):
    lm = write_lm(lang_dir, text)
    lang = Lang(str(lang_dir), load_topo=True)
    got = untrained_tokens(lang.topo, lm, lang.num_nn_output)
    assert got.tolist() == expected


def test_an_mmi_checkpoint_uses_this_directorys_phone_lm(lang_dir):
    write_lm(lang_dir, [["A", "B"]])
    assert blocked_tokens(MMI, str(lang_dir)).tolist() == [3]


def test_an_mmi_checkpoint_without_a_phone_lm_is_refused(lang_dir):
    with pytest.raises(FileNotFoundError, match="phone_lm.txt"):
        blocked_tokens(MMI, str(lang_dir))


@pytest.mark.parametrize(
    "conf", [{}, {"loss": {"kwargs": {"use_den": False}}}, {"loss": {"kwargs": None}}]
)
def test_any_other_checkpoint_blocks_nothing(lang_dir, conf):
    write_lm(lang_dir, [["A", "B"]])
    assert blocked_tokens(OmegaConf.create(conf), str(lang_dir)) is None


def test_prediction_writes_blocked_tokens_as_improbable(trainer_factory, make_batch):
    trainer = trainer_factory()
    batch = {**make_batch(), "names": [], "spks": [], "texts": []}
    free = trainer._predict_batch(batch)["log_probs"]
    trainer.blocked_tokens = torch.tensor([1])
    got = trainer._predict_batch(batch)["log_probs"]
    assert (got[..., 1] == BLOCKED_LOG_PROB).all()
    rest = [i for i in range(free.shape[-1]) if i != 1]
    assert (got[..., rest] == free[..., rest]).all()
