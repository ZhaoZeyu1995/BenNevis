"""
A context-dependent language directory, through the loss and the decode.

If every token scores what the plain token it refines scores, nothing may
change: not the numerator, the denominator, or the best path.

Tier 2.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2027
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
k2 = pytest.importorskip("k2")

from BenNevis.core.lang import Lang  # noqa: E402
from BenNevis.core.losses import GraphLoss  # noqa: E402
from BenNevis.decode.pipeline import build_graph  # noqa: E402
from BenNevis.decode.viterbi import SearchGraph, ViterbiDecoder  # noqa: E402
from BenNevis.lm.__main__ import main as lm_main  # noqa: E402
from BenNevis.lm.prepare import prepare_lang  # noqa: E402
from BenNevis.run.prepare_topo import main as prepare_topo  # noqa: E402

pytestmark = pytest.mark.k2

LEXICON = """\
!SIL SIL
<UNK> SPN
CAT K AE1 T
CATS K AE1 T S
TACK T AE1 K
SAT S AE1 T
"""

ARPA = """\\data\\
ngram 1=7
ngram 2=2

\\1-grams:
-99 <s> -0.3
-0.9 </s>
-0.7 CAT -0.2
-0.8 CATS
-0.9 TACK -0.1
-0.9 SAT
-2.0 <UNK>

\\2-grams:
-0.4 <s> CAT
-0.5 TACK SAT

\\end\\
"""

TEXT = ["CAT SAT", "TACK CATS", "SAT TACK CAT", "CATS SAT CAT"]
SETTINGS = ["--sil-prob", "0.5", "--position-dependent-phones", "true"]


@pytest.fixture(scope="module", params=["false", "true"])
def built(tmp_path_factory, request):
    """
    The same corpus prepared without a context and with one, whose units keep
    the phone's position in the word or not.
    """
    root = tmp_path_factory.mktemp("cd")
    source = root / "dict"
    source.mkdir()
    (source / "lexicon.txt").write_text(LEXICON)
    (source / "silence_phones.txt").write_text("SIL\nSPN\n")
    (source / "nonsilence_phones.txt").write_text("K\nAE1\nT\nS\n")
    (source / "optional_silence.txt").write_text("SIL\n")
    (root / "text").write_text("".join(f"u{i} {t}\n" for i, t in enumerate(TEXT)))
    (root / "lm.arpa").write_text(ARPA)
    prepare_lang(
        source,
        "<UNK>",
        root / "lang",
        position_dependent_phones=True,
        sil_prob=0.5,
        compile_fsts="false",
    )
    dirs = []
    for name, extra in (
        ("plain", []),
        (
            "context",
            ["--context-text", str(root / "text"), "--context-position", request.param],
        ),
    ):
        out = root / name
        args = ["--topo", "mmictc", "--lexicon", str(source / "lexicon.txt")]
        args += [*SETTINGS, "--compile-fsts", "false", "--context-min-count", "1"]
        assert prepare_topo([*args, *extra, str(root / "lang"), str(out)]) == 0
        dirs.append(out)
    return root, dirs[0], dirs[1]


def tokens_of(lang_dir: Path):
    lines = (lang_dir / "k2" / "tokens.txt").read_text().splitlines()
    return [line.split()[0] for line in lines]


def plain_of(token):
    """The phone and position in it that a token of either kind stands for."""
    if token == "<blk>":
        return token
    name, position = token.rsplit("_", 1)
    name = name.split("/")[-1]
    for suffix in ("_B", "_I", "_E", "_S"):
        name = name[: -len(suffix)] if name.endswith(suffix) else name
    return f"{name}_{position}"


def scores(built, frames=14, batch=3, seed=0):
    """Random scores a plain phone, laid out for both directories."""
    _root, *dirs = built
    names = sorted({plain_of(token) for token in tokens_of(dirs[0])})
    torch.manual_seed(seed)
    base = 2 * torch.randn(batch, frames, len(names))
    return [
        base[..., [names.index(plain_of(token)) for token in tokens_of(d)]]
        for d in dirs
    ]


def test_there_are_biphones(built):
    tokens = tokens_of(built[2])
    wanted = [{"K/AE1_0", "S/AE1_1"}, {"K/AE1_I_0", "S/AE1_I_1"}]
    assert [names <= set(tokens) for names in wanted].count(True) == 1
    assert Lang(str(built[2])).num_nn_output == len(tokens)


def test_the_loss_is_unchanged(built, monkeypatch, capsys):
    root, *dirs = built
    lens = torch.tensor([14, 13, 12], dtype=torch.int32)
    found = []
    for lang_dir, log_probs in zip(dirs, scores(built)):
        args = ["phone-lm", *SETTINGS, str(root / "text")]
        args += [str(root / "dict/lexicon.txt"), str(lang_dir / "k2/phones.txt")]
        assert lm_main(args) == 0
        lm = lang_dir / "k2" / "phone_lm.txt"
        lm.write_text(capsys.readouterr().out)
        lang = Lang(str(lang_dir), load_topo=True, load_lexicon=True)
        words = [[lang.word2idx[w] for w in text.split()] for text in TEXT[:3]]
        loss = GraphLoss(lang, reduction="none", output_beam=100.0, den_lm=str(lm))
        value = loss(log_probs, lens, words)
        assert torch.isfinite(value).all()
        found.append(value)
    assert torch.allclose(*found, atol=1e-4)


def test_the_decode_is_unchanged(built):
    root, *dirs = built
    decoders = []
    for lang_dir in dirs:
        graph = build_graph(
            lang_dir,
            root / "dict/lexicon.txt",
            root / "lm.arpa",
            "mmictc",
            sil_prob=0.5,
            position_dependent_phones=True,
            determinise_lg=True,
        )
        assert int(graph.labels.max()) < len(tokens_of(lang_dir))
        search = SearchGraph.from_fsa(graph)
        decoders.append(ViterbiDecoder(search, beam=1e6, max_active=10**6))
    answers = set()
    for seed in range(12):
        plain, dependent = (
            (decoder.decode(log_probs[0]), decoder.best_cost)
            for decoder, log_probs in zip(decoders, scores(built, seed=seed))
        )
        assert dependent[1] == pytest.approx(plain[1], abs=1e-3)
        assert list(dependent[0]) == list(plain[0])
        answers.add(tuple(plain[0]))
    assert len(answers) > 3
