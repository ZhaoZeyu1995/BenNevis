"""
The numerator graph is compiled once per transcript, not once per epoch.

**Measured, not guessed at.** `tools/profile/train_step_probe.py` on a
Tesla T4 puts `compile_training_graph` at **29.2ms of a 106.6ms training
step** at the recipe's own batch of two, and nearly batch-independent --
29.2, 29.6, 30.4, 33.4 and 37.4ms at batches 2, 4, 8, 16 and 32 -- so
about 28ms is fixed cost: seven k2 operations launching on a graph of a
few hundred arcs. mini-librispeech has 1,519 transcripts and the recipe
trains sixty epochs, so each was compiled sixty times.

That reading also corrects this project's account of a training step,
which was taken on the CPU, where the encoder is nearly everything. On
the T4 the encoder is **11%** of the step and the graph work about half
-- so the thing CLAUDE.md called rounding error is the largest single
line item on the device that trains.

**The exactness is what these tests are for.** A numerator graph decides
what the loss is, so a cache that returned a graph differing by one arc
would train a slightly different model and nothing would say so. Every
comparison here is arc-for-arc equality against the uncached
construction, never a tolerance.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")
k2 = pytest.importorskip("k2")

pytestmark = pytest.mark.k2

CPU = torch.device("cpu")

#: Batches chosen to contain the cases that would break an assembly:
#: a repeated word, a single-word utterance, one transcript twice in a
#: batch, and the same transcript appearing in a later batch.
BATCHES = [
    [[1, 2, 3], [2, 2]],
    [[3, 1], [1], [2, 3, 1]],
    [[2, 2], [1, 2, 3]],
    [[1], [1]],
]


def same(left, right):
    """Arc-for-arc and label-for-label equality of two FsaVecs."""
    if left.shape != right.shape:
        return False, f"shape {left.shape} != {right.shape}"
    if not torch.equal(left.arcs.values(), right.arcs.values()):
        return False, "arcs differ"
    for name in ("aux_labels",):
        a = getattr(left, name, None)
        b = getattr(right, name, None)
        if (a is None) != (b is None):
            return False, f"{name} present on one side only"
        if a is None:
            continue
        if isinstance(a, k2.RaggedTensor) or isinstance(b, k2.RaggedTensor):
            if str(a) != str(b):
                return False, f"{name} differs"
        elif not torch.equal(a, b):
            return False, f"{name} differs"
    return True, ""


class TestItIsExact:
    @pytest.mark.parametrize("words", BATCHES)
    def test_a_cached_batch_equals_a_built_one(self, lang, words):
        """
        The first call builds and the second reads the cache; both must
        equal the construction with no cache at all.
        """
        fresh = lang._build_training_graph(words, CPU)
        first = lang.compile_training_graph(words, CPU)
        second = lang.compile_training_graph(words, CPU)
        for label, graph in (("first", first), ("second", second)):
            ok, why = same(fresh, graph)
            assert ok, f"{label} call: {why}"

    def test_many_epochs_of_the_same_batches_stay_exact(self, lang):
        """
        Five passes over the same batches, which is what an epoch loop
        does -- a cache that decayed, was mutated by a consumer, or
        returned a stale device would show up here and not in one call.
        """
        expected = {
            index: lang._build_training_graph(words, CPU)
            for index, words in enumerate(BATCHES)
        }
        for _ in range(5):
            for index, words in enumerate(BATCHES):
                ok, why = same(expected[index], lang.compile_training_graph(words, CPU))
                assert ok, f"batch {index}: {why}"

    def test_the_loss_is_bit_identical_over_repeated_epochs(self, lang):
        """
        The property that actually matters: the number the trainer reads.
        """
        from BenNevis.core.losses import GraphLoss

        torch.manual_seed(0)
        log_probs = torch.randn(2, 20, lang.num_nn_output).log_softmax(-1)
        lens = torch.tensor([20, 18], dtype=torch.int32)
        words = [[1, 2, 3], [2, 2]]
        target_lens = torch.tensor([3, 2], dtype=torch.int32)

        loss = GraphLoss(lang, use_den=False, reduction="sum")
        values = [loss(log_probs, lens, words, target_lens).item() for _ in range(4)]
        assert len(set(values)) == 1, values


class TestItBuildsEachTranscriptOnce:
    def test_a_repeated_batch_builds_nothing_the_second_time(self, lang, monkeypatch):
        calls = []
        real = lang._build_training_graph

        def counting(word_ids_list, device):
            calls.append(list(word_ids_list))
            return real(word_ids_list, device)

        monkeypatch.setattr(lang, "_build_training_graph", counting)
        words = [[1, 2, 3], [2, 2]]
        for _ in range(5):
            lang.compile_training_graph(words, CPU)
        assert len(calls) == 1, f"built {len(calls)} times"

    def test_a_duplicate_inside_one_batch_is_built_once(self, lang, monkeypatch):
        """
        A batch can hold the same transcript twice -- yesno's grammar
        admits eight words -- and building it twice would cost exactly
        what the cache saves.
        """
        calls = []
        real = lang._build_training_graph
        monkeypatch.setattr(
            lang,
            "_build_training_graph",
            lambda w, d: (calls.append(list(w)), real(w, d))[1],
        )
        graph = lang.compile_training_graph([[1, 2], [1, 2], [3]], CPU)
        assert graph.shape[0] == 3
        assert len(calls) == 1
        assert calls[0] == [[1, 2], [3]], calls[0]

    def test_a_partly_cached_batch_builds_only_the_misses(self, lang, monkeypatch):
        lang.compile_training_graph([[1, 2]], CPU)
        calls = []
        real = lang._build_training_graph
        monkeypatch.setattr(
            lang,
            "_build_training_graph",
            lambda w, d: (calls.append(list(w)), real(w, d))[1],
        )
        lang.compile_training_graph([[1, 2], [3, 1]], CPU)
        assert calls == [[[3, 1]]], calls


class TestTheCacheIsBounded:
    def test_past_the_cap_it_still_returns_the_right_graph(self, lang, monkeypatch):
        """
        A transcript count is data, so the dictionary is capped -- and
        the cap must degrade to the old behaviour rather than to a wrong
        graph.
        """
        monkeypatch.setattr("BenNevis.core.lang.NUMERATOR_CACHE_LIMIT", 2)
        seen = []
        for words in ([[1]], [[2]], [[3]], [[1, 2]], [[2, 3]]):
            fresh = lang._build_training_graph(words, CPU)
            ok, why = same(fresh, lang.compile_training_graph(words, CPU))
            assert ok, f"{words}: {why}"
            seen.append(words)
        assert len(lang._numerator_cache) <= 2, len(lang._numerator_cache)

    def test_the_key_carries_the_device(self, lang):
        # A cached graph is on a device, and handing a CUDA step a CPU
        # graph would fail inside k2 rather than anywhere informative.
        lang.compile_training_graph([[1, 2]], CPU)
        key = next(iter(lang._numerator_cache))
        assert key[0] == str(CPU), key
        assert key[1] == (1, 2), key
