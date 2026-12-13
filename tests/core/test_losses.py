"""
Tests for GraphLoss, the k2 graph loss.

The central test is equivalence with `torch.nn.functional.ctc_loss`: under a
CTC topology and a one-to-one lexicon, the graph loss computes exactly the CTC
loss, so torch's own implementation is an independent oracle for both the
forward value and the gradients. That pins the numerator computation, the
dense FSA construction, the supervision segments and both reductions at once.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("k2")

from BenNevis.core.losses import GraphLoss  # noqa: E402

pytestmark = pytest.mark.k2

# Word sequences and their matching phone sequences under the fixture lexicon.
# [2, 2] is the interesting one: a repeated label, which CTC can only emit with
# a blank in between.
WORD_IDS = [[1, 2, 3], [2, 2], [3, 1, 2, 1]]


def make_inputs(seed=0, batch=3, frames=20, tokens=4):
    """Normalised log probabilities and their lengths."""
    torch.manual_seed(seed)
    log_probs = torch.randn(batch, frames, tokens).log_softmax(-1)
    lens = torch.tensor([frames, frames - 2, frames - 5][:batch], dtype=torch.int32)
    return log_probs, lens


def torch_ctc(log_probs, lens, targets, target_lens, reduction):
    """The same loss via torch, which expects (T, B, C) and a flat target."""
    flat = torch.tensor([p for t in targets for p in t], dtype=torch.int32)
    return torch.nn.functional.ctc_loss(
        log_probs.transpose(0, 1),
        flat,
        lens,
        target_lens,
        blank=0,
        reduction=reduction,
    )


@pytest.fixture
def batch(lang):
    """A batch plus the phone targets implied by its word ids."""
    log_probs, lens = make_inputs()
    targets = [lang.wids2pids([w])[0] for w in WORD_IDS]
    target_lens = torch.tensor([len(t) for t in targets], dtype=torch.int32)
    return log_probs, lens, targets, target_lens


class TestAgainstTorchCTC:
    """Under a CTC topology the graph loss must equal torch's CTC loss."""

    @pytest.mark.parametrize("reduction", ["sum", "mean"])
    def test_forward_matches(self, lang, batch, reduction):
        log_probs, lens, targets, target_lens = batch

        got = GraphLoss(lang, use_den=False, reduction=reduction)(
            log_probs, lens, WORD_IDS, target_lens
        )
        want = torch_ctc(log_probs, lens, targets, target_lens, reduction)

        assert got.item() == pytest.approx(want.item(), rel=1e-5, abs=1e-5)

    def test_per_utterance_losses_match(self, lang, batch):
        """reduction='none' must give the same per-utterance values."""
        log_probs, lens, targets, target_lens = batch

        got = GraphLoss(lang, use_den=False, reduction="none")(
            log_probs, lens, WORD_IDS, target_lens
        )
        want = torch_ctc(log_probs, lens, targets, target_lens, "none")

        assert got.shape == (len(WORD_IDS),)
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-5)

    def test_gradients_match_with_respect_to_the_logits(self, lang):
        """
        Agreement on the backward pass, which is what training depends on.

        The comparison must be made with respect to the logits, with the
        log_softmax inside the graph, because the two libraries define their
        gradients differently with respect to log probabilities:

        - k2 returns the true d(loss)/d(log_probs), which is -gamma and sums
          to -1 over each frame.
        - torch's ctc_loss backward returns (p - gamma), the gradient with
          respect to the pre-softmax logits, which sums to 0 over each frame.
          Verified against a finite difference of torch's own forward pass:
          the finite difference sums to -1, torch's analytic gradient to 0.

        Both are then invariant under the log_softmax Jacobian, because
        (I - p 1^T)^T applied to either gives (p - gamma). So the two agree
        exactly where it matters and differ only if compared one step too
        early. Comparing raw log-prob gradients would fail for a reason that
        has nothing to do with correctness.
        """
        torch.manual_seed(0)
        logits = torch.randn(3, 20, 4)
        lens = torch.tensor([20, 18, 15], dtype=torch.int32)
        targets = [lang.wids2pids([w])[0] for w in WORD_IDS]
        target_lens = torch.tensor([len(t) for t in targets], dtype=torch.int32)

        a = logits.clone().requires_grad_(True)
        GraphLoss(lang, use_den=False, reduction="sum")(
            a.log_softmax(-1), lens, WORD_IDS, target_lens
        ).backward()

        b = logits.clone().requires_grad_(True)
        torch_ctc(b.log_softmax(-1), lens, targets, target_lens, "sum").backward()

        assert a.grad is not None and b.grad is not None
        assert torch.allclose(a.grad, b.grad, rtol=1e-4, atol=1e-4)

    def test_log_prob_gradient_is_the_occupancy(self, lang, batch):
        """
        k2's gradient with respect to log probabilities is -gamma, so it sums
        to -1 per frame: every frame is occupied by exactly one state. Pinning
        this records which of the two conventions BenNevis actually receives.
        """
        log_probs, lens, _, target_lens = batch
        x = log_probs.clone().requires_grad_(True)

        GraphLoss(lang, use_den=False, reduction="sum")(
            x, lens, WORD_IDS, target_lens
        ).backward()

        for i, length in enumerate(lens.tolist()):
            sums = x.grad[i, :length].sum(-1)
            assert torch.allclose(sums, torch.full_like(sums, -1.0), atol=1e-4)

    @pytest.mark.parametrize("seed", [0, 1, 2, 7])
    def test_holds_across_inputs(self, lang, seed):
        """Not a fluke of one random draw."""
        log_probs, lens = make_inputs(seed=seed)
        targets = [lang.wids2pids([w])[0] for w in WORD_IDS]
        target_lens = torch.tensor([len(t) for t in targets], dtype=torch.int32)

        got = GraphLoss(lang, use_den=False, reduction="sum")(
            log_probs, lens, WORD_IDS, target_lens
        )
        want = torch_ctc(log_probs, lens, targets, target_lens, "sum")

        assert got.item() == pytest.approx(want.item(), rel=1e-5, abs=1e-5)


class TestDenominator:
    """Behaviour of the denominator graph."""

    def test_denominator_of_normalised_outputs_is_about_zero(self, lang, batch):
        """
        The CTC topology accepts any token sequence, so with log-softmaxed
        inputs the total probability over the denominator is 1 and its loss is
        0. The full loss should therefore still match CTC.
        """
        log_probs, lens, targets, target_lens = batch

        with_den = GraphLoss(lang, use_den=True, reduction="sum")(
            log_probs, lens, WORD_IDS, target_lens
        )
        want = torch_ctc(log_probs, lens, targets, target_lens, "sum")

        assert with_den.item() == pytest.approx(want.item(), abs=1e-3)

    def test_den_grad_without_den_changes_gradients_not_the_value(self, lang, batch):
        """
        use_den=False with use_den_grad=True subtracts the denominator from the
        reported loss under no_grad, so the value shifts but the gradient is
        the numerator's alone.
        """
        log_probs, lens, _, target_lens = batch

        a = log_probs.clone().requires_grad_(True)
        GraphLoss(lang, use_den=False, use_den_grad=False, reduction="sum")(
            a, lens, WORD_IDS, target_lens
        ).backward()

        b = log_probs.clone().requires_grad_(True)
        GraphLoss(lang, use_den=False, use_den_grad=True, reduction="sum")(
            b, lens, WORD_IDS, target_lens
        ).backward()

        assert torch.allclose(a.grad, b.grad, rtol=1e-5, atol=1e-6)


class TestConfiguration:
    """Guard rails on how GraphLoss is constructed and called."""

    def test_rejects_an_unknown_reduction(self, lang):
        with pytest.raises(AssertionError):
            GraphLoss(lang, reduction="average")

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_accepts_the_documented_reductions(self, lang, reduction):
        assert GraphLoss(lang, reduction=reduction).reduction == reduction

    def test_numerator_graph_does_not_require_grad(self, lang):
        """A training graph carrying gradients would be a serious bug."""
        graph = GraphLoss(lang).get_num_graph(WORD_IDS, torch.device("cpu"))
        assert graph.requires_grad is False

    def test_denominator_graph_has_one_copy_per_utterance(self, lang):
        graph = GraphLoss(lang).get_den_graph(5, torch.device("cpu"))
        assert graph.shape[0] == 5
        assert graph.requires_grad is False

    def test_dense_fsa_respects_the_given_lengths(self, lang, batch):
        """
        Padding must be excluded: the dense FSA has one state per frame plus a
        final state for each utterance.
        """
        log_probs, lens, _, _ = batch

        dense = GraphLoss(lang).get_dense_fsa(log_probs, lens)

        assert dense.dim0() == log_probs.shape[0]
        assert dense.duration.tolist() == lens.tolist()


class TestTopologyEquivalence:
    """
    The project's own CTC generator against k2's built-in ctc_topo.

    This is the oracle the declarative topology rewrite will have to satisfy:
    any new implementation must produce a topology that behaves identically.
    """

    def test_generated_ctc_topo_has_the_same_size(self, generated_ctc_topo, lang):
        assert generated_ctc_topo.num_arcs == lang.topo.num_arcs

    def test_generated_ctc_topo_gives_the_same_loss(
        self, lang, generated_ctc_topo, batch
    ):
        log_probs, lens, _, target_lens = batch

        from_builtin = GraphLoss(lang, use_den=False, reduction="sum")(
            log_probs, lens, WORD_IDS, target_lens
        ).item()
        lang.topo = generated_ctc_topo
        from_generator = GraphLoss(lang, use_den=False, reduction="sum")(
            log_probs, lens, WORD_IDS, target_lens
        ).item()

        assert from_generator == pytest.approx(from_builtin, rel=1e-6, abs=1e-6)

    def test_generated_ctc_topo_also_matches_torch_ctc(
        self, lang, generated_ctc_topo, batch
    ):
        """The generator, not just k2's builtin, implements real CTC."""
        log_probs, lens, targets, target_lens = batch
        lang.topo = generated_ctc_topo

        got = GraphLoss(lang, use_den=False, reduction="sum")(
            log_probs, lens, WORD_IDS, target_lens
        )
        want = torch_ctc(log_probs, lens, targets, target_lens, "sum")

        assert got.item() == pytest.approx(want.item(), rel=1e-5, abs=1e-5)


class TestCrossDeviceGraphLoss:
    """
    An MPS forward pass with the graph loss on the CPU.

    k2 has no MPS backend and MPS cannot represent the float64 scores
    `use_double_scores=True` requires, so this is the only shape in which MPS
    training can work. These tests pin that it does, and that it agrees with
    computing everything on the CPU.
    """

    @pytest.fixture(autouse=True)
    def _needs_mps(self):
        if not torch.backends.mps.is_available():
            pytest.skip("no MPS device here")

    def test_the_loss_matches_the_all_cpu_result(self, lang, batch):
        log_probs, lens, _, target_lens = batch

        on_cpu = GraphLoss(lang, use_den=False, reduction="sum")(
            log_probs, lens, WORD_IDS, target_lens
        )
        from_mps = GraphLoss(lang, use_den=False, reduction="sum")(
            log_probs.detach().to("mps").requires_grad_(True),
            lens.to("mps"),
            WORD_IDS,
            target_lens.to("mps"),
        )

        # float32 throughout, and the log probabilities make one device hop,
        # so this is float32 agreement rather than bit-exactness.
        assert from_mps.item() == pytest.approx(on_cpu.item(), rel=1e-5, abs=1e-5)

    def test_the_gradient_reaches_the_mps_tensor(self, lang, batch):
        """
        Cross-device autograd is what makes the arrangement usable: the loss
        is computed on the CPU but must still differentiate back to the MPS
        parameters.
        """
        log_probs, lens, _, target_lens = batch
        mps_log_probs = log_probs.detach().to("mps").requires_grad_(True)

        loss = GraphLoss(lang, use_den=False, reduction="sum")(
            mps_log_probs, lens.to("mps"), WORD_IDS, target_lens.to("mps")
        )
        loss.backward()

        assert mps_log_probs.grad is not None
        assert mps_log_probs.grad.device.type == "mps"
        assert torch.isfinite(mps_log_probs.grad).all()
        assert mps_log_probs.grad.abs().sum() > 0

    def test_the_gradient_matches_the_all_cpu_gradient(self, lang, batch):
        log_probs, lens, _, target_lens = batch

        cpu_input = log_probs.detach().clone().requires_grad_(True)
        GraphLoss(lang, use_den=False, reduction="sum")(
            cpu_input, lens, WORD_IDS, target_lens
        ).backward()

        mps_input = log_probs.detach().to("mps").requires_grad_(True)
        GraphLoss(lang, use_den=False, reduction="sum")(
            mps_input, lens.to("mps"), WORD_IDS, target_lens.to("mps")
        ).backward()

        assert torch.allclose(
            mps_input.grad.cpu(), cpu_input.grad, rtol=1e-5, atol=1e-5
        )


class TestTheDenominatorGraphIsCached:
    """
    The denominator graph is the same object every batch, and reusing it
    changes no number.

    The topology never changes during a training run, so neither does the
    denominator graph for a given batch size -- and it was being rebuilt
    on every batch of every epoch. Measured on the `ctc` topology over
    mini-librispeech's 364 phones, 366 states and **133,590 arcs**:
    `k2.arc_sort` 1.78ms and `k2.create_fsa_vec` of three copies 2.85ms,
    so 4.3ms a batch, 3.9 seconds an epoch, some four minutes over the
    recipe's sixty epochs, for 53,640 rebuilds of one object.

    **The tests that matter are the exactness ones**, because a cache is
    only worth having if it cannot move a WER: the loss and its gradient
    are compared against a `GraphLoss` whose cache is disabled, and
    required to agree **bit for bit** rather than approximately. A
    tolerance here would hide precisely the kind of difference that would
    show up as a worse model three hours later.
    """

    @staticmethod
    def uncached(lang):
        """
        A loss that rebuilds the graph every call, as the code did.

        Written as a cap of zero rather than by reimplementing the
        build, so the comparison is between two paths through the
        shipped function and not against a second implementation of it.
        """
        loss = GraphLoss(lang, use_den=True, reduction="sum")
        loss._den_cache = _ZeroCache()
        # The sorted topology too, so `arc_sort` runs per call as well
        # and the comparison covers both halves of the old rebuild.
        loss._sorted_topo = _ZeroCache()
        return loss

    def test_the_same_batch_size_gets_the_same_object(self, lang):
        loss = GraphLoss(lang, use_den=True, reduction="sum")
        first = loss.get_den_graph(3, torch.device("cpu"))
        second = loss.get_den_graph(3, torch.device("cpu"))
        assert first is second

    def test_a_different_batch_size_gets_a_different_one(self, lang):
        loss = GraphLoss(lang, use_den=True, reduction="sum")
        assert loss.get_den_graph(2, torch.device("cpu")).shape[0] == 2
        assert loss.get_den_graph(3, torch.device("cpu")).shape[0] == 3

    def test_it_builds_the_graph_once_for_many_batches(self, lang, monkeypatch):
        """
        Counted rather than timed, which is this project's rule for a
        speed claim: ten batches of one size must build one graph.
        """
        import k2

        calls = []
        real = k2.create_fsa_vec
        monkeypatch.setattr(
            k2, "create_fsa_vec", lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        )
        loss = GraphLoss(lang, use_den=True, reduction="sum")
        for _ in range(10):
            loss.get_den_graph(2, torch.device("cpu"))
        assert len(calls) == 1, f"built the graph {len(calls)} times"

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_the_loss_is_bit_identical_to_rebuilding_it(self, lang, reduction):
        log_probs, lens = make_inputs()
        targets = WORD_IDS
        target_lens = torch.tensor([len(t) for t in targets], dtype=torch.int32)

        cached = GraphLoss(lang, use_den=True, reduction=reduction)
        fresh = self.uncached(lang)
        fresh.reduction = reduction

        # Twice through each, so a cache that went stale after its first
        # use would be caught as well as one that was wrong at once.
        for _ in range(2):
            a = cached(log_probs, lens, targets, target_lens)
            b = fresh(log_probs, lens, targets, target_lens)
            assert a.item() == b.item(), f"{a.item()!r} != {b.item()!r}"

    def test_the_gradient_is_bit_identical_to_rebuilding_it(self, lang):
        targets = WORD_IDS
        target_lens = torch.tensor([len(t) for t in targets], dtype=torch.int32)

        grads = []
        for loss_func in (
            GraphLoss(lang, use_den=True, reduction="sum"),
            self.uncached(lang),
        ):
            log_probs, lens = make_inputs()
            log_probs.requires_grad_(True)
            # Twice, accumulating, so the second call reads a cache the
            # first call populated and a backward has already run over.
            for _ in range(2):
                loss_func(log_probs, lens, targets, target_lens).backward()
            grads.append(log_probs.grad.clone())
        assert torch.equal(grads[0], grads[1])

    def test_a_varying_batch_size_is_still_exact(self, lang):
        """
        The real sampler's batches are not all one size, so the cache is
        read with several keys in turn -- which is also the case where
        keying it wrongly would return a graph of the wrong length.
        """
        cached = GraphLoss(lang, use_den=True, reduction="sum")
        fresh = self.uncached(lang)
        for batch in (3, 2, 3, 1, 2, 1, 3):
            log_probs, lens = make_inputs(batch=batch)
            targets = WORD_IDS[:batch]
            target_lens = torch.tensor([len(t) for t in targets], dtype=torch.int32)
            a = cached(log_probs, lens, targets, target_lens)
            b = fresh(log_probs, lens, targets, target_lens)
            assert a.item() == b.item(), f"batch {batch}: {a.item()} != {b.item()}"

    def test_the_cache_is_bounded(self, lang):
        """
        A batch size is data, so an unbounded dictionary here is a leak
        with a cache's name on it -- at roughly 2MB an FsaVec copy on
        the real topology.
        """
        from BenNevis.core.losses import DEN_CACHE_LIMIT

        loss = GraphLoss(lang, use_den=True, reduction="sum")
        for batch in range(1, DEN_CACHE_LIMIT + 4):
            graph = loss.get_den_graph(batch, torch.device("cpu"))
            # Correct whether or not it was cached, which is the point of
            # falling back to building rather than evicting.
            assert graph.shape[0] == batch
        assert len(loss._den_cache) <= DEN_CACHE_LIMIT


class _ZeroCache(dict):
    """A dict that refuses to remember, so the build path is forced."""

    def __setitem__(self, key, value):  # pragma: no cover - trivial
        return

    def __len__(self):
        # Zero, so `get_den_graph`'s cap check cannot admit an entry.
        return 0
