"""
The code in this file implements loss functions for the model training.
The GraphLoss class is used to compute the graph loss in k2, which is inspired by icefall's implementation.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2024
"""

import logging
from pathlib import Path
from typing import List, Optional

import k2
import torch

from BenNevis.core.denominator import DenominatorGraph, total_score
from BenNevis.core.lang import Lang
from BenNevis.utils.platform import graph_loss_device

#: How many distinct `(batch_size, device)` denominator graphs to keep.
#: Eight covers every batch size mini-librispeech's dynamic sampler
#: produces at `max_sum_dur: 30.0` with room over; see `get_den_graph`
#: for why it is a cap rather than an unbounded dictionary.
DEN_CACHE_LIMIT = 8


def compose_den_lm(topo: k2.Fsa, den_lm: str) -> k2.Fsa:
    """
    A topology composed with a phone n-gram, arc-sorted, on the CPU.

    Arguments
    ---------
    topo: k2.Fsa
        The topology, from `Lang`.
    den_lm: str
        The n-gram, as `python3 -m BenNevis.lm phone-lm` writes it.

    Returns
    -------
    k2.Fsa
        An acceptor over tokens, weighted by the n-gram.
    """
    text = Path(den_lm).read_text(encoding="utf-8")
    phone_lm = k2.Fsa.from_openfst(text, acceptor=True)
    graph = k2.compose(
        k2.arc_sort(topo).to("cpu"),
        k2.arc_sort(k2.add_epsilon_self_loops(phone_lm)),
        treat_epsilons_specially=False,
    )
    graph = k2.arc_sort(k2.connect(graph))
    if graph.num_arcs == 0:
        raise ValueError(f"{den_lm} and the topology share no path")
    # The phones are not read again, and would be copied for every arc of
    # every denominator lattice.
    del graph.aux_labels
    logging.info(
        f"Denominator: {graph.shape[0]} states and {graph.num_arcs} arcs, "
        f"with {den_lm}"
    )
    return graph


def untrained_tokens(topo: k2.Fsa, den_lm: str, num_tokens: int) -> torch.Tensor:
    """
    The tokens that MMI training with `den_lm` says nothing about.

    The n-gram holds only the phones of the training text. A token of any
    other phone is in neither the numerator nor the denominator, so
    probability put there is never penalised. The decoding graph does allow
    those tokens, so they have to be blocked before decoding.

    Arguments
    ---------
    topo: k2.Fsa
        The topology, from `Lang`.
    den_lm: str
        The n-gram the model was trained with.
    num_tokens: int
        The network's output size.

    Returns
    -------
    torch.Tensor
        Their indices, in ascending order.
    """
    labels = compose_den_lm(topo, den_lm).labels
    untrained = torch.ones(num_tokens, dtype=torch.bool)
    untrained[labels[labels >= 0].long()] = False
    return untrained.nonzero(as_tuple=True)[0]


class GraphLoss(torch.nn.Module):
    """
    Graph Loss computation in k2.

    Arguments
    ---------
    lang : Lang
        The Lang object used for graph compilation.
    use_den : bool
        Whether to consider the denominator graph in the loss computation, by default True.
    use_den_grad : bool
        Whether to use the denominator graph in the gradient computation, by default False.
        Note that this argument is only effective when `use_den` is False. That said, if `use_den` is True,
        the denominator graph will always be used in the gradient computation.
        On the contrary, if `use_den` is False and `use_den_grad` is True, the denominator graph will be used in the
        loss computation, but not in the gradient computation.
    output_beam : float
        Beam for k2.intersect_dense, by default 10.0. The denominator does not
        use it when `den_lm` is set: see `BenNevis.core.denominator`.
        You may refer to the official k2 documentation for more information.
    reduction : str
        Specifies the reduction to apply to the output:
        "none" | "mean" | "sum".
        * "none": no reduction will be applied.
        * "mean": the output losses will be divided by the target lengths and then the mean over the batch is taken.
        * "sum": sum the output losses over batches.
    den_lm : Optional[str]
        A phone n-gram to compose the denominator's topology with, as
        `python3 -m BenNevis.lm phone-lm` writes it, which makes the criterion
        MMI. None, the default, is the topology alone. It needs `use_den` or
        `use_den_grad`. The loss can then be negative: the n-gram's cost of the
        transcript is in the denominator and not in the numerator, which for a
        given transcript is a constant.

    """

    def __init__(
        self,
        lang: Lang,
        use_den: bool = True,
        use_den_grad: bool = False,
        output_beam: float = 10.0,
        reduction: str = "mean",
        den_lm: Optional[str] = None,
    ):
        super(GraphLoss, self).__init__()
        assert reduction in (
            "none",
            "mean",
            "sum",
        ), f"reduction must be 'none', 'mean' or 'sum', but got {reduction}"
        self.lang = lang
        self.use_den = use_den
        self.use_den_grad = use_den_grad
        self.output_beam = output_beam
        self.reduction = reduction
        if den_lm is not None and not (use_den or use_den_grad):
            raise ValueError("den_lm changes nothing without a denominator")
        self.den_lm = den_lm
        #: The denominator graph, per `(batch_size, device)`. See
        #: `get_den_graph`: the topology never changes, so neither does
        #: this, and it was being rebuilt once a batch.
        self._den_cache: dict = {}
        #: The arc-sorted topology, per device, which is the half of
        #: that rebuild not covered by the key above.
        self._sorted_topo: dict = {}
        #: The denominator with the phone n-gram, per device.
        self._exact_den: dict = {}

    def forward(
        self,
        log_probs: torch.Tensor,
        log_probs_lens: torch.Tensor,
        word_ids: List[List[int]],
        target_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute the Graph loss given the log probabilities of the output symbols.

        Arguments
        ---------
        log_probs : torch.Tensor
            The log probabilities of the output symbols, with shape `(batch_size, max_seq_len, num_symbols)`.
        log_probs_lens : torch.Tensor
            The length of the log probabilities, with shape `(batch_size,)`.
        word_ids : List[List[int]]
            The word IDs of the target sequences.
        target_lengths : Optional[torch.Tensor]
            The length of the target (phone-level) sequences. If `reduction` is `mean`, this argument is required.

        Returns
        -------
        loss : torch.Tensor
            The graph loss.
            If `reduction` is `none`, the shape is `(batch_size,)`.
            If `reduction` is `mean` or `sum`, the shape is `()`.
        """
        # k2 supports the CPU and CUDA only, and the double-precision scores
        # the loss relies on cannot be represented on MPS, so an MPS forward
        # pass has its loss computed on the CPU. Cross-device autograd makes
        # this correct: the gradient flows back to the MPS parameters. It is
        # not free -- every step copies the log probabilities across devices
        # and synchronises -- which is why `resolve_device` warns about it.
        device = graph_loss_device(log_probs.device)
        if log_probs.device != device:
            log_probs = log_probs.to(device)
            log_probs_lens = log_probs_lens.to(device)
            if target_lengths is not None:
                target_lengths = target_lengths.to(device)
        num_graph = self.get_num_graph(word_ids, device)
        dense_fsa = self.get_dense_fsa(log_probs, log_probs_lens)
        num = self.compute(num_graph, dense_fsa, target_lengths)
        if not self.use_den:
            if self.use_den_grad:
                with torch.no_grad():
                    den = self.compute_den(
                        log_probs, log_probs_lens, dense_fsa, target_lengths
                    )
                return num - den
            else:
                return num
        else:
            den = self.compute_den(log_probs, log_probs_lens, dense_fsa, target_lengths)
            return num - den

    def compute_den(
        self,
        log_probs: torch.Tensor,
        log_probs_lens: torch.Tensor,
        dense_fsa_vec: k2.DenseFsaVec,
        target_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        The denominator's loss: exact with a phone n-gram, k2's without.

        Arguments
        ---------
        log_probs : torch.Tensor
            As `forward` takes them, on the device the loss is computed on.
        log_probs_lens : torch.Tensor
            Likewise.
        dense_fsa_vec : k2.DenseFsaVec
            The same probabilities, for k2.
        target_lengths : Optional[torch.Tensor]
            Required if `reduction` is `mean`.

        Returns
        -------
        torch.Tensor
            Reduced as `reduction` says.
        """
        device = log_probs.device
        if self.den_lm is None:
            graph = self.get_den_graph(log_probs.size(0), device)
            return self.compute(graph, dense_fsa_vec, target_lengths)
        exact = self._exact_den.get(str(device))
        if exact is None:
            graph = compose_den_lm(self.lang.topo, self.den_lm)
            exact = DenominatorGraph(
                graph.arcs.values()[:, :3], graph.scores, graph.shape[0]
            ).to(device)
            self._exact_den[str(device)] = exact
        return self._reduce(
            -total_score(log_probs, log_probs_lens, exact), target_lengths
        )

    def compute(
        self,
        graph: k2.Fsa,
        dense_fsa_vec: k2.DenseFsaVec,
        target_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute the Graph loss given a decoding graph and a dense fsa vector.

        Arguments
        ---------
        graph : k2.Fsa
            The graph used for training, which is usually derived from Lang.compile_training_graph().
            For more information, please refer to BenNevis.core.lang.Lang.compile_training_graph.
        dense_fsa_vec : k2.DenseFsaVec
            The dense fsa that denotes the output posterior probabilities.
        target_lengths : Optional[torch.Tensor]
            The length of the target (phone-level) sequences. If `reduction` is `mean`, this argument is required.

        Returns
        -------
        loss : torch.Tensor
            The graph loss of the numerator or the denominator.
            If `reduction` is `none`, the shape is `(batch_size,)`.
            If `reduction` is `mean` or `sum`, the shape is `()`.
        """

        lattice = k2.intersect_dense(graph, dense_fsa_vec, self.output_beam)
        tot_scores = lattice.get_tot_scores(log_semiring=True, use_double_scores=True)
        return self._reduce(-1 * tot_scores, target_lengths)

    def _reduce(
        self, loss: torch.Tensor, target_lengths: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Reduce a loss per utterance as `reduction` says, in float32."""
        loss = loss.to(torch.float32)

        if self.reduction == "none":
            return loss
        elif self.reduction == "sum":
            return loss.sum()
        else:
            assert self.reduction == "mean"
            loss /= target_lengths
            return loss.mean()

    def get_num_graph(
        self,
        word_ids: List[List[int]],
        device: torch.device,
    ) -> k2.Fsa:
        """
        Get the numerator graph for the loss computation.

        Arguments
        ---------
        word_ids: List[List[int]]
            The word IDs of the target sequences.
        device: torch.device
            The device to put the training graph on.
            Usually it is the same device as neural network outputs.

        Returns
        -------
        decoding_graph: k2.Fsa
            The numerator graph for the loss computation.
        """
        decoding_graph = self.lang.compile_training_graph(word_ids, device)

        assert decoding_graph.requires_grad is False
        return decoding_graph

    def get_dense_fsa(
        self,
        log_probs: torch.Tensor,
        log_probs_lens: torch.Tensor,
    ) -> k2.DenseFsaVec:
        """
        Get the dense fsa vector for the loss computation.

        Arguments
        ---------
        log_probs : torch.Tensor
            The log probabilities of the output symbols, with shape `(batch_size, max_seq_len, num_symbols)`.
        log_probs_lens : torch.Tensor
            The length of the log probabilities, with shape `(batch_size,)`.

        Returns
        -------
        dense_fsa_vec: k2.DenseFsaVec
            The dense fsa vector for the loss computation.
        """

        batch_size = log_probs.shape[0]
        # The lengths are read on the CPU: k2 requires the supervision
        # segments there, and building a CPU tensor from elements of an
        # accelerator tensor would otherwise force a device transfer per item.
        lens = log_probs_lens.tolist()
        supervision_segments = torch.tensor(
            [[i, 0, lens[i]] for i in range(batch_size)],
            device="cpu",
            dtype=torch.int32,
        )
        dense_fsa_vec = k2.DenseFsaVec(
            log_probs=log_probs,
            supervision_segments=supervision_segments,
        )
        return dense_fsa_vec

    def get_den_graph(
        self,
        batch_size: int,
        device: torch.device,
    ) -> k2.Fsa:
        """
        Get the denominator graph for the loss computation.

        Arguments
        ---------
        batch_size: int
            The size of the batch.
        device: torch.device
            The device to put the training graph on.
            Usually it is the same device as neural network outputs.

        Returns
        -------
        den_decoding_graph: k2.Fsa
            The denominator graph for the loss computation, arc-sorted.

        Notes
        -----
        **The topology FSA is not arc-sorted and `k2.intersect_dense`
        documents that its graphs must be.** `prepare_topo.sh` runs
        `fstarcsort --sort_type=olabel`, which sorts by *output* label and
        does not make a k2 FSA `ARC_SORTED` -- measured False for all eight
        topologies, before and after the spec rewrite. The numerator path
        is unaffected because `k2.compose` arc-sorts its first argument
        itself; this was the one site where the precondition was violated.

        On the CPU the denominator scores are identical either way, which
        is why it had not been biting, and the test alongside this asserts
        that so the baseline cannot move. **On CUDA it is still unchecked**
        -- an unsorted graph there is undefined rather than merely slow.
        """
        # **The topology does not change, so neither does this, and it
        # was being rebuilt on every batch of every epoch.** Measured on
        # the `ctc` topology over mini-librispeech's 364 phones, which is
        # 366 states and **133,590 arcs**: `k2.arc_sort` costs 1.78ms and
        # `k2.create_fsa_vec` of three copies 2.85ms, so a batch of three
        # paid 4.3ms for an object identical to the one it built last
        # time -- 3.9 seconds an epoch, and about four minutes over the
        # recipe's sixty, for nothing. 53,640 identical rebuilds over a
        # training run.
        # Reuse is exact rather than approximate: the scores of this
        # graph carry no gradient, which the assertion below has always
        # stated, and `k2.intersect_dense` reads it without writing to
        # it -- the gradient of the loss flows into the dense FSA vector
        # the log probabilities make. That it is exact is asserted on
        # real batches rather than argued, in
        # `tests/core/test_losses.py::TestTheDenominatorGraphIsCached`.
        key = (batch_size, str(device))
        cached = self._den_cache.get(key)
        if cached is not None:
            return cached

        topo = self._sorted_topo.get(str(device))
        if topo is None:
            # Sorted once on whatever device the topology is on, then
            # moved, rather than sorted per copy on the target device.
            topo = k2.arc_sort(self.lang.topo).to(device)
            self._sorted_topo[str(device)] = topo
        den_decoding_graph = k2.create_fsa_vec([topo for _ in range(batch_size)])

        assert den_decoding_graph.requires_grad is False
        # **Bounded, because a batch size is data rather than a
        # constant.** The duration samplers group similar lengths, so
        # mini-librispeech takes a handful of distinct sizes and the
        # cache holds a handful of graphs -- but a corpus with wider
        # variation would otherwise accumulate one FsaVec per size it
        # ever met, at some 2MB a copy here, which is a memory leak with
        # a cache's name on it. Past the cap the graph is built as it
        # always was, so the only thing lost is the saving.
        if len(self._den_cache) < DEN_CACHE_LIMIT:
            self._den_cache[key] = den_decoding_graph
        return den_decoding_graph
