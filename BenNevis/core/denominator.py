"""
The denominator of MMI, summed over the whole graph with no beam.

`k2.intersect_dense` prunes, and shrinks its beam further when the lattice
passes 15 million states. A network whose outputs are flat makes the largest
lattice, so it lost the most probability from its denominator and got the
lowest loss for it. Kaldi's chain training sums exactly for this reason, in
`chain-denominator.cc`, and this is the same computation: one vector of state
probabilities a frame, normalised as it goes.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import warnings

import torch


def _csr(rows, cols, values, shape) -> torch.Tensor:
    """A sparse CSR matrix, summing entries that share a place."""
    with warnings.catch_warnings():
        # torch announces that CSR is in beta and that it checks nothing.
        warnings.filterwarnings("ignore", message="Sparse ", category=UserWarning)
        coo = torch.sparse_coo_tensor(torch.stack([rows, cols]), values, shape)
        return coo.coalesce().to_sparse_csr()


class DenominatorGraph:
    """
    An epsilon-free acceptor, factored so that a frame is two sparse products.

    Arcs that share a destination and a label see the same network output, so
    they are summed into one `slot` first. `enter` maps states to slots with
    the arcs' probabilities, and `leave` maps slots to states.

    Arguments
    ---------
    arcs : torch.Tensor
        `(num_arcs, 3)`: source, destination and label. As in k2, state 0 is
        the start and a label of -1 enters the last state, the only final one.
    scores : torch.Tensor
        The arcs' log probabilities.
    num_states : int
        The number of states, the final one included.
    """

    def __init__(self, arcs: torch.Tensor, scores: torch.Tensor, num_states: int):
        src, dst, label = arcs.long().cpu().unbind(1)
        probs = scores.double().cpu().exp()
        last = label == -1
        if bool((label < -1).any()) or bool((dst[last] != num_states - 1).any()):
            raise ValueError("not a k2 acceptor: a label below 0 is not a final arc")
        self.final = torch.zeros(num_states, dtype=torch.float64)
        self.final.index_add_(0, src[last], probs[last])

        src, dst, label, probs = src[~last], dst[~last], label[~last], probs[~last]
        width = int(label.max()) + 1
        slots, slot_of = torch.unique(dst * width + label, return_inverse=True)
        self.labels = slots % width
        index, ones = torch.arange(len(slots)), torch.ones(len(slots)).double()
        to, n, m = torch.div(slots, width, rounding_mode="floor"), len(slots), width
        self.enter = _csr(slot_of, src, probs, (n, num_states))
        self.enter_t = _csr(src, slot_of, probs, (num_states, n))
        self.leave = _csr(to, index, ones, (num_states, n))
        self.leave_t = _csr(index, to, ones, (n, num_states))
        self.by_label = _csr(self.labels, index, ones, (m, n))

    def to(self, device: torch.device) -> "DenominatorGraph":
        """Move every tensor to `device`, in place."""
        for name, value in vars(self).items():
            setattr(self, name, value.to(device))
        return self


class _TotalScore(torch.autograd.Function):
    """The forward-backward algorithm, in double precision."""

    @staticmethod
    def forward(ctx, log_probs, lens, graph: DenominatorGraph):
        batch, frames, _ = log_probs.shape
        log_probs = log_probs.double()
        peaks = log_probs.amax(-1)  # (batch, frames)
        probs = (log_probs - peaks.unsqueeze(-1)).exp().permute(1, 2, 0)

        alpha = probs.new_zeros(frames + 1, len(graph.final), batch)
        alpha[0, 0] = 1.0
        norms = probs.new_ones(frames, batch)
        # Frames past an utterance's end are computed and never read.
        for t in range(frames):
            after = graph.leave @ (
                (graph.enter @ alpha[t]) * probs[t].index_select(0, graph.labels)
            )
            # A graph with no path this long leaves nothing to divide by.
            norms[t] = after.sum(0).clamp(min=torch.finfo(torch.float64).tiny)
            alpha[t + 1] = after / norms[t]

        ends = lens.long()
        each = torch.arange(batch, device=ends.device)
        last = (alpha[ends, :, each] * graph.final).sum(-1)  # (batch,)
        real = torch.arange(frames, device=ends.device).unsqueeze(1) < ends
        logs = torch.where(real, norms.log() + peaks.t(), 0.0)
        ctx.graph = graph
        ctx.save_for_backward(probs, alpha, norms, last, ends)
        return logs.sum(0) + last.log()

    @staticmethod
    def backward(ctx, grad_output):
        probs, alpha, norms, last, ends = ctx.saved_tensors
        graph = ctx.graph
        grad = torch.zeros_like(probs)
        beta = torch.zeros_like(alpha[0])
        # A total of nothing has no gradient; dividing by it would be NaN.
        start = graph.final.unsqueeze(1) / torch.where(last > 0, last, torch.inf)
        for t in range(len(probs) - 1, -1, -1):
            beta = torch.where(ends == t + 1, start, beta)
            onward = probs[t].index_select(0, graph.labels) * (graph.leave_t @ beta)
            onward = onward / norms[t]
            seen = graph.by_label @ ((graph.enter @ alpha[t]) * onward)
            grad[t, : len(seen)] = seen
            beta = graph.enter_t @ onward
        grad = grad.permute(2, 0, 1) * grad_output.view(-1, 1, 1)
        return grad, None, None


def total_score(
    log_probs: torch.Tensor, lens: torch.Tensor, graph: DenominatorGraph
) -> torch.Tensor:
    """
    The log of the summed probability of every path of `graph`.

    Arguments
    ---------
    log_probs : torch.Tensor
        `(batch, frames, labels)`.
    lens : torch.Tensor
        The number of frames of each utterance.
    graph : DenominatorGraph
        On the same device as `log_probs`.

    Returns
    -------
    torch.Tensor
        `(batch,)`, in double precision and differentiable. It is `-inf`, with
        no gradient, where the graph has no path of the utterance's length.
    """
    # Cut here and not in the function, so that autograd pads the gradient.
    log_probs = log_probs[:, : int(lens.max())]
    return _TotalScore.apply(log_probs, lens.to(log_probs.device), graph)
