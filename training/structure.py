"""Alternative neural concept readouts on the same frozen JEPA features."""

import torch


def neighbors(board):
    """Counts on adjacent files, rank by rank, without wraparound."""
    adj = torch.zeros_like(board)
    adj[..., :-1] += board[..., 1:]
    adj[..., 1:] += board[..., :-1]
    return adj


def targets(x):
    """Both sides' pawn soundness in side-to-move order. Each view pushes upward."""
    p = torch.zeros((*x.shape[:2], 65), device=x.device)
    p.scatter_(-1, x.long().clamp_max(64), 1.0)
    pawns = p[..., :64].view(-1, 2, 8, 8)
    extra = (pawns.sum(-2) - 1).clamp_min(0).sum(-1)
    adj = neighbors(pawns)
    friends = adj.sum(-2, keepdim=True) > 0
    isolated = (pawns * ~friends).sum((-2, -1))
    # Enemy pawns two ranks ahead on adjacent files attack the next push.
    # The proxy ignores non-pawn pieces and temporary blockers.
    exposed = torch.zeros_like(pawns)
    exposed[:, :, :-2] = adj.flip((1, 2))[:, :, 2:]
    unsupported = adj.cumsum(-2) == 0
    backward = (pawns * (friends & unsupported & (exposed > 0))).sum((-2, -1))
    return (1 - (extra + 0.75 * isolated + 0.5 * backward) / 8).clamp(0, 1)
