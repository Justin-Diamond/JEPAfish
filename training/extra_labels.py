"""Four deterministic concepts in mover/opponent order. Run from the repository root."""
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=4)
def _paths(device):
    """Required empty squares between an encoded attacker and an occupied target.

    Zero means an unconditional geometric attack. Invalid directions use -1, so
    they always intersect occupancy on a nonempty board. No endpoint is masked.
    """
    masks = np.full((769, 64), -1, dtype=np.int64)
    for feature in range(768):
        piece = (feature // 64) % 6
        rank, file = divmod(feature % 64, 8)
        for dest in range(64):
            r, f = divmod(dest, 8)
            dr, df = r - rank, f - file
            n = max(abs(dr), abs(df))
            if not n:
                continue
            diag = abs(dr) == abs(df)
            straight = not (dr and df)
            if piece == 0:
                allowed = dr == (1 if feature < 384 else -1) and abs(df) == 1
            elif piece == 1:
                allowed = abs(df * dr) == 2
            elif piece == 5:
                allowed = n == 1
            else:
                allowed = (piece in (2, 4) and diag) or (piece in (3, 4) and straight)
            if not allowed:
                continue
            mask = 0
            if piece in (2, 3, 4):
                step = 8 * (dr // n) + df // n
                for i in range(1, n):
                    mask |= 1 << (feature % 64 + i * step)
            masks[feature, dest] = mask
    return torch.from_numpy(masks).to(device)


def _block(x):
    # Each view's own pawns move upwards and are encoded as 0…63.
    p = torch.zeros((len(x), 2, 65), dtype=torch.float32, device=x.device)
    p.scatter_(2, x.long().clamp_max(64), 1)
    pawns = p[:, :, :64].view(-1, 2, 8, 8)
    files = pawns.sum(2)
    doubled = (files - 1).clamp_min(0).sum(2)
    adjacent = torch.zeros_like(pawns)
    adjacent[..., 1:] += pawns[..., :-1]
    adjacent[..., :-1] += pawns[..., 1:]
    isolated = (files * (adjacent.sum(2) == 0)).sum(2)
    enemy = (pawns + adjacent).flip((1, 2))
    ahead = enemy.sum(2, keepdim=True) - enemy.cumsum(2)
    passed = (pawns * (ahead == 0)).sum((2, 3))

    # Compare each source/target pair in the mover's view. A defended friendly
    # target is an attack too. Kings defend pieces but are never counted as exposed.
    ids = x[:, 0].long()
    sq = ids % 64
    occupied = ((1 << sq) * (ids < 768)).sum(1)
    between = _paths(x.device)[ids[:, :, None], sq[:, None, :]]
    attacks = (between & occupied[:, None, None]) == 0
    own = ids < 384
    ours = (attacks & own[:, :, None]).any(1)
    theirs = (attacks & ~own[:, :, None]).any(1)
    exposed = torch.stack([
        ((ids < 320) & theirs & ~ours).sum(1),
        ((ids >= 384) & (ids < 704) & ours & ~theirs).sum(1),
    ], dim=1)
    return torch.cat([doubled / 8, isolated / 8, passed / 8, exposed.float() / 16], 1)


@torch.no_grad()
def targets(x):
    """Return float32 [doubled, isolated, passed, exposed] pairs for train.dataset boards."""
    if x.ndim != 3 or tuple(x.shape[1:]) != (2, 32):
        raise ValueError("Expected train.dataset features of shape (B, 2, 32)")
    result = torch.empty((len(x), 8), device=x.device, dtype=torch.float32)
    for start in range(0, len(x), 4096):
        result[start:start + 4096] = _block(x[start:start + 4096])
    return result
