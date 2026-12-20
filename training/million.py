"""Shuffled groups of complete games for the streaming trainer."""
import math
from pathlib import Path

import numpy as np
import torch
from train import DEVICE, relative_features

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


class Blocks:
    """Keep raw features in host memory. Build relative features for one mixed block at a time."""

    def __init__(self, cache, start=4, stop=2004, width=100):
        assert start >= 4 and start < stop
        self.description = dict(first_shard=start, end_exclusive=stop, shards_per_block=width,
                                shuffle_seed=SEED, shuffle="mixed shards, then blocks and starts per epoch")
        self.groups = []
        self.forecast = False
        self.nboards = 0
        self.nstarts = 0
        self.nmatched = 0
        self.nbytes = 0
        order = np.random.default_rng(SEED).permutation(np.arange(start, stop))
        # Files are independent whole games. A future index never crosses a block boundary.
        for offset in range(0, len(order), width):
            boards, labels, starts = [], [], []
            n = 0
            for number in order[offset:offset+width]:
                folder = ROOT if number < 600 else cache
                with np.load(folder / f"data/shard{number:03}.npz") as d:
                    x, y, idx = d["x"], d["y"], d["valid"]
                assert x.shape == (len(y), 32) and y.shape[1] == 10
                assert x.dtype == np.int16 and y.dtype == np.float32
                assert idx[0] >= 0 and idx[-1]+4 < len(x) and (idx[1:] > idx[:-1]).all()
                boards.append(x)
                labels.append(y)
                starts.append(idx + n)
                n += len(x)
            x, y, ids = (np.concatenate(v) for v in (boards, labels, starts))
            longer = ids[:-4][ids[4:] == ids[:-4]+4]
            assert longer[-1]+8 < n
            self.groups.append((x, y, ids, longer))
            self.nstarts += len(ids)
            self.nmatched += len(longer)
            self.nboards += len(x)
            self.nbytes += sum(a.nbytes for a in self.groups[-1])
            print(f"Block {len(self.groups)} · {self.nstarts:,} positions loaded", flush=True)
        print("Training starts", self.nstarts, "forecast starts", self.nmatched,
              "host bytes", self.nbytes, flush=True)

    @property
    def count(self):
        return self.nmatched if self.forecast else self.nstarts

    def steps(self, batch):
        return sum(math.ceil(len(group[3 if self.forecast else 2]) / batch) for group in self.groups)

    def batches(self, epoch, size):
        # A separate seed keeps the data order matched across objectives and horizons.
        for number in np.random.default_rng(SEED + epoch).permutation(len(self.groups)):
            raw_x, raw_y, short, long = self.groups[number]
            starts = long if self.forecast else short
            shape = len(raw_x)
            x = torch.empty((shape, 2, 32), device=DEVICE, dtype=torch.int16)
            y = torch.empty((shape, 9), device=DEVICE, dtype=torch.float32)
            for lo in range(0, shape, 262144):
                sl = slice(lo, lo+262144)
                features = torch.from_numpy(raw_x[sl]).to(DEVICE)
                labels = torch.from_numpy(raw_y[sl]).to(DEVICE, copy=True)
                x[sl], y[sl], _ = relative_features(features, labels, torch.empty(0, device=DEVICE))
                del features, labels
            g = torch.Generator(device=DEVICE).manual_seed(SEED + epoch * len(self.groups) + int(number))
            indices = torch.from_numpy(starts).to(DEVICE, dtype=torch.long)
            ids = indices[torch.randperm(len(indices), generator=g, device=DEVICE)]
            for part in ids.split(size):
                yield x, y, part
            del x, y, indices, ids
