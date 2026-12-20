"""Parameter-free network operations for the physical release."""

import torch
from torch.nn import functional as F

WIDTHS = {
    144: (16, 16, 16, 16, 16, 28, 28),
    168: (16, 16, 20, 20, 24, 24, 44),
    192: (16, 16, 20, 20, 24, 36, 48),
    240: (16, 20, 28, 28, 36, 40, 56),
}

ARCH = "v2"


def filters(p):
    s = p.shape[0]
    w = (p.float() - 127.5) / 127.5
    if ARCH == "v4":
        k = s // 4
        assert k % 3 == 0
        w = torch.cat((w[k : k + 3], w[3:k], w[:3], w[k + 3 :]))
    tiles = w.view(s // 3, 3, s // 3, 3).permute(0, 2, 1, 3).reshape(-1, 3, 3)
    c = 3
    start = 0
    for i, d in enumerate(WIDTHS[s]):
        k = tiles[start : start + c * d].view(d, c, 3, 3)
        if ARCH == "v2" or not i:
            yield k - (0.99 if i == 0 else 0.9) * k.mean((2, 3), keepdim=True)
        else:
            groups = k.view(d, c // 4, 4, 3, 3)
            yield (groups - 0.985 * groups.mean((2, 3, 4), keepdim=True)).view_as(k)
        start += c * d
        c = d
    assert start == len(tiles)


def model(x, p):
    for i, k in enumerate(filters(p)):
        x = F.conv2d(x, k, padding=1)
        if i in (0, 2, 4):
            x = F.max_pool2d(x, 2)
        y = F.group_norm(x, 1 if i == 6 else x.shape[1] // 4)
        x = F.relu(y) if ARCH == "v2" else F.gelu(y)
    return 8 * x.mean((2, 3)).view(x.shape[0], 2, -1).mean(2)
