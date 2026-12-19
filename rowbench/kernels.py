"""One Triton program per row. Tail entries are reduction identities."""
import triton
import triton.language as tl


@triton.jit
def _softmax(X, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row * N + col
    mask = col < N
    x = tl.load(X + idx, mask=mask, other=-float("inf"))
    e = tl.exp(x - tl.max(x, axis=0))
    tl.store(Y + idx, e / tl.sum(e, axis=0), mask=mask)


@triton.jit
def _rmsnorm(X, G, Y, N, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row * N + col
    mask = col < N
    x = tl.load(X + idx, mask=mask, other=0.0)
    weight = tl.load(G + col, mask=mask, other=0.0)
    scale = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + EPS)
    tl.store(Y + idx, x * scale * weight, mask=mask)


def prepare(x, gamma, y, eps):
    m, n = x.shape
    block = triton.next_power_of_2(n)
    if gamma is None:
        return lambda: _softmax[(m,)](x, y, n, BLOCK=block, num_warps=4)
    return lambda: _rmsnorm[(m,)](x, gamma, y, n, eps, BLOCK=block, num_warps=4)
