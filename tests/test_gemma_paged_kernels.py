"""Paged KV must be bit-identical to contiguous KV under the same launch."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("d,hk", [(256, 4), (512, 2)])
@pytest.mark.parametrize("page_size", [16, 64, 256])
@pytest.mark.parametrize("programs", [1, 128])
@pytest.mark.parametrize("state_rows", [False, True])
def test_paged_attention(d, hk, page_size, programs, state_rows):
    from dlmrt.ops.triton.attention import attention

    torch.manual_seed(12)
    device = "cuda"
    slots, seq, rows, hq = 3, 768, 32, 8
    k, v = [torch.randn(slots, seq, hk, d, device=device, dtype=torch.bfloat16) for _ in range(2)]
    # Requests 0 and 1 share physical prefix pages; their suffixes diverge.
    k[1, :256], v[1, :256] = k[0, :256], v[0, :256]
    table = torch.randperm(slots * seq // page_size, device=device).reshape(slots, -1).int()
    table[1, :256 // page_size] = table[0, :256 // page_size]
    kp, vp = [torch.zeros(slots * seq // page_size, page_size, hk, d,
                          device=device, dtype=torch.bfloat16) for _ in range(2)]
    for s in range(slots):
        kp[table[s].long()] = k[s].reshape(-1, page_size, hk, d)
        vp[table[s].long()] = v[s].reshape(-1, page_size, hk, d)
    q = torch.randn(1, slots * rows, hq, d, device=device, dtype=torch.bfloat16)
    i32 = dict(device=device, dtype=torch.int32)
    start = torch.tensor([300, 400, 512], **i32)
    end = start + rows
    row_slots = torch.arange(slots, **i32).repeat_interleave(rows)
    index = torch.arange(rows, **i32).repeat(slots)
    modes = torch.tensor([0, 2, 1], **i32)
    # Negative indices exercise fused commit lanes.
    index[-rows:] -= rows
    left = torch.clamp(start - 127, min=0) if d == 256 else None
    kwargs = dict(window=128 if d == 256 else 0, left=left, slots=row_slots,
                  index=index, block=rows, modes=modes, programs=programs)
    if state_rows:
        bounds = torch.stack((start, end, torch.clamp(start - 127, min=0), modes), dim=1)
        kwargs["state"] = bounds[row_slots.long()]
    ref = attention(q, k, v, start, end, False, **kwargs)
    out = attention(q, kp, vp, start, end, False, block_table=table, **kwargs)
    assert torch.isfinite(out).all()
    assert torch.equal(ref, out)
    if page_size == 64 and d == 256 and programs == 1:
        # Captured kernels must read the current table, not baked-in page IDs.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            attention(q, kp, vp, start, end, False, out=out, block_table=table, **kwargs)
        perm = torch.randperm(kp.shape[0], device=device)
        kp.copy_(kp[perm])
        vp.copy_(vp[perm])
        table.copy_(torch.argsort(perm)[table.long()].int())
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(ref, out)


@pytest.mark.parametrize("page_size", [16, 64, 256])
@pytest.mark.parametrize("d,has_v", [(256, True), (512, False)])
@pytest.mark.parametrize("split,state_rows,kv_fp8", [(False, False, False), (True, True, False), (True, True, True)])
def test_paged_rope_write_preserves_shared_prefix(page_size, d, has_v, split, state_rows, kv_fp8):
    from dlmrt.models.diffusion_gemma.kernels import qkv_rope

    torch.manual_seed(5)
    slots, seq, rows, hq, hk = 2, 512, 32, 8, 2
    i32 = dict(device="cuda", dtype=torch.int32)
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    k, v = [torch.randn(slots, seq, hk, d, **bf16) for _ in range(2)]
    k[1, :256], v[1, :256] = k[0, :256], v[0, :256]
    table = torch.randperm(slots * seq // page_size, device="cuda").reshape(slots, -1).int()
    table[1, :256 // page_size] = table[0, :256 // page_size]
    kp, vp = [torch.zeros(slots * seq // page_size, page_size, hk, d, **bf16) for _ in range(2)]
    for s in range(slots):
        kp[table[s].long()] = k[s].reshape(-1, page_size, hk, d)
        vp[table[s].long()] = v[s].reshape(-1, page_size, hk, d)
    saved = [x[table[0, :256 // page_size].long()].clone() for x in (kp, vp)]
    qkv = torch.randn(slots * rows, (hq + (2 if has_v else 1) * hk) * d, **bf16)
    qw, kw = [torch.randn(d, **bf16) for _ in range(2)]
    angles = torch.randn(seq, d // 2, device="cuda")
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    q, qp = [torch.empty(1, slots * rows, hq, d, **bf16) for _ in range(2)]
    start = torch.tensor([270, 400], **i32)
    row_slots = torch.arange(slots, **i32).repeat_interleave(rows)
    index = torch.arange(rows, **i32).repeat(slots)
    args = (qkv, qw, kw, cos, sin, start)
    kwargs = dict(heads=hq, kv_heads=hk, head_dim=d, has_v=has_v, eps=1e-6,
                  slots=row_slots, index=index, split=split, kv_fp8=kv_fp8)
    if state_rows:
        kwargs["state"] = torch.stack((start, start + rows, start * 0, start * 0), dim=1)[row_slots.long()]
    qkv_rope(*args, q, k, v, **kwargs)
    qkv_rope(*args, qp, kp, vp, block_table=table, **kwargs)
    assert torch.equal(q, qp)
    for s in range(slots):
        assert torch.equal(k[s], kp[table[s].long()].reshape(seq, hk, d))
        assert torch.equal(v[s], vp[table[s].long()].reshape(seq, hk, d))
    for old, x in zip(saved, (kp, vp)):
        assert torch.equal(old, x[table[0, :256 // page_size].long()])
