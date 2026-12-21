"""Checkpoint coverage for shared KV with fused commits and changing canvases."""

import gc
import os

import pytest
import torch

CKPT = os.environ.get("DLMRT_DG_CHECKPOINT")
pytestmark = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                reason="needs DLMRT_DG_CHECKPOINT and a GPU")


@pytest.fixture(scope="module")
def model():
    from dlmrt.models.diffusion_gemma import GemmaModel

    # Reuse the weights: two BF16 checkpoints do not fit on one H100.
    m = GemmaModel.load(CKPT, 2048, slots=3, max_rows=512, row_buckets=(64, 128, 256, 512),
                       kv_block_size=64)
    yield m
    del m
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("fused,prefill,max_rows", [(True, 256, 256), (False, 512, 512)])
def test_adaptive_canvases_and_prefill(model, fused, prefill, max_rows):
    from transformers import AutoTokenizer

    from dlmrt.models.diffusion_gemma import ROLES
    from dlmrt.models.diffusion_gemma.batched import BatchedGemmaEngine

    tok = AutoTokenizer.from_pretrained(CKPT)
    unit = tok.encode("Water and sunlight help plants grow. ", add_special_tokens=False)
    prefix = (unit * 200)[:1024]
    engine = BatchedGemmaEngine(
        model, ROLES["orl"], max_batch=2, blocks=(64, 256),
        policy=lambda n: 64 if n > 1 else 256, stops={64: "freeze_argmax"},
        # BF16's existing MoE router requires power-of-two row buckets.
        fused=fused, lane_min=1, lane_block=64, prefill=prefill, max_rows=max_rows,
        prefix_cache=True)
    engine.run([prefix], 256, stop_on_eos=False)
    out = engine.run([prefix + [100], prefix + [200], prefix + [300]], 512,
                     concurrency=[(2, 2), (1, 1)], stop_on_eos=False)
    assert [r.cached_tokens for r in out] == [1024] * 3
    assert all(len(r.token_ids) == 512 for r in out)
    assert any(64 in r.blocks for r in out)
    assert any(256 in r.blocks for r in out)
    if fused:
        assert engine.lane_commits() > 0
    assert engine.nan_positions() == 0
    assert set(engine.prefix_cache.leases) == {engine.idle}
