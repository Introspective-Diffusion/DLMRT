"""Real checkpoint tests for page ownership across BatchedGemmaEngine launches."""

import gc
import os

import pytest
import torch

CKPT = os.environ.get("DLMRT_DG_CHECKPOINT")
pytestmark = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                reason="needs DLMRT_DG_CHECKPOINT and a GPU")


@pytest.fixture(scope="module")
def engine():
    from dlmrt.models.diffusion_gemma.batched import BatchedGemmaEngine

    e = BatchedGemmaEngine.load(CKPT, max_batch=2, max_seq_len=2048, blocks=(256,),
                                prefix_cache=True, kv_block_size=64, kv_num_blocks=40)
    yield e
    del e
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def prompt():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CKPT)
    unit = tok.encode("Water and sunlight help plants grow. ", add_special_tokens=False)
    return (unit * 100)[:768]


@pytest.mark.parametrize("length", [256, 513, 768])
def test_single_request_warm_identity(engine, prompt, length):
    engine.clear_prefix_cache()
    ids = prompt[:length]
    cold = engine.run([ids], 256, seed=1234, stop_on_eos=False)[0]
    warm = engine.run([ids], 256, seed=1234, stop_on_eos=False)[0]
    assert cold.cached_tokens == 0
    assert warm.cached_tokens == length // 256 * 256
    assert warm.token_ids == cold.token_ids
    assert warm.denoise_steps == cold.denoise_steps
    assert set(engine.prefix_cache.leases) == {engine.idle}


def test_two_requests_share_and_diverge(engine, prompt):
    engine.clear_prefix_cache()
    engine.run([prompt], 256, stop_on_eos=False)
    out = engine.run([prompt + [100], prompt + [200]], 256, stop_on_eos=False)
    assert [r.cached_tokens for r in out] == [768, 768]
    assert all(len(r.token_ids) == 256 for r in out)
    assert engine.prefix_cache_metrics()["peak_shared_blocks"] >= 768 // 64
    assert engine.nan_positions() == 0
    assert set(engine.prefix_cache.leases) == {engine.idle}


def test_callback_error_releases_pages(engine, prompt):
    def fail(_):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        engine.run([prompt, prompt + [100], prompt + [200]], 256, on_finish=fail)
    assert set(engine.prefix_cache.leases) == {engine.idle}
    assert len(engine.run([prompt], 32, stop_on_eos=False)[0].token_ids) == 32


def test_bad_request_does_not_leak(engine, prompt):
    with pytest.raises(ValueError):
        engine.run([prompt, [-1]], 256)
    assert set(engine.prefix_cache.leases) == {engine.idle}


def test_reentrant_callback_is_rejected(engine, prompt):
    def nested(_):
        engine.run([prompt], 32)

    with pytest.raises(RuntimeError, match="not reentrant"):
        engine.run([prompt, prompt + [100]], 256, on_finish=nested)
    assert set(engine.prefix_cache.leases) == {engine.idle}
    assert len(engine.run([prompt], 32, stop_on_eos=False)[0].token_ids) == 32


def test_capacity_backpressure_and_warm_concurrency(engine, prompt):
    engine.clear_prefix_cache()
    long = prompt * 2
    # Two cold 1792-position leases cannot fit in 40 pages. Distinct
    # first tokens prevent the second request from reusing the first.
    out = engine.run([long, [100] + long[1:]], 256, stop_on_eos=False)
    assert [r.cached_tokens for r in out] == [0, 0]
    assert {t["n"] for t in engine.trace} == {1}
    engine.clear_prefix_cache()
    engine.run([long], 256, stop_on_eos=False)
    out = engine.run([long, long], 256, stop_on_eos=False)
    assert [r.cached_tokens for r in out] == [1536, 1536]
    assert max(t["n"] for t in engine.trace) == 2
    assert engine.prefix_cache_metrics()["peak_active_blocks"] == 36
    assert engine.nan_positions() == 0
