"""DiffusionGemma prefix reuse (models/diffusion_gemma/prefix.py): the reuse rules on recorded arenas (CPU), and on a
tiny random model (one GPU, no checkpoint): `exact` reuse is bitwise a fresh request, `extended` reuse is a fresh
request prefilled on the same chunk boundaries, and reusing an uncommitted canvas is not."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "dg_prefix", Path(__file__).parent.parent / "dlmrt" / "models" / "diffusion_gemma" / "prefix.py")
prefix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prefix)  # without importing the model package (CUDA extensions)

B = 256
PROMPT = list(range(10, 710))  # 700 tokens: whole chunks [0, 256), [256, 512), the last chunk [512, 700)
CANVASES = [[1000 + 256 * k + i for i in range(B)] for k in range(3)]


def recorded(prompt=PROMPT, canvases=CANVASES):
    arena = prefix.Arena(B)
    arena.record([], prompt, arena.chunks(0, len(prompt)), canvases)
    return arena


def test_record_kinds():
    assert [(s.start, s.kind, len(s.tokens)) for s in recorded().segments] == [
        (0, "prefill", 256), (256, "prefill", 256), (512, "prefill", 188), (700, "commit", 256),
        (956, "commit", 256), (1212, "canvas", 256)]


@pytest.mark.parametrize("ids, exact, extended", [
    (PROMPT, 700, 700),                                            # the same prompt again (several samples)
    (PROMPT + [3, 4], 512, 700),                                   # longer: the last chunk's pass differs (exact)
    (PROMPT[:300] + [1] + PROMPT[301:], 256, 256),                 # differs inside chunk [256, 512)
    (PROMPT + CANVASES[0] + CANVASES[1][:100] + [7], 512, 956),    # next turn: a canvas only partly kept
    (PROMPT + sum(CANVASES, []) + [5], 512, 1212),                 # every canvas: the last one was never committed
    ([1] + PROMPT[1:], 0, 0),
])
def test_reusable(ids, exact, extended):
    arena = recorded()
    assert arena.reusable(ids, "off") == 0
    assert arena.reusable(ids, "exact") == exact
    assert arena.reusable(ids, "extended") == extended


def test_extended_schedule_tiles_the_prompt():
    arena = recorded()
    ids = PROMPT + sum(CANVASES, []) + [5]
    reused = arena.reusable(ids, "extended")
    schedule = arena.passes(reused) + arena.chunks(reused, len(ids))
    assert prefix.check_chunks(schedule, len(ids), B) == [
        (0, 256), (256, 256), (512, 188), (700, 256), (956, 256), (1212, 256), (1468, 1)]


def test_kept_segments_carry_over():
    arena = recorded()
    ids = PROMPT + CANVASES[0] + [9] * 40
    reused = arena.reusable(ids, "extended")
    arena.record(arena.kept(reused), ids, arena.chunks(reused, len(ids)), [CANVASES[2]])
    assert [(s.start, s.kind) for s in arena.segments] == [
        (0, "prefill"), (256, "prefill"), (512, "prefill"), (700, "commit"), (956, "prefill"), (996, "canvas")]
    # exact reuse never passes the commit (off the fresh chunk grid), extended reuses up to the new prefill
    assert arena.reusable(ids, "exact") == 512 and arena.reusable(ids, "extended") == 996


def test_check_chunks_rejects_gaps():
    with pytest.raises(ValueError):
        prefix.check_chunks([(0, 100), (120, 50)], 170, B)
    with pytest.raises(ValueError):
        prefix.check_chunks([(0, 300)], 300, B)


# Tiny random model on one GPU


try:
    import torch
except ImportError:  # the rules above run without torch
    torch = None
cuda = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="CUDA required")


def tiny_model(max_seq_len=4096):
    from dlmrt.models.diffusion_gemma import GemmaConfig, GemmaModel

    torch.manual_seed(11)
    H, F, FE, E, V, D, DG = 512, 512, 256, 8, 1024, 256, 512
    c = GemmaConfig(hidden_size=H, intermediate_size=F, moe_intermediate_size=FE, num_experts=E, top_k_experts=2,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=D,
                    num_global_key_value_heads=1, global_head_dim=DG,
                    layer_types=("sliding_attention", "full_attention"), sliding_window=128, vocab_size=V,
                    rope_theta_sliding=10000.0, rope_theta_full=1000000.0, rope_partial_full=0.25,
                    eos_token_ids=(V - 1,))

    def rand(*shape, scale=0.05):
        return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)

    def ones(*shape):
        return torch.ones(*shape, device="cuda", dtype=torch.bfloat16)

    w = {"model.decoder.embed_tokens.weight": rand(V, H, scale=1.0), "model.decoder.norm.weight": ones(H)}
    for i, kind in enumerate(c.layer_types):
        p, sliding = f"model.decoder.layers.{i}.", kind == "sliding_attention"
        d, kv = (D, 2) if sliding else (DG, 1)
        w.update({p + "self_attn.q_proj.weight": rand(4 * d, H), p + "self_attn.k_proj.weight": rand(kv * d, H),
                  p + "layer_scalar": torch.ones(1, device="cuda", dtype=torch.bfloat16),
                  p + "mlp.gate_proj.weight": rand(F, H), p + "mlp.up_proj.weight": rand(F, H),
                  p + "mlp.down_proj.weight": rand(H, F), p + "experts.gate_up_proj": rand(E, 2 * FE, H),
                  p + "experts.down_proj": rand(E, H, FE), p + "input_layernorm.weight": ones(H),
                  p + "self_attn.q_norm.weight": ones(d), p + "self_attn.k_norm.weight": ones(d),
                  p + "self_attn.o_proj.weight": rand(H, 4 * d), p + "post_attention_layernorm.weight": ones(H),
                  p + "pre_feedforward_layernorm.weight": ones(H), p + "pre_feedforward_layernorm_2.weight": ones(H),
                  p + "post_feedforward_layernorm_1.weight": ones(H),
                  p + "post_feedforward_layernorm_2.weight": ones(H), p + "post_feedforward_layernorm.weight": ones(H),
                  p + "router.proj.weight": rand(E, H), p + "router.scale": ones(H),
                  p + "router.per_expert_scale": ones(E)})
        if sliding:
            w[p + "self_attn.v_proj.weight"] = rand(kv * d, H)
    s = "model.decoder.self_conditioning."
    w.update({s + "pre_norm.weight": ones(H), s + "gate_proj.weight": rand(F, H), s + "up_proj.weight": rand(F, H),
              s + "down_proj.weight": rand(H, F)})
    return GemmaModel(c, w, max_seq_len)


@pytest.fixture(scope="module")
def engine():
    from dlmrt.models.diffusion_gemma import GemmaDecode
    from dlmrt.models.diffusion_gemma.engine import GemmaEngine

    return GemmaEngine(tiny_model(), GemmaDecode(max_denoising_steps=12), prefix_reuse="off")


def ids(n, salt=0):
    return [(i * 37 + salt) % 1000 for i in range(n)]


def arena(engine, n):
    return [t[:, :n].clone() for t in engine.model.k + engine.model.v]


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def run(engine, prompt, mode, new=512, seed=1234, **kw):
    engine.prefix_reuse = mode
    return engine.generate(prompt, new, seed=seed, stop_on_eos=False, **kw)


def fresh(engine, prompt, new=512, seed=1234, **kw):
    engine.reset_prefix()
    return run(engine, prompt, "off", new, seed, **kw)


@cuda
def test_off_reuses_nothing(engine):
    first = fresh(engine, ids(700), 256)
    again = run(engine, ids(700), "off", 256)
    assert again.prefix_reused == 0 and again.token_ids == first.token_ids


@cuda
def test_exact_reuse_is_a_fresh_request(engine):
    a, b = ids(700), ids(600) + ids(300, salt=5)
    fresh(engine, a)
    reused = run(engine, b, "exact")
    kv = arena(engine, len(b))
    ref = fresh(engine, b)
    assert reused.prefix_reused == 512
    assert reused.token_ids == ref.token_ids and reused.denoise_steps == ref.denoise_steps
    assert same(kv, arena(engine, len(b)))


@cuda
def test_samples_of_one_prompt_skip_the_prefill(engine):
    prompt = ids(700, salt=3)
    refs = [fresh(engine, prompt, 256, seed) for seed in (1, 2, 3)]
    fresh(engine, prompt, 256, seed=99)
    for seed, ref in zip((1, 2, 3), refs):
        out = run(engine, prompt, "exact", 256, seed)
        assert out.prefix_reused == 700 and out.token_ids == ref.token_ids and out.denoise_steps == ref.denoise_steps


@cuda
def test_extended_reuse_equals_the_same_chunk_boundaries(engine):
    a = ids(700, salt=7)
    first = fresh(engine, a, 768)  # three canvases: two committed, the last not
    b = a + first.token_ids[:512] + ids(50, salt=9)
    expected = engine.arena.reusable(b, "extended")
    schedule = engine.arena.passes(expected) + engine.arena.chunks(expected, len(b))
    out = run(engine, b, "extended")
    kv = arena(engine, len(b))
    ref = fresh(engine, b, prefill_chunks=schedule)
    assert out.prefix_reused == expected == 1212
    assert out.token_ids == ref.token_ids and out.denoise_steps == ref.denoise_steps
    assert same(kv, arena(engine, len(b)))


@cuda
def test_reusing_the_uncommitted_canvas_is_wrong(engine):
    """The rules never reuse the last canvas: its K/V came from bidirectional rounds, not from the causal pass a
    fresh request runs. Forcing it in changes the K/V (wrong-variant control)."""
    a = ids(700, salt=13)
    first = fresh(engine, a, 768)
    b = a + first.token_ids[:768] + ids(50, salt=17)
    last = engine.arena.segments[-1]
    assert last.kind == "canvas" and engine.arena.reusable(b, "extended") == 1212
    schedule = [(s.start, len(s.tokens)) for s in engine.arena.segments] + engine.arena.chunks(1468, len(b))
    from dlmrt.models.diffusion_gemma.prefix import Segment

    engine.arena.segments[-1] = Segment(last.start, last.tokens, "commit")  # forged: the canvas as if committed
    forged = run(engine, b, "extended")
    kv = arena(engine, len(b))
    fresh(engine, b, prefill_chunks=schedule)
    assert forged.prefix_reused == 1468
    assert not same(kv, arena(engine, len(b)))
