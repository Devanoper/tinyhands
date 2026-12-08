import gymnasium as gym
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from tinyhands.agent import Agent
from tinyhands.drawers import draw_gradopt, draw_policy, draw_random
from tinyhands.env import TinyHandsGymEnv, TinyHandsVecEnv
from tinyhands.renderer import ACTION_DIM, apply_action, blank_canvas, decode_actions, make_grain, render_stroke, rerender
from tinyhands.reward import ShapesReward, random_augment


def test_render_shapes_and_range():
    c = blank_canvas(5, 64)
    s = decode_actions(torch.rand(5, ACTION_DIM) * 2 - 1)
    out = render_stroke(c, s, grain=make_grain(64))
    assert out.shape == (5, 3, 64, 64)
    assert out.min() >= 0 and out.max() <= 1
    assert (out < 0.99).any(dim=(1, 2, 3)).all(), "every stroke should leave ink"


def test_colors_snap_to_palette():
    from tinyhands.renderer import CRAYON_PALETTE
    s = decode_actions(torch.rand(50, ACTION_DIM) * 2 - 1)
    d = torch.cdist(s["color"], CRAYON_PALETTE).min(1).values
    assert torch.allclose(d, torch.zeros_like(d), atol=1e-3)


def test_renderer_is_differentiable():
    p = torch.zeros(2, ACTION_DIM, requires_grad=True)
    s = decode_actions(torch.tanh(p), snap_colors=False)
    render_stroke(blank_canvas(2, 32), s).mean().backward()
    assert p.grad is not None and p.grad.abs().sum() > 0


def test_resolution_independent_rerender():
    canvas, stroke = apply_action(blank_canvas(1, 64), torch.zeros(1, ACTION_DIM), make_grain(64), 0.0, 0.0)
    hi = rerender([stroke], 256, wobble=0.0)[-1]
    lo = torch.nn.functional.avg_pool2d(hi, 4)
    ink_lo = (canvas.mean(1) < 0.9).float().mean()
    ink_hi = (lo.mean(1) < 0.9).float().mean()
    assert abs(ink_lo - ink_hi) < 0.03


def test_augment_keeps_white_border():
    x = blank_canvas(3, 32)
    y = random_augment(x, 2)
    assert y.shape == (6, 3, 32, 32) and torch.allclose(y, torch.ones_like(y), atol=1e-5)


def test_vec_env_reward_telescopes():
    rm = ShapesReward(res=32)
    env = TinyHandsVecEnv(rm, num_envs=8, n_strokes=5, res=32, augment=False)
    obs = env.reset()
    assert obs["canvas"].shape == (8, 3, 32, 32) and obs["prompt"].shape == (8, rm.text_emb.shape[1])
    total = torch.zeros(8)
    for t in range(5):
        obs, r, done, info = env.step(torch.rand(8, ACTION_DIM) * 2 - 1)
        total += r
        assert bool(done[0]) == (t == 4)
    # potential-based shaping: sum of rewards == Phi(final) - Phi(blank)
    assert torch.allclose(total, info["final_score"] - env.phi0, atol=1e-4)


def test_gym_env_passes_checker():
    env = TinyHandsGymEnv(reward="shapes", n_strokes=3, res=32)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=0)
    for _ in range(3):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert term and "score" in info


def test_agent_and_drawers():
    rm = ShapesReward(res=32)
    agent = Agent(rm.text_emb.shape[1], hidden=64)
    canv, strokes = draw_policy(agent, rm.text_emb, n_strokes=3, res=32)
    assert canv.shape == (4, 3, 32, 32) and len(strokes) == 3
    canv, _ = draw_random(4, 3, 32)
    assert canv.shape == (4, 3, 32, 32)
    out = draw_gradopt(rm, torch.arange(4), n_strokes=2, res=32, steps=3, batch_size=2)
    assert out.shape == (4, 3, 32, 32)


def test_gradopt_improves_reward():
    rm = ShapesReward(res=32)
    idx = torch.zeros(2, dtype=torch.long)
    before = rm.potential(draw_gradopt(rm, idx, 3, 32, steps=0), idx).mean()
    after = rm.potential(draw_gradopt(rm, idx, 3, 32, steps=60, lr=0.1), idx).mean()
    assert after > before


def test_ppo_smoke(tmp_path):
    from tinyhands.train import Config, train
    from tinyhands.utils import load_policy
    cfg = Config(reward="shapes", num_envs=8, n_strokes=3, res=32, iters=3, n_aug=0,
                 sample_every=2, save_every=3, out_dir=str(tmp_path), run_name="t", hidden=64)
    run = train(cfg)
    assert (run / "last.pt").exists() and (run / "metrics.csv").exists()
    agent, c, enc = load_policy(run / "last.pt")
    assert c["n_strokes"] == 3


def test_clip_reward_plumbing():
    open_clip = pytest.importorskip("open_clip")
    from tinyhands.reward import CLIPReward, EnsembleReward
    rm = CLIPReward(["a sun", "a cat"], "ViT-B-32", pretrained=None, n_aug=2)  # random weights, offline
    canv = blank_canvas(3, 64)
    phi = rm.potential(canv, torch.tensor([0, 1, 0]))
    assert phi.shape == (3,) and torch.isfinite(phi).all()
    assert rm.logits(canv).shape == (3, 2)
    ens = EnsembleReward([rm, rm])
    assert ens.potential(canv, torch.tensor([0, 1, 0]), augment=False).shape == (3,)


def test_grpo_smoke(tmp_path):
    from tinyhands.train import Config, train
    cfg = Config(reward="shapes", num_envs=8, group_size=4, adv_estimator="grpo", n_strokes=3, res=32,
                 iters=2, n_aug=0, out_dir=str(tmp_path), run_name="g", hidden=64)
    assert (train(cfg) / "last.pt").exists()


def test_contrast_reward_ignores_shared_component():
    pytest.importorskip("open_clip")
    from tinyhands.reward import CLIPReward
    rm = CLIPReward(["a sun", "a cat", "a tree"], "ViT-B-32", pretrained=None, n_aug=0, mode="contrast")
    canv = torch.rand(4, 3, 64, 64)
    # summed over all prompts, the contrastive potential is exactly zero:
    # nothing is gained by drawing something equally similar to everything
    tot = sum(rm.potential(canv, torch.full((4,), j), augment=False) for j in range(3))
    assert torch.allclose(tot, torch.zeros(4), atol=1e-3)
    pe = rm.policy_embed(["a sun", "a cat"])
    assert pe.shape == (2, rm.text_emb.shape[1]) and torch.allclose(pe.norm(dim=-1), torch.ones(2), atol=1e-4)
