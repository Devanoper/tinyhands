"""Three ways to produce a drawing for a prompt, used by evaluation and the demo:

1. draw_policy  - the trained RL agent, one stroke at a time, no gradients.
2. draw_random  - random strokes (lower bound).
3. draw_gradopt - CLIPDraw-style direct optimisation: backprop the reward
                  through the differentiable renderer into all stroke
                  parameters at once. Takes hundreds of gradient steps *per
                  drawing* and tends to find adversarial scribbles, which is
                  exactly the contrast we want to show.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .renderer import ACTION_DIM, apply_action, blank_canvas, decode_actions, make_grain, render_stroke


@torch.no_grad()
def draw_policy(agent, prompt_emb: torch.Tensor, n_strokes: int, res: int = 64, motor_noise: float = 0.02,
                wobble: float = 0.01, deterministic: bool = True, seed: int = 0, n_strokes_used: int | None = None):
    """Returns (final canvases (N,3,res,res), list of recorded strokes)."""
    device = prompt_emb.device
    N = prompt_emb.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)
    grain = make_grain(res, 0, device)
    canvas = blank_canvas(N, res, device)
    strokes = []
    for t in range(n_strokes_used or n_strokes):
        obs = {"canvas": canvas, "prompt": prompt_emb, "progress": torch.full((N, 1), t / n_strokes, device=device)}
        action, *_ = agent.get_action_and_value(obs, deterministic=deterministic)
        canvas, stroke = apply_action(canvas, action, grain, motor_noise, wobble, True, gen)
        strokes.append({k: v.cpu() for k, v in stroke.items()})
    return canvas, strokes


@torch.no_grad()
def draw_random(N: int, n_strokes: int, res: int = 64, device="cpu", seed: int = 0, motor_noise=0.02, wobble=0.01):
    gen = torch.Generator(device=device).manual_seed(seed)
    grain = make_grain(res, 0, device)
    canvas = blank_canvas(N, res, device)
    strokes = []
    for _ in range(n_strokes):
        a = torch.rand(N, ACTION_DIM, device=device, generator=gen) * 2 - 1
        canvas, s = apply_action(canvas, a, grain, motor_noise, wobble, True, gen)
        strokes.append({k: v.cpu() for k, v in s.items()})
    return canvas, strokes


def draw_gradopt(reward_model, prompt_idx: torch.Tensor, n_strokes: int, res: int = 64, steps: int = 250,
                 lr: float = 0.05, batch_size: int = 16, seed: int = 0, log_every: int = 0):
    """Optimise stroke parameters directly against the reward (no RL)."""
    device = prompt_idx.device
    grain = make_grain(res, 0, device)
    outs = []
    for b in range(0, len(prompt_idx), batch_size):
        idx = prompt_idx[b : b + batch_size]
        g = torch.Generator(device=device).manual_seed(seed + b)
        params = (torch.randn(len(idx), n_strokes, ACTION_DIM, device=device, generator=g) * 0.6).requires_grad_(True)
        opt = torch.optim.Adam([params], lr=lr)

        def render(p):
            canvas = blank_canvas(len(idx), res, device)
            for k in range(n_strokes):
                s = decode_actions(torch.tanh(p[:, k]), snap_colors=False)
                canvas = checkpoint(lambda c, s=s: render_stroke(c, s, grain=grain), canvas, use_reentrant=False)
            return canvas

        for it in range(steps):
            loss = -reward_model.potential(render(params), idx, augment=True).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if log_every and it % log_every == 0:
                print(f"  gradopt batch {b // batch_size} step {it} reward {-loss.item():.2f}")
        with torch.no_grad():
            outs.append(render(params))
    return torch.cat(outs)
