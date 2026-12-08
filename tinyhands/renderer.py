"""Batched, differentiable crayon renderer.

Every stroke is a quadratic Bezier curve. Strokes are rasterised as soft lines
directly in PyTorch, so a whole batch of canvases (thousands of environments)
is drawn in one GPU call, and gradients flow back to the stroke parameters
(used by the direct-optimisation baseline).

Stroke parameters are resolution independent (coordinates in [0, 1]), so the
exact same drawing can be re-rendered at 256px or 512px for the demo.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

ACTION_DIM = 10  # p0(2) control(2) p2(2) width(1) rgb(3)
N_WOBBLE_KNOTS = 5

# A box of ten crayons. Colours are snapped to these so drawings stay
# saturated and child-like instead of drifting into muddy greys.
CRAYON_PALETTE = torch.tensor(
    [
        [35, 31, 32],     # black
        [237, 41, 57],    # red
        [255, 136, 51],   # orange
        [252, 220, 40],   # yellow
        [28, 172, 120],   # green
        [31, 117, 254],   # blue
        [116, 66, 200],   # purple
        [150, 90, 56],    # brown
        [247, 128, 161],  # pink
        [110, 200, 235],  # sky blue
    ],
    dtype=torch.float32,
) / 255.0


def decode_actions(actions: torch.Tensor, snap_colors: bool = True) -> dict:
    """Map raw actions in [-1, 1]^10 to stroke parameters.

    Returns a dict of tensors: p0, p1, p2 (B, 2) in [0, 1]; width (B,) as a
    fraction of the canvas size; color (B, 3) in [0, 1].
    """
    a = actions.clamp(-1.0, 1.0)
    unit = (a + 1.0) * 0.5
    color = unit[:, 7:10]
    if snap_colors:
        palette = CRAYON_PALETTE.to(a.device, a.dtype)
        idx = torch.cdist(color, palette).argmin(dim=1)
        color = palette[idx]
    return {
        "p0": unit[:, 0:2],
        "p1": unit[:, 2:4],
        "p2": unit[:, 4:6],
        # 2% .. 8% of the canvas: 1.3px .. 5.1px at 64px resolution
        "width": 0.02 + unit[:, 6] * 0.06,
        "color": color,
    }


def make_grain(res: int, seed: int = 0, device="cpu") -> torch.Tensor:
    """Fixed paper-grain texture in [0.55, 1] that gives strokes a crayon look."""
    g = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 1, max(res // 4, 2), max(res // 4, 2), generator=g)
    fine = torch.rand(1, 1, res, res, generator=g)
    tex = 0.6 * F.interpolate(coarse, size=(res, res), mode="bilinear", align_corners=False) + 0.4 * fine
    return (0.55 + 0.45 * tex)[0, 0].to(device)


def bezier_points(p0, p1, p2, n_samples: int) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, n_samples, device=p0.device, dtype=p0.dtype)
    w0 = ((1 - t) ** 2)[None, :, None]
    w1 = (2 * (1 - t) * t)[None, :, None]
    w2 = (t**2)[None, :, None]
    return w0 * p0[:, None] + w1 * p1[:, None] + w2 * p2[:, None]  # (B, T, 2)


def _stroke_alpha(pts_px, radius_px, H, W, softness):
    """Soft coverage of a polyline. pts_px: (B, T, 2) in pixel (x, y)."""
    device, dtype = pts_px.device, pts_px.dtype
    ys = torch.arange(H, device=device, dtype=dtype) + 0.5
    xs = torch.arange(W, device=device, dtype=dtype) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, H * W, 2)  # (1,1,HW,2)

    a = pts_px[:, :-1, None, :]  # (B,S,1,2)
    ab = pts_px[:, 1:, None, :] - a
    ab2 = (ab * ab).sum(-1).clamp_min(1e-8)  # (B,S,1)
    ap = grid - a  # (B,S,HW,2)
    t = ((ap * ab).sum(-1) / ab2).clamp(0.0, 1.0)  # (B,S,HW)
    diff = ap - t[..., None] * ab
    d2 = (diff * diff).sum(-1).min(dim=1).values  # (B,HW)
    d = (d2 + 1e-8).sqrt()
    return torch.sigmoid((radius_px[:, None] - d) / softness)  # (B,HW)


def render_stroke(
    canvas: torch.Tensor,
    stroke: dict,
    wobble_knots: torch.Tensor | None = None,
    wobble: float = 0.0,
    grain: torch.Tensor | None = None,
    n_samples: int = 24,
    opacity: float = 0.9,
    chunk: int = 128,
) -> torch.Tensor:
    """Composite one stroke per canvas onto a batch of canvases (B, 3, H, W)."""
    B, _, H, W = canvas.shape
    pts = bezier_points(stroke["p0"], stroke["p1"], stroke["p2"], n_samples)
    if wobble_knots is not None and wobble > 0:
        # Low-frequency "shaky hand" offset along the curve.
        off = F.interpolate(wobble_knots.transpose(1, 2), size=n_samples, mode="linear", align_corners=True)
        pts = pts + wobble * off.transpose(1, 2)
    scale = torch.tensor([W, H], device=canvas.device, dtype=canvas.dtype)
    pts_px = pts * scale
    radius_px = stroke["width"] * W * 0.5
    softness = max(0.5, W / 128.0)

    alphas = [
        _stroke_alpha(pts_px[i : i + chunk], radius_px[i : i + chunk], H, W, softness)
        for i in range(0, B, chunk)
    ]
    alpha = torch.cat(alphas, 0)
    if grain is not None:
        alpha = alpha * grain.reshape(1, H * W)
    alpha = (opacity * alpha).view(B, 1, H, W)
    return canvas * (1 - alpha) + stroke["color"][:, :, None, None] * alpha


def blank_canvas(batch: int, res: int, device="cpu") -> torch.Tensor:
    return torch.ones(batch, 3, res, res, device=device)


def apply_action(
    canvas: torch.Tensor,
    action: torch.Tensor,
    grain: torch.Tensor | None,
    motor_noise: float = 0.02,
    wobble: float = 0.01,
    snap_colors: bool = True,
    generator: torch.Generator | None = None,
):
    """One environment step of drawing: add motor noise, decode, render.

    Returns the new canvas and the stroke dict actually drawn (including the
    wobble knots), which is enough to re-render it at any resolution later.
    """
    B = action.shape[0]
    if motor_noise > 0:
        action = action + motor_noise * torch.randn(action.shape, device=action.device, generator=generator)
    stroke = decode_actions(action, snap_colors=snap_colors)
    knots = torch.randn(B, N_WOBBLE_KNOTS, 2, device=action.device, generator=generator)
    stroke["knots"] = knots
    canvas = render_stroke(canvas, stroke, knots, wobble, grain)
    return canvas, stroke


def rerender(strokes: list[dict], res: int, wobble: float = 0.01, grain_seed: int = 0, device="cpu"):
    """Replay a list of recorded strokes at a new resolution.

    Returns a list of canvases, one per stroke (for stroke-by-stroke animation).
    """
    grain = make_grain(res, grain_seed, device)
    B = strokes[0]["p0"].shape[0]
    canvas = blank_canvas(B, res, device)
    frames = []
    for s in strokes:
        s = {k: v.to(device) for k, v in s.items()}
        canvas = render_stroke(canvas, s, s.get("knots"), wobble, grain, n_samples=48)
        frames.append(canvas)
    return frames
