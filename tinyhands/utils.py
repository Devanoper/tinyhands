from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .agent import Agent


def to_pil(canvas: torch.Tensor, size: int | None = None) -> Image.Image:
    arr = (canvas.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if size and img.size[0] != size:
        img = img.resize((size, size), Image.BICUBIC)
    return img


NL = "\n"


def make_grid(canvases: torch.Tensor, labels: list[str] | None = None, nrow: int = 8, tile: int = 128) -> Image.Image:
    """Tile canvases into one image. Labels may contain "\n" for multi-line captions;
    each line is cut to what fits under a tile (about 6 px per character)."""
    n = canvases.shape[0]
    ncol = min(nrow, n)
    nrows = math.ceil(n / ncol)
    line_h = 12
    n_lines = max((l.count(NL) + 1 for l in labels), default=1) if labels else 0
    pad, text_h = 6, (4 + line_h * n_lines if labels else 0)
    max_chars = max(8, tile // 6)
    W = ncol * (tile + pad) + pad
    H = nrows * (tile + text_h + pad) + pad
    grid = Image.new("RGB", (W, H), (245, 242, 235))
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    for i in range(n):
        r, c = divmod(i, ncol)
        x, y = pad + c * (tile + pad), pad + r * (tile + text_h + pad)
        grid.paste(to_pil(canvases[i], tile), (x, y))
        if labels:
            text = NL.join(line[:max_chars] for line in labels[i].split(NL))
            draw.multiline_text((x + 2, y + tile + 2), text, fill=(60, 60, 60), font=font, spacing=2)
    return grid


def save_grid(canvases, path, labels=None, nrow=8, tile=128):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    make_grid(canvases, labels, nrow, tile).save(path)


def save_checkpoint(path, agent: Agent, config: dict, extra: dict | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"agent": agent.state_dict(), "agent_config": agent.config, "config": config, **(extra or {})}, path)


def load_policy(path, device="cpu", load_encoder: bool = True):
    """Load a trained policy and the text encoder it was trained with.

    Returns (agent, config, encoder). The encoder turns any prompt string into
    the embedding the policy expects, which is what makes zero-shot prompts work.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = Agent(**ckpt["agent_config"]).to(device)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    cfg = ckpt["config"]
    encoder = None
    if load_encoder:
        from .prompts import TRAIN_PROMPTS
        from .reward import CLIPReward, ShapesReward, parse_model_spec

        if cfg["reward"] == "shapes":
            encoder = ShapesReward(res=cfg["res"], device=device)
        else:
            name, pre = parse_model_spec(cfg["clip_models"][0])
            encoder = CLIPReward(TRAIN_PROMPTS, name, pre, n_aug=0, device=device,
                                 center=cfg.get("center_prompt_emb", False))
    return agent, cfg, encoder
