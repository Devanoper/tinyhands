"""Make the README / LinkedIn visuals.

# stroke-by-stroke drawing animation at 256px from a checkpoint
python -m tinyhands.make_gif strokes --checkpoint runs/robust/best.pt --prompts "a tree" "a fish" "a sun" "a house" "a cloud"

# training-progress animation from the sample grids saved during training
python -m tinyhands.make_gif progress --run runs/robust
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from .drawers import draw_policy
from .prompts import short
from .renderer import rerender
from .utils import load_policy, make_grid


def strokes_gif(args):
    dev = torch.device(args.device)
    agent, cfg, enc = load_policy(args.checkpoint, dev)
    emb = enc.policy_embed(args.prompts).to(dev)
    _, strokes = draw_policy(agent, emb, cfg["n_strokes"], cfg["res"], cfg["motor_noise"], cfg["wobble"],
                             deterministic=not args.sample, seed=args.seed)
    frames = rerender(strokes, args.size, cfg["wobble"])
    blank = torch.ones_like(frames[0])
    labels = [short(p) for p in args.prompts]
    imgs = [np.array(make_grid(f, labels, nrow=len(args.prompts), tile=args.size)) for f in [blank] + frames]
    imgs += [imgs[-1]] * 8  # hold the final drawing
    out = Path(args.out or "assets/drawing.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, imgs, duration=0.35, loop=0)
    print(f"wrote {out}")


def progress_gif(args):
    run = Path(args.run)
    files = sorted((run / "samples").glob("iter_*.png"))
    if not files:
        raise SystemExit(f"no samples in {run/'samples'}")
    imgs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        canvas = Image.new("RGB", (im.width, im.height + 22), (245, 242, 235))
        canvas.paste(im, (0, 22))
        ImageDraw.Draw(canvas).text((8, 5), f"training iteration {int(f.stem.split('_')[1])}", fill=(40, 40, 40))
        imgs.append(np.array(canvas))
    imgs += [imgs[-1]] * 6
    out = Path(args.out or "assets/training.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, imgs, duration=0.4, loop=0)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strokes")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--prompts", nargs="+", default=["a tree", "a fish", "a sun", "a house", "a cloud"])
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--sample", action="store_true", help="sample actions instead of using the mean")
    s.add_argument("--out", default=None)
    s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g = sub.add_parser("progress")
    g.add_argument("--run", required=True)
    g.add_argument("--out", default=None)
    args = p.parse_args()
    if args.cmd == "strokes":
        strokes_gif(args)
    else:
        progress_gif(args)


if __name__ == "__main__":
    main()
