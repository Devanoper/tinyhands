"""Evaluate drawings with a judge the agent never trained against.

The training reward is one (or two) CLIP models. If the agent is "hacking" the
reward, its drawings will score well with the training CLIP but will not be
recognised by a *different* network. So we report, per method and per split:

  train_acc   - zero-shot top-1 accuracy of the training CLIP over all 25 labels
  judge_acc   - same, for a held-out CLIP backbone (default ViT-B-16 / LAION-2B)
  hack_gap    - train_acc - judge_acc (big gap = reward hacking)

and save galleries plus a "hall of hacks": drawings the training CLIP is sure
about but the held-out judge gets wrong.

python -m tinyhands.evaluate --checkpoint runs/robust/best.pt --methods random policy gradopt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .drawers import draw_gradopt, draw_policy, draw_random
from .prompts import ALL_PROMPTS, HELDOUT_PROMPTS, TRAIN_PROMPTS, short
from .reward import CLIPReward, parse_model_spec
from .utils import load_policy, save_grid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--methods", nargs="+", default=["random", "policy", "gradopt"])
    p.add_argument("--judge", default="ViT-B-16:laion2b_s34b_b88k")
    p.add_argument("--n-per-prompt", type=int, default=4)
    p.add_argument("--gradopt-steps", type=int, default=250)
    p.add_argument("--gradopt-batch", type=int, default=8, help="lower this if you run out of GPU memory")
    p.add_argument("--limit", type=int, default=None,
                   help="draw only N evenly spaced drawings per split (e.g. to time slow methods)")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    dev = torch.device(args.device)

    agent, cfg, _ = load_policy(args.checkpoint, dev, load_encoder=False)
    out = Path(args.out or Path(args.checkpoint).parent / "eval")
    out.mkdir(parents=True, exist_ok=True)
    n_strokes, res = cfg["n_strokes"], cfg["res"]

    # training-time CLIP (first ensemble member) over all 25 labels
    tname, tpre = parse_model_spec(cfg["clip_models"][0])
    train_clip = CLIPReward(ALL_PROMPTS, tname, tpre, n_aug=0, device=dev,
                            center=cfg.get("center_prompt_emb", False))
    policy_emb_all = train_clip.policy_embed(ALL_PROMPTS)
    jname, jpre = parse_model_spec(args.judge)
    judge = CLIPReward(ALL_PROMPTS, jname, jpre, n_aug=0, device=dev)

    # gradopt optimises the full training reward (ensemble + aug), like the agent did
    from .reward import make_reward
    train_reward = make_reward(cfg["reward"], ALL_PROMPTS, device=dev, n_aug=max(cfg["n_aug"], 1),
                               mode=cfg["reward_mode"], clip_models=cfg["clip_models"],
                               center=cfg.get("center_prompt_emb", False))

    results = {}
    hacks = []
    for split, prompts in (("train", TRAIN_PROMPTS), ("heldout", HELDOUT_PROMPTS)):
        labels = [p for p in prompts for _ in range(args.n_per_prompt)]
        if args.limit and args.limit < len(labels):
            step = len(labels) / args.limit
            labels = [labels[int(i * step)] for i in range(args.limit)]
        idx = torch.tensor([ALL_PROMPTS.index(p) for p in labels], device=dev)
        for method in args.methods:
            print(f"[eval] {method} / {split} ({len(labels)} drawings)")
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if method == "random":
                canv, _ = draw_random(len(labels), n_strokes, res, dev, seed=1)
            elif method == "policy":
                emb = policy_emb_all[idx]
                canv, _ = draw_policy(agent, emb, n_strokes, res, cfg["motor_noise"], cfg["wobble"],
                                      deterministic=False, seed=1)
            elif method == "gradopt":
                canv = draw_gradopt(train_reward, idx, n_strokes, res, steps=args.gradopt_steps,
                                    batch_size=args.gradopt_batch).detach()
            else:
                raise ValueError(method)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            sec_per_drawing = (time.perf_counter() - t0) / len(labels)

            with torch.no_grad():
                tl, jl = train_clip.logits(canv), judge.logits(canv)
                tp, jp = tl.softmax(-1), jl.softmax(-1)
                t_ok = tl.argmax(-1) == idx
                j_ok = jl.argmax(-1) == idx
                cos = (train_clip.encode_image(canv) * train_clip.text_emb[idx]).sum(-1)
            r = {
                "train_score": 100 * cos.mean().item(),
                "train_acc": t_ok.float().mean().item(),
                "judge_acc": j_ok.float().mean().item(),
                "judge_p_correct": jp.gather(1, idx[:, None]).mean().item(),
                "n_drawings": len(labels),
                "sec_per_drawing": sec_per_drawing,
            }
            r["hack_gap"] = r["train_acc"] - r["judge_acc"]
            results[f"{method}/{split}"] = r
            print("   ", {k: round(v, 4) for k, v in r.items()})

            save_grid(canv, out / f"gallery_{method}_{split}.png",
                      [f"{short(l)} {'(ok)' if ok else '(x)'}" for l, ok in zip(labels, j_ok.tolist())],
                      nrow=args.n_per_prompt * 2)
            conf = tp.gather(1, idx[:, None])[:, 0]
            for i in torch.nonzero(t_ok & ~j_ok).flatten().tolist():
                guess = ALL_PROMPTS[int(jl[i].argmax())]
                hacks.append((conf[i].item(), canv[i].cpu(), f"{method}\n{short(labels[i])} -> {short(guess)}"))

    (out / "results.json").write_text(json.dumps(results, indent=2))
    lines = ["| method | split | n | train CLIP score | train CLIP acc | held-out judge acc | hack gap | sec/drawing |",
             "|---|---|---|---|---|---|---|---|"]
    for k, r in results.items():
        m, s = k.split("/")
        lines.append(f"| {m} | {s} | {r['n_drawings']} | {r['train_score']:.1f} | {r['train_acc']:.0%} | "
                     f"{r['judge_acc']:.0%} | {r['hack_gap']:+.0%} | {r['sec_per_drawing']:.4f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if hacks:
        hacks.sort(key=lambda h: -h[0])
        top = hacks[:16]
        save_grid(torch.stack([h[1] for h in top]), out / "hall_of_hacks.png", [h[2] for h in top], nrow=4, tile=160)
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
