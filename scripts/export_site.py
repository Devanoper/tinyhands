"""Export everything the static site in docs/ needs from a trained checkpoint.

    python scripts/export_site.py --checkpoint runs/robust/best.pt

Writes (all under docs/):
  data/drawings.json       20 prompts x 4 attempts, each with the independent judge's verdict
  data/runs.json           learning curves + final eval numbers for the runs shown in the charts
  strips/<slug>_<k>.webp   stroke-by-stroke frames of one drawing, side by side (blank + 12 strokes)
  thumbs/<slug>.webp       final frame of attempt 0, for the index grid
  og.png                   1200x630 social preview

Attempt 0 uses the policy's mean action (cleanest). Attempts 1-3 sample actions, so they vary.
The judge's verdict is stored for every attempt, right or wrong.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from tinyhands.drawers import draw_policy
from tinyhands.prompts import ALL_PROMPTS, TRAIN_PROMPTS, short
from tinyhands.renderer import rerender
from tinyhands.reward import CLIPReward, parse_model_spec
from tinyhands.utils import load_policy, to_pil

FRAME = 256          # px per frame in the strips
THUMB = 192
ATTEMPTS = 4
PAPER = (245, 242, 235)

# runs shown in the learning-curve chart: (key, label, directory)
RUNS = [
    ("robust", "PPO, robust reward", "runs/robust"),
    ("naive", "PPO, naive reward", "runs/naive"),
    ("laptop", "PPO, robust (smaller budget)", "runs/robust_laptop"),
    ("grpo", "GRPO, robust (smaller budget)", "runs/grpo"),
]


def slug(prompt: str) -> str:
    return short(prompt).replace(" ", "-")


def smooth(xs, w=20):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - w + 1)
        out.append(sum(xs[lo : i + 1]) / (i + 1 - lo))
    return out


def export_drawings(args, out: Path):
    dev = torch.device(args.device)
    agent, cfg, _ = load_policy(args.checkpoint, dev, load_encoder=False)
    tname, tpre = parse_model_spec(cfg["clip_models"][0])
    train_clip = CLIPReward(ALL_PROMPTS, tname, tpre, n_aug=0, device=dev, center=cfg.get("center_prompt_emb", False))
    jname, jpre = parse_model_spec("ViT-B-16:laion2b_s34b_b88k")
    judge = CLIPReward(ALL_PROMPTS, jname, jpre, n_aug=0, device=dev)
    emb = train_clip.policy_embed(TRAIN_PROMPTS).to(dev)
    idx = torch.tensor([ALL_PROMPTS.index(p) for p in TRAIN_PROMPTS], device=dev)

    (out / "strips").mkdir(parents=True, exist_ok=True)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)

    items = [{"id": i + 1, "prompt": short(p), "slug": slug(p), "attempts": []} for i, p in enumerate(TRAIN_PROMPTS)]
    n_strokes, res = cfg["n_strokes"], cfg["res"]
    for k in range(ATTEMPTS):
        canvas, strokes = draw_policy(agent, emb, n_strokes, res, cfg["motor_noise"], cfg["wobble"],
                                      deterministic=(k == 0), seed=k)
        with torch.no_grad():
            probs = judge.logits(canvas).softmax(-1)
        frames = rerender(strokes, FRAME, cfg["wobble"], device=dev)
        blank = torch.ones_like(frames[0])
        frames = [blank] + frames
        for b, item in enumerate(items):
            strip = Image.new("RGB", (FRAME * len(frames), FRAME), PAPER)
            for f, fr in enumerate(frames):
                strip.paste(to_pil(fr[b], FRAME), (f * FRAME, 0))
            name = f"{item['slug']}_{k}.webp"
            strip.save(out / "strips" / name, quality=80, method=6)
            guess = int(probs[b].argmax())
            item["attempts"].append({
                "strip": f"strips/{name}",
                "frames": len(frames),
                "judge_guess": short(ALL_PROMPTS[guess]),
                "judge_ok": guess == int(idx[b]),
                "judge_p": round(float(probs[b, idx[b]]), 3),
                "mode": "mean action" if k == 0 else "sampled",
            })
            if k == 0:
                to_pil(frames[-1][b], THUMB).save(out / "thumbs" / f"{item['slug']}.webp", quality=84, method=6)
    ok = sum(a["judge_ok"] for it in items for a in it["attempts"])
    meta = {"checkpoint": str(args.checkpoint), "n_strokes": n_strokes, "frame": FRAME,
            "judge": "ViT-B-16 / LAION-2B", "judge_ok": ok, "judge_total": len(items) * ATTEMPTS}
    (out / "data" / "drawings.json").write_text(json.dumps({"meta": meta, "items": items}, indent=1), encoding="utf-8")
    print(f"drawings: {meta['judge_ok']}/{meta['judge_total']} judged correct")


def export_runs(out: Path):
    series = []
    for key, label, d in RUNS:
        rows = list(csv.DictReader(open(Path(d) / "metrics.csv", encoding="utf-8")))
        steps = [float(r["env_steps"]) / 1e6 for r in rows]
        acc = smooth([float(r["prompt_acc"]) for r in rows], 20)
        keep = list(range(0, len(rows), 10)) + [len(rows) - 1]
        series.append({"key": key, "label": label,
                       "points": [[round(steps[i], 3), round(acc[i], 4)] for i in keep]})
    # final numbers from the 16-per-prompt evals (train split, policy)
    final = []
    for key, label, d in [("random", "Random strokes", "runs/robust"), ("grpo", "GRPO, smaller budget", "runs/grpo"),
                          ("laptop", "PPO, smaller budget", "runs/robust_laptop"),
                          ("naive", "PPO, naive reward", "runs/naive"), ("robust", "PPO, robust reward", "runs/robust")]:
        r = json.load(open(Path(d) / "eval16" / "results.json", encoding="utf-8"))
        rec = r["random/train"] if key == "random" else r["policy/train"]
        final.append({"key": key, "label": label, "judge_acc": round(rec["judge_acc"], 3),
                      "train_acc": round(rec["train_acc"], 3), "n": rec["n_drawings"]})
    # gradient optimisation upper bound: 80 drawings from the original eval of the robust run
    g = json.load(open("runs/robust/eval/results.json", encoding="utf-8"))["gradopt/train"]
    final.append({"key": "gradopt", "label": "Gradient optimisation (per drawing)",
                  "judge_acc": round(g["judge_acc"], 3), "train_acc": round(g["train_acc"], 3), "n": 80})
    (out / "data" / "runs.json").write_text(json.dumps({"curves": series, "final": final}, indent=1), encoding="utf-8")
    print("runs.json written")
    return final


def export_og(out: Path, final: list[dict]):
    W, H = 1200, 630
    # layout: headline on the left, 2x2 grid of drawings on the right
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    grid = ["sun", "house", "tree", "fish"]
    t, g = 250, 18
    gx, gy = W - 40 - 2 * t - g, (H - 2 * t - g) // 2
    for n, name in enumerate(grid):
        im = Image.open(out / "thumbs" / f"{name}.webp").convert("RGB").resize((t, t))
        img.paste(im, (gx + (n % 2) * (t + g), gy + (n // 2) * (t + g)))
        d.rectangle([gx + (n % 2) * (t + g), gy + (n // 2) * (t + g),
                     gx + (n % 2) * (t + g) + t, gy + (n // 2) * (t + g) + t], outline=(29, 27, 24), width=2)
    try:
        big = ImageFont.truetype("georgia.ttf", 50)
        mono = ImageFont.truetype("consola.ttf", 20)
    except OSError:
        big = mono = ImageFont.load_default()
    ink, soft = (29, 27, 24), (110, 104, 96)
    d.text((48, 56), "TINYHANDS", font=mono, fill=ink)
    for n, line in enumerate(["An agent that learned", "to draw from a reward,", "never from a drawing."]):
        d.text((48, 190 + n * 72), line, font=big, fill=ink)
    d.text((48, 470), "1.2M parameters / 12 crayon strokes", font=mono, fill=soft)
    acc = {r["key"]: round(100 * r["judge_acc"]) for r in final}
    d.text((48, 502), f"{acc['robust']}% recognised by a second CLIP", font=mono, fill=soft)
    d.text((48, 534), f"vs {acc['random']}% for random strokes", font=mono, fill=soft)
    img.save(out / "og.png", optimize=True)
    print("og.png written")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="runs/robust/best.pt")
    p.add_argument("--out", default="docs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = Path(args.out)
    export_drawings(args, out)
    final = export_runs(out)
    export_og(out, final)


if __name__ == "__main__":
    main()
