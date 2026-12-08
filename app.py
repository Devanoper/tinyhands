"""TinyHands demo: pick one of 20 prompts, watch a reinforcement-learning agent scribble it.

Run locally:   TINYHANDS_CKPT=runs/robust/best.pt python app.py
Hugging Face:  https://huggingface.co/spaces/Devansh303/tinyhands (with checkpoints/tinyhands.pt)
"""
import base64
import io
import json
import os

import gradio as gr
import numpy as np
import torch
from PIL import Image

from tinyhands.drawers import draw_policy
from tinyhands.prompts import ALL_PROMPTS, TRAIN_PROMPTS, short
from tinyhands.renderer import rerender
from tinyhands.reward import CLIPReward, parse_model_spec
from tinyhands.utils import load_policy, to_pil

try:
    import spaces  # only present on Hugging Face ZeroGPU hardware
except ImportError:
    spaces = None

CKPT = os.environ.get("TINYHANDS_CKPT", "checkpoints/tinyhands.pt")
# ZeroGPU has no GPU at import time, and the policy is small enough for CPU anyway.
DEVICE = "cpu" if os.environ.get("SPACE_ID") else ("cuda" if torch.cuda.is_available() else "cpu")
FRAME = 256  # px per frame in the strip, same as docs/strips/*.webp

agent, cfg, encoder = load_policy(CKPT, DEVICE)
# The held-out judge that graded the agent's drawings, over the same 25 labels as the evaluation.
judge = CLIPReward(ALL_PROMPTS, *parse_model_spec("ViT-B-16:laion2b_s34b_b88k"), n_aug=0, device=DEVICE, center=False)

if spaces:
    # ZeroGPU refuses to start a Space without a GPU function. This one is never called, so the
    # real endpoints stay on CPU and don't use up visitors' GPU quota.
    @spaces.GPU(duration=10)
    def _zerogpu_probe():
        return 0


def _strokes(prompt, shakiness, seed):
    prompt = (prompt or "").strip()[:60] or "a sun"
    if not prompt.lower().startswith(("a ", "an ", "the ")):
        prompt = "a " + prompt
    shakiness = min(3.0, max(0.0, float(shakiness)))
    emb = encoder.policy_embed([prompt]).to(DEVICE)
    _, strokes = draw_policy(agent, emb, cfg["n_strokes"], cfg["res"], motor_noise=cfg["motor_noise"] * shakiness,
                             wobble=cfg["wobble"] * shakiness, deterministic=False, seed=int(seed))
    return strokes, cfg["wobble"] * shakiness


def draw(prompt, shakiness, seed):
    strokes, wobble = _strokes(prompt, shakiness, seed)
    for i, frame in enumerate(rerender(strokes, 384, wobble)):
        yield to_pil(frame[0]), f"stroke {i + 1} / {len(strokes)}"


def strip(prompt: str, shakiness: float = 1.0, seed: int = 0) -> str:
    """The whole drawing as one WebP strip (blank page, then one frame per stroke) in a data URL.
    The website replays it on its own canvas."""
    strokes, wobble = _strokes(prompt, shakiness, seed)
    frames = rerender(strokes, FRAME, wobble)
    sheet = Image.new("RGB", (FRAME * (len(frames) + 1), FRAME), (255, 255, 255))
    for i, fr in enumerate(frames):
        sheet.paste(to_pil(fr[0], FRAME), ((i + 1) * FRAME, 0))
    buf = io.BytesIO()
    sheet.save(buf, "WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def guess(image: str) -> str:
    """Ask the judge what a visitor's drawing is. Takes a PNG data URL, returns JSON: the top 5 labels.
    The drawing is shrunk to the agent's 64x64 canvas first, so it is judged exactly like the agent's."""
    head, _, data = (image or "").partition(",")
    if head != "data:image/png;base64" or not data or len(data) > 2_000_000:
        raise gr.Error("expected a PNG data URL")
    im = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGBA")
    page = Image.new("RGBA", im.size, (255, 255, 255, 255))
    page.alpha_composite(im)
    page = page.convert("RGB").resize((cfg["res"], cfg["res"]), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(page, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(DEVICE)
    p = judge.logits(x).softmax(-1)[0]
    top = p.topk(5)
    return json.dumps([{"label": short(ALL_PROMPTS[i]), "p": round(float(v), 4)}
                       for v, i in zip(top.values.tolist(), top.indices.tolist())])


with gr.Blocks(title="TinyHands") as demo:
    gr.Markdown(
        "# TinyHands\n"
        "A reinforcement-learning agent that learned to draw like a toddler. It has a crayon, "
        f"{cfg['n_strokes']} strokes, shaky hands, and a reward from CLIP. Nobody showed it a single drawing.\n\n"
        f"**It learned these 20 words:** {', '.join(short(p) for p in TRAIN_PROMPTS)}.\n\n"
        "You can type any other word, but it does not generalise beyond those 20, so unseen words "
        "mostly come out as scribbles."
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Dropdown(TRAIN_PROMPTS, value="a house", allow_custom_value=True, label="What should it draw?")
            shaky = gr.Slider(0, 3, value=1, step=0.1, label="Shaky hands")
            seed = gr.Number(value=0, label="Seed", precision=0)
            btn = gr.Button("Draw", variant="primary")
            gr.Examples([["a sun"], ["a tree"], ["a fish"], ["a smiley face"], ["a cloud"]], [prompt])
        with gr.Column(scale=1):
            img = gr.Image(label="Canvas", type="pil", height=384)
            status = gr.Markdown()
    btn.click(draw, [prompt, shaky, seed], [img, status])
    gr.api(strip, api_name="strip")   # the website's live drawings
    gr.api(guess, api_name="judge")   # the website's "your turn" canvas

if __name__ == "__main__":
    demo.launch()
