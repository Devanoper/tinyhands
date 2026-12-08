"""TinyHands demo: pick one of 20 prompts, watch a reinforcement-learning agent scribble it.

Run locally:   python app.py   (set TINYHANDS_CKPT to choose a checkpoint)
Hugging Face:  deployed at https://huggingface.co/spaces/Devansh303/tinyhands (needs checkpoints/tinyhands.pt)
"""
import base64
import io
import os

import gradio as gr
import torch
from PIL import Image

try:  # on Hugging Face ZeroGPU Spaces a GPU function must be declared
    import spaces
    gpu = spaces.GPU(duration=30)
except ImportError:
    def gpu(fn):
        return fn

from tinyhands.drawers import draw_policy
from tinyhands.prompts import TRAIN_PROMPTS
from tinyhands.renderer import rerender
from tinyhands.utils import to_pil, load_policy

CKPT = os.environ.get("TINYHANDS_CKPT", "checkpoints/tinyhands.pt")
# The policy is tiny, so Spaces (ZeroGPU has no GPU at import time) run it on CPU.
DEVICE = "cpu" if os.environ.get("SPACE_ID") else ("cuda" if torch.cuda.is_available() else "cpu")
agent, cfg, encoder = load_policy(CKPT, DEVICE)


def draw(prompt, shakiness, seed):
    prompt = prompt.strip() or "a sun"
    if not prompt.lower().startswith(("a ", "an ", "the ")):
        prompt = "a " + prompt
    emb = encoder.policy_embed([prompt]).to(DEVICE)
    _, strokes = draw_policy(agent, emb, cfg["n_strokes"], cfg["res"], motor_noise=cfg["motor_noise"] * shakiness,
                             wobble=cfg["wobble"] * shakiness, deterministic=False, seed=int(seed))
    for i, frame in enumerate(rerender(strokes, 384, cfg["wobble"] * shakiness)):
        yield to_pil(frame[0]), f"stroke {i + 1} / {len(strokes)}"


@gpu
def _zerogpu_probe():
    """ZeroGPU refuses to start a Space with no GPU function. The policy is tiny and runs on CPU, so this
    is never called; the real endpoints stay undecorated and do not spend a visitor's GPU quota."""
    return 0


FRAME = 256


def strip(prompt: str, shakiness: float = 1.0, seed: int = 0) -> str:
    """Whole drawing as one WebP strip (blank page + one frame per stroke) in a data URL.
    Same layout as docs/strips/*.webp, so the website can replay it on its canvas."""
    prompt = (prompt or "").strip()[:60] or "a sun"
    if not prompt.lower().startswith(("a ", "an ", "the ")):
        prompt = "a " + prompt
    shakiness = min(3.0, max(0.0, float(shakiness)))
    emb = encoder.policy_embed([prompt]).to(DEVICE)
    _, strokes = draw_policy(agent, emb, cfg["n_strokes"], cfg["res"], motor_noise=cfg["motor_noise"] * shakiness,
                             wobble=cfg["wobble"] * shakiness, deterministic=False, seed=int(seed))
    frames = rerender(strokes, FRAME, cfg["wobble"] * shakiness)
    sheet = Image.new("RGB", (FRAME * (len(frames) + 1), FRAME), (255, 255, 255))
    for i, fr in enumerate(frames):
        sheet.paste(to_pil(fr[0], FRAME), ((i + 1) * FRAME, 0))
    buf = io.BytesIO()
    sheet.save(buf, "WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


with gr.Blocks(title="TinyHands") as demo:
    gr.Markdown(
        "# 🖍️ TinyHands\n"
        "A reinforcement-learning agent that learned to draw like a toddler. It has a crayon, "
        f"{cfg['n_strokes']} strokes, shaky hands, and a reward from CLIP. Nobody showed it a single drawing.\n\n"
        f"**It knows these 20 things:** {', '.join(p.split(' ', 1)[1] for p in TRAIN_PROMPTS)}.\n\n"
        "You can type any other word, but it only learned those 20 prompts, so unseen words "
        "mostly produce scribbles (on 5 held-out prompts it was no better than chance)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Dropdown(TRAIN_PROMPTS, value="a house", allow_custom_value=True, label="What should it draw?")
            shaky = gr.Slider(0, 3, value=1, step=0.1, label="Shaky hands")
            seed = gr.Number(value=0, label="Seed", precision=0)
            btn = gr.Button("Draw!", variant="primary")
            gr.Examples([["a sun"], ["a tree"], ["a fish"], ["a smiley face"], ["a cloud"]], [prompt])
        with gr.Column(scale=1):
            img = gr.Image(label="Canvas", type="pil", height=384)
            status = gr.Markdown()
    btn.click(draw, [prompt, shaky, seed], [img, status])
    gr.api(strip, api_name="strip")  # used by the website, which animates the strip itself

if __name__ == "__main__":
    demo.launch()
