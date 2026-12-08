"""TinyHands demo: pick one of 20 prompts, watch a reinforcement-learning agent scribble it.

Run locally:   python app.py   (set TINYHANDS_CKPT to choose a checkpoint)
Hugging Face:  deployed at https://huggingface.co/spaces/Devansh303/tinyhands (needs checkpoints/tinyhands.pt)
"""
import os

import gradio as gr
import torch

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


@gpu
def draw(prompt, shakiness, seed):
    prompt = prompt.strip() or "a sun"
    if not prompt.lower().startswith(("a ", "an ", "the ")):
        prompt = "a " + prompt
    emb = encoder.policy_embed([prompt]).to(DEVICE)
    _, strokes = draw_policy(agent, emb, cfg["n_strokes"], cfg["res"], motor_noise=cfg["motor_noise"] * shakiness,
                             wobble=cfg["wobble"] * shakiness, deterministic=False, seed=int(seed))
    for i, frame in enumerate(rerender(strokes, 384, cfg["wobble"] * shakiness)):
        yield to_pil(frame[0]), f"stroke {i + 1} / {len(strokes)}"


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

if __name__ == "__main__":
    demo.launch()
