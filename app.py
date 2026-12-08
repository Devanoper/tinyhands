"""TinyHands demo: type anything, watch a reinforcement-learning agent scribble it.

Run locally:   python app.py   (set TINYHANDS_CKPT to choose a checkpoint)
Hugging Face:  push this repo to a Gradio Space with checkpoints/tinyhands.pt
"""
import os

import gradio as gr
import torch

from tinyhands.drawers import draw_policy
from tinyhands.prompts import HELDOUT_PROMPTS, TRAIN_PROMPTS
from tinyhands.renderer import rerender
from tinyhands.utils import to_pil, load_policy

CKPT = os.environ.get("TINYHANDS_CKPT", "checkpoints/tinyhands.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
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


with gr.Blocks(title="TinyHands") as demo:
    gr.Markdown(
        "# 🖍️ TinyHands\n"
        "A reinforcement-learning agent that learned to draw like a toddler. It has a crayon, "
        f"{cfg['n_strokes']} strokes, shaky hands, and a reward from CLIP. Nobody showed it a single drawing.\n\n"
        f"**Trained on:** {', '.join(p.split(' ', 1)[1] for p in TRAIN_PROMPTS)}. "
        f"**Try something it never saw:** {', '.join(p.split(' ', 1)[1] for p in HELDOUT_PROMPTS)}."
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="What should it draw?", value="a house")
            shaky = gr.Slider(0, 3, value=1, step=0.1, label="Shaky hands")
            seed = gr.Number(value=0, label="Seed", precision=0)
            btn = gr.Button("Draw!", variant="primary")
            gr.Examples([["a sun"], ["a cat"], ["a smiley face"], ["a dog"], ["a rocket"]], [prompt])
        with gr.Column(scale=1):
            img = gr.Image(label="Canvas", type="pil", height=384)
            status = gr.Markdown()
    btn.click(draw, [prompt, shaky, seed], [img, status])
    prompt.submit(draw, [prompt, shaky, seed], [img, status])

if __name__ == "__main__":
    demo.launch()
