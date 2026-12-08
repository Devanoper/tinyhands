# 🖍️ TinyHands

**An RL environment where an agent learns to draw like a toddler.** It has one crayon, 12 strokes, shaky hands, and a reward from CLIP. It is never shown a single drawing.

<!-- After training, replace with your own: python -m tinyhands.make_gif strokes ... -->
<p align="center"><img src="assets/drawing.gif" width="90%"></p>

> Type "a house" and a 1M-parameter policy picks crayon strokes one at a time until CLIP thinks the page shows a house. Type "a rocket", a word it never trained on, and it still tries.

**[Live demo](https://huggingface.co/spaces/YOUR_USERNAME/tinyhands)** · **[Training report](#results)** · **[Write-up](#what-i-learned)**

---

## Why this is interesting

| | |
|---|---|
| **GPU-batched, differentiable renderer** | Strokes are quadratic Bézier curves, drawn as soft lines straight into PyTorch tensors. Thousands of environments step in one GPU call, with no CPU canvas and no Python loop over envs. The same renderer is differentiable, which powers the gradient baseline. |
| **Prompt-conditioned policy** | The prompt's CLIP text embedding modulates a CoordConv CNN through FiLM, so **one policy draws every prompt**, including prompts it never saw during training. |
| **Reward shaping that keeps the same best policy** | Per-stroke reward = Φ(s′) − Φ(s), with Φ = CLIP similarity. This is potential-based shaping (Ng et al., 1999): with γ = 1 the return telescopes to Φ(final) − Φ(blank), so every stroke gets feedback but the optimal policy is unchanged. A unit test checks this. |
| **Reward hacking, measured** | Agents are trained against one CLIP and graded by a **different** one (ViT-B-16 / LAION-2B). The gap between the two is the *hack gap*. I train a naive agent, show it gaming the reward, then reduce the gap with an ensemble of judges and augmentation. |
| **PPO vs GRPO** | Advantages from a learned critic (PPO + GAE) are compared with GRPO's critic-free baseline: the average return of 8 rollouts of the same prompt. |
| **Toddler style from constraints** | The style isn't added afterwards. It comes from motor noise on every action, a low-frequency "wobble" along each stroke, a 10-crayon palette, and a 12-stroke budget. |
| **A standard Gymnasium environment** | `gym.make("TinyHands-v0")` passes Gymnasium's `check_env`. You can plug in Stable-Baselines3 or any other agent. |

## The environment

```
observation  canvas (3×64×64) · prompt embedding (512) · progress (strokes used / budget)
action       10 floats in [-1, 1]: start xy · control xy · end xy · width · colour (snapped to crayon palette)
dynamics     action + motor noise  →  Bézier stroke + wobble  →  alpha-composite with paper grain
reward       Φ(s′) − Φ(s),   Φ = 100 · [cos(img, txt(prompt)) − mean_p cos(img, txt(p))]   (contrastive, see below)
horizon      12 strokes
```

```python
import gymnasium as gym, tinyhands
env = gym.make("TinyHands-v0")                    # CLIP reward (downloads weights)
env = gym.make("TinyHandsShapes-v0")              # offline sanity task: circle / cross / square / triangle
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

For training, use the batched `TinyHandsVecEnv` directly. All environments are one tensor on the GPU.

**Sanity check first.** Before spending GPU hours on CLIP, the same PPO loop is trained on an offline task with a known answer: draw a circle, cross, square or triangle (`--preset smoke`, about 13 min on a laptop CPU). If the agent can't learn this, the bug is in the RL loop, not the reward model.

<p align="center"><img src="assets/shapes_sanity.gif" width="70%"></p>

## Results

<!-- Fill in from runs/*/eval/results.md -->

| method | prompts | train-CLIP acc | **held-out judge acc** | hack gap |
|---|---|---|---|---|
| random strokes | train | | | |
| direct gradient optimisation (CLIPDraw-style) | train | | | |
| PPO, naive reward | train | | | |
| PPO, robust reward | train | | | |
| PPO, robust reward | **unseen** | | | |
| GRPO, robust reward | train | | | |

*Accuracy = zero-shot top-1 over all 25 labels. Hack gap = train-CLIP acc − held-out acc.*

<p align="center"><img src="assets/training.gif" width="90%"><br><em>The same 8 prompts over training: scribbles → suns.</em></p>

### Failure #1: the agent learned to ignore the prompt

<p align="center"><img src="assets/failure_prompt_collapse.png" width="95%"><br><em>Iteration 500 of the first run: the same drawing for every prompt.</em></p>

The first reward was plain CLIP similarity to *"a crayon drawing of {prompt}, drawn by a small child"*. The training score went up, but every prompt got the same purple zigzag and green blob. All 20 prompts share most of their text, so most of the similarity comes from "crayon drawing by a child". One generic crayon picture scores reasonably well for all of them, and the policy found it.

**Fix:** (1) A contrastive reward: similarity to the target prompt *minus the mean similarity to all prompts*. Summed over prompts this is exactly zero, so a generic drawing earns nothing (a unit test checks this). (2) The policy receives prompt embeddings *centred* on the mean training prompt, because the raw embeddings have cosine similarity of about 0.9 to each other. (3) A new `prompt_acc` metric (CLIP top-1 accuracy over the 20 training prompts, logged every iteration) makes this failure visible within minutes. Chance level is 5%.

### Hall of hacks
<!-- runs/naive/eval/hall_of_hacks.png -->
Drawings the training CLIP is confident about but the held-out judge gets wrong. These come from the naive run.

## What I learned
<!-- 3–5 bullet points, honest. Examples of the kind of thing worth writing:
- Direct optimisation reaches a higher training reward than RL, but most of it is adversarial: its hack gap is X.
- Averaging the reward over random affine views cut the hack gap from X to Y at a cost of Z% training reward.
- GRPO matched PPO with no critic but needed G× more rollouts per update.
- The shaped reward made a large difference: with terminal-only reward, learning was N× slower. -->

## Reproduce

```bash
pip install -e ".[demo,log,dev]"
pytest                                                         # 12 tests, offline, ~1 min
python -m tinyhands.train --preset smoke                       # CPU sanity check on shapes, ~5 min
python -m tinyhands.train --preset laptop --run-name robust    # RTX 3050 4GB
python -m tinyhands.train --preset colab  --run-name robust    # Colab / Kaggle T4
python -m tinyhands.train --preset colab  --reward clip --n-aug 0 --run-name naive
python -m tinyhands.train --preset colab  --adv-estimator grpo --run-name grpo
python -m tinyhands.evaluate --checkpoint runs/robust/best.pt
python -m tinyhands.make_gif strokes  --checkpoint runs/robust/best.pt
python -m tinyhands.make_gif progress --run runs/robust
TINYHANDS_CKPT=runs/robust/best.pt python app.py
```

Or open `notebooks/train_colab_kaggle.ipynb` on Colab or Kaggle.

## Layout

```
tinyhands/
  renderer.py   batched differentiable Bézier crayon renderer, motor noise, re-render at any resolution
  reward.py     CLIP / ensemble / contrastive rewards, augmentation, offline shapes task
  env.py        TinyHandsVecEnv (GPU batch) + Gymnasium wrapper
  agent.py      CoordConv CNN + FiLM text conditioning actor-critic
  train.py      PPO (GAE or GRPO advantages), CleanRL-style single file
  drawers.py    policy / random / gradient-optimisation drawers
  evaluate.py   held-out-judge evaluation, galleries, hall of hacks
  make_gif.py   stroke-by-stroke and training-progress GIFs
app.py          Gradio demo
```

## References
Ng, Harada & Russell (1999), *Policy invariance under reward transformations* · Schulman et al. (2017), *PPO* · Shao et al. (2024), *DeepSeekMath* (GRPO) · Radford et al. (2021), *CLIP* · Frans et al. (2021), *CLIPDraw* · Huang et al. (2019), *Learning to Paint* · Ganin et al. (2018), *SPIRAL* · Perez et al. (2018), *FiLM* · Liu et al. (2018), *CoordConv* · Ha & Eck (2017), *Sketch-RNN / QuickDraw*
