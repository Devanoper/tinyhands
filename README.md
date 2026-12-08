# 🖍️ TinyHands

**An RL environment where an agent learns to draw like a toddler.** It has one crayon, 12 strokes, shaky hands, and a reward from CLIP. It is never shown a single drawing.

<!-- After training, replace with your own: python -m tinyhands.make_gif strokes ... -->
<p align="center"><img src="assets/drawing.gif" width="90%"></p>

> A 1.2M-parameter policy learns to draw 20 concepts (sun, house, tree, fish, ...) from a CLIP reward alone. A *different* CLIP model, which the agent never trained against, recognises **43%** of its drawings, against **3%** for random strokes. It does **not** yet generalise to words it never trained on (see [Failure #2](#failure-2-no-zero-shot-generalisation)).

**[Live demo](https://huggingface.co/spaces/YOUR_USERNAME/tinyhands)** · **[Training report](#results)** · **[Write-up](#what-i-learned)**

---

## Why this is interesting

| | |
|---|---|
| **GPU-batched, differentiable renderer** | Strokes are quadratic Bézier curves, drawn as soft lines straight into PyTorch tensors. Thousands of environments step in one GPU call, with no CPU canvas and no Python loop over envs. The same renderer is differentiable, which powers the gradient baseline. |
| **Prompt-conditioned policy** | The prompt's CLIP text embedding modulates a CoordConv CNN through FiLM, so **one policy draws all 20 training prompts**. (It does not yet transfer to unseen prompts; see Failure #2.) |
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

<!-- Fill in from runs/*/eval16/results.md -->

| method | prompts | train-CLIP acc | **held-out judge acc** | hack gap | sec / drawing |
|---|---|---|---|---|---|
| random strokes | train | 5% | 3% | +2% | 0.003 |
| direct gradient optimisation (CLIPDraw-style) | train | 100% | 99% | +1% | ~32 |
| PPO, naive reward | train | *pending* | *pending* | *pending* | |
| PPO, robust reward (laptop preset) | train | 69% | **43%** | +27% | 0.010 |
| random strokes | unseen | 3% | 10% | −8% | 0.004 |
| direct gradient optimisation | unseen | n/a | n/a | n/a | n/a: optimises each drawing with the prompt at test time |
| PPO, robust reward (laptop preset) | **unseen** | 11% | 20% | −9% | 0.007 |
| GRPO, robust reward | train | *pending* | *pending* | *pending* | |

*Accuracy = zero-shot top-1 over all 25 labels (chance = 4%). Hack gap = train-CLIP acc − held-out acc. Random, PPO: 16 drawings per prompt (320 train, 80 unseen), from `runs/robust_laptop/eval16`. Gradient optimisation: 80 train drawings from `eval` (4 per prompt); the sec/drawing figure comes from a separate 8-drawing timing run. "Unseen" has only 5 prompts, so those rows are noisy. Timings were measured on an RTX 3050 Laptop GPU while a second training job shared it, so absolute times are pessimistic.*

Direct gradient optimisation is a per-drawing upper bound: it re-optimises all 12 strokes for each drawing against the reward, with the prompt known at test time, and takes about 32 s per drawing. The PPO policy is a cheap learned replacement for that loop: one forward pass per stroke, about 0.01 s per drawing (roughly 3,000× faster), at the price of a lower score (43% vs 99% on the independent judge).

<p align="center"><img src="assets/training.gif" width="90%"><br><em>The same 8 prompts over training: scribbles → suns.</em></p>

### Failure #1: the agent learned to ignore the prompt

<p align="center"><img src="assets/failure_prompt_collapse.png" width="95%"><br><em>Iteration 500 of the first run: the same drawing for every prompt.</em></p>

The first reward was plain CLIP similarity to *"a crayon drawing of {prompt}, drawn by a small child"*. The training score went up, but every prompt got the same purple zigzag and green blob. All 20 prompts share most of their text, so most of the similarity comes from "crayon drawing by a child". One generic crayon picture scores reasonably well for all of them, and the policy found it.

**Fix:** (1) A contrastive reward: similarity to the target prompt *minus the mean similarity to all prompts*. Summed over prompts this is exactly zero, so a generic drawing earns nothing (a unit test checks this). (2) The policy receives prompt embeddings *centred* on the mean training prompt, because the raw embeddings have cosine similarity of about 0.9 to each other. (3) A new `prompt_acc` metric (CLIP top-1 accuracy over the 20 training prompts, logged every iteration) makes this failure visible within minutes. Chance level is 5%.

### Failure #2: no zero-shot generalisation

The policy takes a CLIP text embedding as input, so in principle any prompt works. In practice, 20 training prompts teach a lookup table, not language. On the 5 held-out prompts (dog, rocket, ice cream cone, airplane, spider) the policy's drawings are recognised by the independent judge 20% of the time. Random strokes score 10% on the same prompts, because the judge tends to guess these labels for scribbles. With only 5 prompts that gap is within noise, so there is no evidence that the policy transfers. The demo reflects this: unseen words mostly produce scribbles.

**Next step:** train on 100+ QuickDraw category names. With only 20 prompts the policy can memorise one drawing per prompt. With many more, the cheapest solution should become mapping the embedding to a drawing.

### Hall of hacks

<p align="center"><img src="assets/hall_of_hacks_robust.png" width="75%"><br><em>PPO, robust reward (laptop preset): drawings the training CLIP got right and the held-out judge got wrong. Caption: true prompt → judge's guess.</em></p>

The hacks that remain are mostly "reasonable mistakes" about the shape, not adversarial noise:
- **Sun → spider / butterfly.** A yellow fan of long strokes is a sun to the training CLIP and eight spider legs to the judge.
- **House → mountain / star / dog.** The roof triangle alone is enough for the training CLIP, but the judge sees a mountain or a star.
- **Cloud → cat / bird / airplane.** A light-blue blob is a cloud to one model and almost any animal or airplane to the other.
- **Heart → spider, cat → spider.** A big red arc (heart) or a dark curved stroke (cat tail) sends the judge to "spider".

The naive-reward run (no augmentation, single CLIP) is still to come, and its hall of hacks should look more adversarial.

## What I learned

1. **The first agent learned nothing about the prompts.** With plain CLIP similarity, the training score rose while all 20 prompts got the same drawing, because most of the prompt text is shared. Subtracting the mean similarity over prompts and centring the policy's prompt embeddings fixed it; `prompt_acc` rose from 5% to about 70% (Failure #1).
2. **The policy learned a real, cheap version of the task.** 43% judge accuracy against 3% for random strokes, at about 0.01 s per drawing, versus 99% at about 32 s per drawing for per-drawing gradient optimisation. The policy is a fast approximation of the optimiser, not a better one.
3. **Gradient optimisation did not "hack" more than RL here.** Its hack gap is +1%, against +27% for the policy. The renderer is soft and low-dimensional (12 Bézier strokes), so it's plausibly hard to produce adversarial noise there. I haven't tested that explanation, so treat it as a hypothesis.
4. **Twenty prompts do not make a language model.** Held-out accuracy is near the random-stroke baseline (Failure #2).
5. *Pending:* PPO vs GRPO (run in progress), and naive vs robust reward (hack gap with and without augmentation and the ensemble).

## Reproduce

```bash
pip install -e ".[demo,log,dev]"
pytest                                                         # 13 tests, offline, ~1 min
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
