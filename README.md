# TinyHands

**An RL environment where an agent learns to draw like a toddler.** It has one crayon, 12 strokes, shaky hands, and a reward from CLIP. It is never shown a single drawing.

<p align="center"><img src="assets/drawing.gif" width="90%"></p>

> A 1.2M-parameter policy learns to draw 20 concepts (sun, house, tree, fish, ...) from a CLIP reward alone. A *different* CLIP model, which the agent never trained against, recognises **73%** of its drawings, against **3%** for random strokes. It does **not** yet generalise to words it never trained on (see [Failure #2](#failure-2-no-zero-shot-generalisation)).

**[Project page](https://devanoper.github.io/tinyhands/)** · **[Live demo](https://huggingface.co/spaces/Devansh303/tinyhands)** · **[Results](#results)** · **[What I learned](#what-i-learned)**

---

## What's in it

| | |
|---|---|
| **GPU-batched, differentiable renderer** | Strokes are quadratic Bézier curves, drawn as soft lines straight into PyTorch tensors. Thousands of environments step in one GPU call, with no CPU canvas and no Python loop over envs. The same renderer is differentiable, which powers the gradient baseline. |
| **Prompt-conditioned policy** | The prompt's CLIP text embedding modulates a CoordConv CNN through FiLM, so **one policy draws all 20 training prompts**. (It does not yet transfer to unseen prompts; see Failure #2.) |
| **Reward shaping that keeps the same best policy** | Per-stroke reward = Φ(s′) − Φ(s), with Φ = CLIP similarity. This is potential-based shaping (Ng et al., 1999): with γ = 1 the return telescopes to Φ(final) − Φ(blank), so every stroke gets feedback but the optimal policy is unchanged. A unit test checks this. |
| **Reward hacking, measured** | Agents are trained against one CLIP and graded by a **different** one (ViT-B-16 / LAION-2B). The gap between the two is the *hack gap*. I compare a naive reward (one CLIP, no augmentation) with a robust one (two-CLIP ensemble, random-view augmentation). Result: the gap was +25% vs +23%, so the robust reward did not measurably help here, and the mistakes are semantic ("sun" read as "spider"), not adversarial. |
| **PPO vs GRPO** | Advantages from a learned critic (PPO + GAE) are compared with GRPO's critic-free baseline: the average return of 8 rollouts of the same prompt. At the same budget, GRPO was clearly worse (23% vs 43% judge accuracy). |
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

| method | prompts | train-CLIP acc | **held-out judge acc** | hack gap | sec / drawing |
|---|---|---|---|---|---|
| random strokes | train | 5% | 3% | +2% | 0.004 |
| direct gradient optimisation (CLIPDraw-style), robust reward | train | 100% | 98-99% | +1-2% | ~32 |
| direct gradient optimisation, naive reward | train | 100% | 95% | +5% | n/a |
| PPO, naive reward (Kaggle preset) | train | 95% | 70% | +25% | 0.005 |
| **PPO, robust reward (Kaggle preset)** | train | 96% | **73%** | +23% | 0.013 |
| PPO, robust reward (laptop preset) | train | 69% | 43% | +27% | 0.010 |
| GRPO, robust reward (laptop preset) | train | 39% | 23% | +17% | 0.003 |
| random strokes | unseen | 3% | 10% | -8% | 0.004 |
| direct gradient optimisation | unseen | n/a | n/a | n/a | n/a: optimises each drawing with the prompt at test time |
| PPO, naive reward | unseen | 9% | 9% | 0% | 0.009 |
| PPO, robust reward (Kaggle preset) | unseen | 24% | 25% | -1% | 0.009 |
| PPO, robust reward (laptop preset) | unseen | 11% | 20% | -9% | 0.007 |
| GRPO, robust reward (laptop preset) | unseen | 6% | 9% | -2% | 0.004 |

*Accuracy = zero-shot top-1 over all 25 labels (chance = 4%). Hack gap = train-CLIP acc − held-out acc. Random and PPO rows: 16 drawings per prompt (320 train, 80 unseen), from `runs/*/eval16`. Gradient-optimisation rows: 80 train drawings (4 per prompt) from `runs/*/eval`, using each run's own reward; its sec/drawing comes from a separate 8-drawing timing run. "Unseen" has only 5 prompts, and its 25% is mostly a judge artefact (see Failure #2). One training seed per row, so differences of a few points are within noise. Timings were measured on an RTX 3050 Laptop GPU while a training job shared it, so absolute times are pessimistic. Kaggle-preset runs used 192 environments and 1,500 iterations on a T4; the laptop preset used 48 environments and 2,500 iterations.*

Direct gradient optimisation is a per-drawing upper bound: it re-optimises all 12 strokes for each drawing against the reward, with the prompt known at test time, and takes about 32 s per drawing. The PPO policy is a cheap learned replacement for that loop: one forward pass per stroke, about 0.01 s per drawing (roughly 3,000x faster), at the price of a lower score (73% vs 98-99% on the independent judge).

<p align="center"><img src="assets/training.gif" width="90%"><br><em>The same 8 prompts over training: scribbles → suns.</em></p>

### Failure #1: the agent learned to ignore the prompt

<p align="center"><img src="docs/assets/failure_prompt_collapse.png" width="95%"><br><em>Iteration 500 of the first run: the same drawing for every prompt.</em></p>

The first reward was plain CLIP similarity to *"a crayon drawing of {prompt}, drawn by a small child"*. The training score went up, but every prompt got the same purple zigzag and green blob. All 20 prompts share most of their text, so most of the similarity comes from "crayon drawing by a child". One generic crayon picture scores reasonably well for all of them, and the policy found it.

**Fix:** (1) A contrastive reward: similarity to the target prompt *minus the mean similarity to all prompts*. Summed over prompts this is exactly zero, so a generic drawing earns nothing (a unit test checks this). (2) The policy receives prompt embeddings *centred* on the mean training prompt, because the raw embeddings have cosine similarity of about 0.9 to each other. (3) A new `prompt_acc` metric (CLIP top-1 accuracy over the 20 training prompts, logged every iteration) makes this failure visible within minutes. Chance level is 5%.

### Failure #2: no zero-shot generalisation

The policy takes a CLIP text embedding as input, so in principle any prompt works. In practice, 20 training prompts teach a lookup table, not language. On the 5 held-out prompts (dog, rocket, ice cream cone, airplane, spider) the Kaggle robust policy scores 25% on the independent judge, which looks like some transfer. It isn't. Per prompt:

| held-out prompt | policy | random strokes |
|---|---|---|
| spider | 100% | 44% |
| rocket | 19% | 0% |
| airplane | 12% | 6% |
| dog | 0% | 0% |
| ice cream cone | 0% | 0% |

The judge answers "spider" for 63 of the policy's 80 held-out drawings, and for 27 of 80 random scribbles. "Spider" is simply its default label for a tangled mess, so a policy that draws a tangled mess for every unseen word scores 100% on "spider". Rocket (3 of 16) and airplane (2 of 16) are too few hits to call. The naive run scores 9% and the laptop run 20%, both at the random-stroke level. The demo reflects this: unseen words mostly produce scribbles.

**Next step:** train on 100+ QuickDraw category names. With only 20 prompts the policy can memorise one drawing per prompt. With many more, the cheapest solution should become mapping the embedding to a drawing.

### Hall of hacks

<p align="center"><img src="docs/assets/hall_of_hacks_robust_kaggle.png" width="48%"> <img src="docs/assets/hall_of_hacks_naive.png" width="48%"><br><em>Left: robust reward. Right: naive reward. Drawings the training CLIP got right and the held-out judge got wrong. Caption: true prompt → judge's guess.</em></p>

I expected the naive run to produce adversarial noise that fools one CLIP and not the other. It didn't. Both runs make the same kind of mistake: the drawing is a reasonable picture, and the judge reads it as something nearby.
- **Sun → spider.** A fan of long yellow rays is a sun to the training CLIP and spider legs to the judge. This is the most common hack in both runs.
- **Cat → spider / dog / boat.** A dark curved stroke (the cat's tail) or a black body with legs.
- **Smiley face → spider / snowman / cloud.** One or two black arcs.
- **Apple → flower, tree → flower, car → umbrella.** Red blobs, green fans, red arcs.
- **Heart → rainbow / spider / bird** (naive run). A multicoloured red and purple fan.

## What I learned

1. **The first agent learned nothing about the prompts.** With plain CLIP similarity, the training score rose while all 20 prompts got the same drawing, because most of the prompt text is shared. Subtracting the mean similarity over prompts and centring the policy's prompt embeddings fixed it. `prompt_acc` rose from 5% to about 98% (Failure #1).
2. **The policy learned a real, cheap version of the task.** 73% judge accuracy against 3% for random strokes, at about 0.01 s per drawing, versus 98-99% at about 32 s per drawing for per-drawing gradient optimisation. The policy is a fast approximation of the optimiser, not a better one.
3. **The robust reward did not measurably reduce the hack gap for PPO.** Naive (single CLIP, no augmentation): 70% judge accuracy, gap +25%. Robust (two-model ensemble, augmentation): 73%, gap +23%. That is a few points on 20 prompts and one seed each, so I can't call it a difference. The robust run was about 6x slower per iteration (about 20 s against 3 s on a T4). For gradient optimisation the direction was the same and larger (judge 95% with the naive reward, 98-99% with the robust one), but that's 80 drawings per run.
4. **The hacks are semantic, not adversarial.** The drawings are recognisable pictures that a second CLIP reads as something nearby (sun → spider). The 12-stroke soft renderer is plausibly too limited to produce adversarial noise. I haven't tested that explanation, so treat it as a hypothesis.
5. **Gradient optimisation did not "hack" more than RL.** Its gap is +1% to +5%, against +23% to +27% for the policies.
6. **Twenty prompts do not make a language model.** Held-out accuracy is at the random-stroke level, and the one number that looked better (spider, 100%) is a judge artefact (Failure #2).
7. **GRPO, with a critic-free baseline, was clearly worse than PPO at the same budget.** On the laptop preset (same reward, 48 environments, 2,500 iterations), GRPO ended at 39% training-CLIP accuracy and 23% judge accuracy, against 69% and 43% for PPO. With 48 environments and groups of 8, each GRPO update sees only 6 distinct prompts, where PPO sees a prompt per environment. That's my guess for the gap, and I haven't tested it (larger groups, or more environments, would). It's one seed, but the gap is large and `prompt_acc` was still climbing slowly at the end.

## Reproduce

```bash
pip install -e ".[demo,log,dev]"
pytest                                                         # 13 tests, offline, ~1 min
python -m tinyhands.train --preset smoke                       # CPU sanity check on shapes, ~13 min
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
app.py          Gradio demo, plus the endpoints the project page calls: strip (draws unseen words) and judge (guesses visitors' drawings)
scripts/
  export_site.py  exports drawings, judge verdicts and charts for the project page
docs/           the project page (static, served by GitHub Pages)
```

## References
Ng, Harada & Russell (1999), *Policy invariance under reward transformations* · Schulman et al. (2017), *PPO* · Shao et al. (2024), *DeepSeekMath* (GRPO) · Radford et al. (2021), *CLIP* · Frans et al. (2021), *CLIPDraw* · Huang et al. (2019), *Learning to Paint* · Ganin et al. (2018), *SPIRAL* · Perez et al. (2018), *FiLM* · Liu et al. (2018), *CoordConv* · Ha & Eck (2017), *Sketch-RNN / QuickDraw*
