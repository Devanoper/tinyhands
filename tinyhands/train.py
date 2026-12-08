"""PPO training for TinyHands (single file, CleanRL-style, fully on GPU).

Examples
--------
# sanity check, CPU, ~2 min: learn to draw circles / crosses / squares / triangles
python -m tinyhands.train --preset smoke

# laptop RTX 3050 4GB
python -m tinyhands.train --preset laptop --run-name robust

# Colab / Kaggle T4
python -m tinyhands.train --preset colab --run-name robust

# GRPO-style critic-free advantages (8 rollouts per prompt)
python -m tinyhands.train --preset colab --adv-estimator grpo --group-size 8 --run-name grpo

# the "naive" run used to demonstrate reward hacking (one CLIP, no augmentation)
python -m tinyhands.train --preset colab --reward clip --n-aug 0 --run-name naive
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .agent import Agent
from .drawers import draw_policy
from .env import TinyHandsVecEnv
from .prompts import HELDOUT_PROMPTS, SAMPLE_PROMPTS, TRAIN_PROMPTS, short
from .reward import make_reward
from .utils import save_checkpoint, save_grid


@dataclass
class Config:
    run_name: str = "tinyhands"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"
    # environment
    reward: str = "clip-ensemble"  # clip | clip-ensemble | shapes
    clip_models: list = field(default_factory=lambda: ["ViT-B-32:openai", "RN50:openai"])
    reward_mode: str = "contrast"  # contrast | cos | logprob
    center_prompt_emb: bool = True
    n_aug: int = 2
    res: int = 64
    n_strokes: int = 12
    motor_noise: float = 0.02
    wobble: float = 0.01
    stroke_cost: float = 0.0
    # PPO
    num_envs: int = 64
    iters: int = 2000
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 1.0
    gae_lambda: float = 0.95
    update_epochs: int = 4
    num_minibatches: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.05
    hidden: int = 256
    adv_estimator: str = "gae"     # gae (PPO critic) | grpo (group-relative, critic-free)
    group_size: int = 8            # envs per prompt group for grpo
    # logging
    sample_every: int = 50
    save_every: int = 200
    wandb: bool = False


PRESETS = {
    # CPU sanity check on the analytic shapes task (no downloads)
    "smoke": dict(reward="shapes", num_envs=48, iters=200, n_strokes=6, sample_every=50, save_every=100, n_aug=0),
    # RTX 3050 laptop, 4 GB VRAM
    "laptop": dict(num_envs=48, n_aug=2, iters=2500),
    # Colab / Kaggle T4, 16 GB VRAM
    "colab": dict(num_envs=192, n_aug=3, iters=1500),
}


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default=None)
    for f in Config.__dataclass_fields__.values():
        name = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            p.add_argument(name, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        elif f.name == "clip_models":
            p.add_argument(name, nargs="+", default=None)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            p.add_argument(name, type=typ, default=None)
    args = vars(p.parse_args())
    cfg = Config()
    for k, v in PRESETS.get(args.pop("preset") or "", {}).items():
        setattr(cfg, k, v)
    for k, v in args.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def train(cfg: Config):
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if cfg.device == "auto" else cfg.device))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    run_dir = Path(cfg.out_dir) / cfg.run_name
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"[tinyhands] device={device} run_dir={run_dir}")

    prompts = TRAIN_PROMPTS if cfg.reward != "shapes" else None
    reward_model = make_reward(cfg.reward, prompts, device=device, res=cfg.res, n_aug=cfg.n_aug,
                               mode=cfg.reward_mode, clip_models=cfg.clip_models, seed=cfg.seed,
                               center=cfg.center_prompt_emb)
    env = TinyHandsVecEnv(reward_model, cfg.num_envs, cfg.n_strokes, cfg.res, motor_noise=cfg.motor_noise,
                          wobble=cfg.wobble, stroke_cost=cfg.stroke_cost, augment=cfg.n_aug > 0,
                          device=device, seed=cfg.seed)
    agent = Agent(env.embed_dim, hidden=cfg.hidden).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    print(f"[tinyhands] prompts={len(reward_model.prompts)} params={sum(p.numel() for p in agent.parameters())/1e6:.2f}M")

    # fixed prompts for progress grids (+ unseen prompts when the encoder can embed free text)
    sample_prompts = SAMPLE_PROMPTS if cfg.reward != "shapes" else reward_model.prompts
    sample_emb = reward_model.policy_embed(sample_prompts).to(device)
    heldout_emb = reward_model.policy_embed(HELDOUT_PROMPTS).to(device) if cfg.reward != "shapes" else None

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run_dir / "tb"))
    except Exception:
        pass
    if cfg.wandb:
        import wandb
        wandb.init(project="tinyhands", name=cfg.run_name, config=asdict(cfg))
    csv_f = open(run_dir / "metrics.csv", "w", newline="")
    csv_w = None

    T, B = cfg.n_strokes, cfg.num_envs
    if cfg.adv_estimator == "grpo":
        assert B % cfg.group_size == 0, "num_envs must be divisible by group_size"
    batch = T * B
    mb_size = batch // cfg.num_minibatches
    t0 = time.time()
    best = -1e9

    for it in range(1, cfg.iters + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (it - 1) / cfg.iters)

        # ---- rollout: exactly one episode per env -------------------------
        if cfg.adv_estimator == "grpo":
            # GRPO: G rollouts of the same prompt form a group; the group mean is the baseline
            n_groups = B // cfg.group_size
            pool = env.prompt_pool
            gp = pool[torch.randint(len(pool), (n_groups,), device=device)]
            obs = env.reset(gp.repeat_interleave(cfg.group_size))
        else:
            obs = env.reset()
        buf = {k: [] for k in ("canvas", "prompt", "progress", "action", "logp", "value", "reward")}
        for _ in range(T):
            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(obs)
            for k in ("canvas", "prompt", "progress"):
                buf[k].append(obs[k].clone())
            buf["action"].append(action); buf["logp"].append(logp); buf["value"].append(value)
            obs, reward, done, info = env.step(action)
            buf["reward"].append(reward)
        R = {k: torch.stack(v) for k, v in buf.items()}  # (T, B, ...)

        # ---- advantages ------------------------------------------------------
        with torch.no_grad():
            if cfg.adv_estimator == "grpo":
                # outcome-level, group-normalised advantage broadcast to every stroke
                ep_ret = R["reward"].sum(0).view(-1, cfg.group_size)
                g_adv = (ep_ret - ep_ret.mean(1, keepdim=True)) / (ep_ret.std(1, keepdim=True) + 1e-6)
                adv = g_adv.view(1, B).expand(T, B).contiguous()
                ret = R["reward"].flip(0).cumsum(0).flip(0)  # return-to-go; critic still trained for logging
            else:
                # GAE (episode terminates at T, so bootstrap value = 0)
                adv = torch.zeros(T, B, device=device)
                last = torch.zeros(B, device=device)
                for t in reversed(range(T)):
                    next_v = R["value"][t + 1] if t + 1 < T else torch.zeros(B, device=device)
                    delta = R["reward"][t] + cfg.gamma * next_v - R["value"][t]
                    last = delta + cfg.gamma * cfg.gae_lambda * last
                    adv[t] = last
                ret = adv + R["value"]

        flat = {k: v.reshape(batch, *v.shape[2:]) for k, v in R.items()}
        f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)

        # ---- PPO update ----------------------------------------------------
        clipfracs, approx_kl = [], torch.tensor(0.0)
        for epoch in range(cfg.update_epochs):
            perm = torch.randperm(batch, device=device)
            for s in range(0, batch, mb_size):
                mb = perm[s : s + mb_size]
                mobs = {k: flat[k][mb] for k in ("canvas", "prompt", "progress")}
                _, newlogp, entropy, newv = agent.get_action_and_value(mobs, flat["action"][mb])
                logratio = newlogp - flat["logp"][mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                a = f_adv[mb]
                if cfg.adv_estimator == "gae":
                    a = (a - a.mean()) / (a.std() + 1e-8)
                pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                v_loss = 0.5 * ((newv - f_ret[mb]) ** 2).mean()
                loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
            if cfg.target_kl and approx_kl > cfg.target_kl:
                break

        # ---- logging ---------------------------------------------------------
        final = info["final_score"]
        # Does the drawing depend on the prompt? Top-1 accuracy of CLIP over the
        # training prompts (chance = 1/20). Flat at chance = collapsed policy.
        prompt_acc = float("nan")
        if hasattr(reward_model, "logits"):
            with torch.no_grad():
                prompt_acc = (reward_model.logits(info["final_canvas"]).argmax(-1) == info["prompt_idx"]).float().mean().item()
        y, yhat = f_ret, flat["value"]
        ev = (1 - (y - yhat).var() / (y.var() + 1e-8)).item()
        m = {
            "iter": it,
            "env_steps": it * batch,
            "episode_return": R["reward"].sum(0).mean().item(),
            "final_score": final.mean().item(),
            "final_score_p90": final.quantile(0.9).item(),
            "prompt_acc": prompt_acc,
            "pg_loss": pg_loss.item(),
            "v_loss": v_loss.item(),
            "approx_kl": approx_kl.item(),
            "clipfrac": float(np.mean(clipfracs)),
            "explained_var": ev,
            "policy_std": agent.logstd.exp().mean().item(),
            "lr": opt.param_groups[0]["lr"],
            "sps": int(it * batch / (time.time() - t0)),
        }
        if csv_w is None:
            csv_w = csv.DictWriter(csv_f, fieldnames=list(m)); csv_w.writeheader()
        csv_w.writerow(m); csv_f.flush()
        if writer:
            for k, v in m.items():
                if k != "iter":
                    writer.add_scalar(f"train/{k}", v, it)
        if cfg.wandb:
            wandb.log(m, step=it)
        if it % 10 == 0 or it == 1:
            print(f"it {it:5d} | return {m['episode_return']:7.3f} | final {m['final_score']:7.3f} | "
                  f"acc {prompt_acc:5.1%} | kl {m['approx_kl']:.4f} | ev {ev:5.2f} | std {m['policy_std']:.3f} | sps {m['sps']}")

        if it % cfg.sample_every == 0 or it == 1 or it == cfg.iters:
            agent.eval()
            canv, _ = draw_policy(agent, sample_emb, cfg.n_strokes, cfg.res, cfg.motor_noise, cfg.wobble, seed=0)
            save_grid(canv, run_dir / "samples" / f"iter_{it:05d}.png", [short(p) for p in sample_prompts], nrow=8)
            if heldout_emb is not None:
                canv, _ = draw_policy(agent, heldout_emb, cfg.n_strokes, cfg.res, cfg.motor_noise, cfg.wobble, seed=0)
                save_grid(canv, run_dir / "samples" / f"heldout_{it:05d}.png", [short(p) + " (unseen)" for p in HELDOUT_PROMPTS])
            agent.train()

        if it % cfg.save_every == 0 or it == cfg.iters:
            save_checkpoint(run_dir / "last.pt", agent, asdict(cfg), {"iter": it})
            if m["final_score"] > best:
                best = m["final_score"]
                save_checkpoint(run_dir / "best.pt", agent, asdict(cfg), {"iter": it})

    csv_f.close()
    if writer:
        writer.close()
    print(f"[tinyhands] done in {(time.time()-t0)/60:.1f} min -> {run_dir}")
    return run_dir


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
