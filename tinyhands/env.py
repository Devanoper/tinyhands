"""TinyHands environments.

`TinyHandsVecEnv` is the fast path: N environments living as one batch of
tensors on the GPU. Every env has the same fixed horizon (n_strokes), so all
episodes start and end together and there is no per-env bookkeeping.

`TinyHandsGymEnv` is a standard single-env Gymnasium wrapper around it, so any
off-the-shelf agent (Stable-Baselines3, etc.) can be plugged in.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from .renderer import ACTION_DIM, apply_action, blank_canvas, make_grain
from .reward import RewardModel


class TinyHandsVecEnv:
    def __init__(
        self,
        reward_model: RewardModel,
        num_envs: int = 64,
        n_strokes: int = 12,
        res: int = 64,
        prompt_pool: list[int] | None = None,
        motor_noise: float = 0.02,
        wobble: float = 0.01,
        stroke_cost: float = 0.0,
        snap_colors: bool = True,
        augment: bool = True,
        auto_reset: bool = False,
        record: bool = False,
        device="cpu",
        seed: int = 0,
    ):
        self.reward_model = reward_model
        self.num_envs, self.n_strokes, self.res = num_envs, n_strokes, res
        self.motor_noise, self.wobble, self.stroke_cost = motor_noise, wobble, stroke_cost
        self.snap_colors, self.augment = snap_colors, augment
        self.auto_reset, self.record = auto_reset, record
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.grain = make_grain(res, seed, self.device)
        n_prompts = len(reward_model.prompts)
        self.prompt_pool = torch.tensor(prompt_pool if prompt_pool is not None else range(n_prompts), device=self.device)
        self.embed_dim = reward_model.policy_emb.shape[1]
        self.action_dim = ACTION_DIM
        self.t = 0
        self.strokes: list[dict] = []

    @torch.no_grad()
    def _potential(self, canvas):
        return self.reward_model.potential(canvas, self.prompt_idx, augment=self.augment).float()

    def _obs(self):
        progress = torch.full((self.num_envs, 1), self.t / self.n_strokes, device=self.device)
        return {"canvas": self.canvas, "prompt": self.reward_model.policy_emb[self.prompt_idx], "progress": progress}

    def reset(self, prompt_idx: torch.Tensor | None = None):
        if prompt_idx is None:
            pick = torch.randint(len(self.prompt_pool), (self.num_envs,), device=self.device, generator=self.gen)
            prompt_idx = self.prompt_pool[pick]
        self.prompt_idx = prompt_idx.to(self.device)
        self.canvas = blank_canvas(self.num_envs, self.res, self.device)
        self.t = 0
        self.strokes = []
        self.phi = self._potential(self.canvas)
        self.phi0 = self.phi.clone()
        return self._obs()

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        self.canvas, stroke = apply_action(
            self.canvas, action.to(self.device).float(), self.grain,
            self.motor_noise, self.wobble, self.snap_colors, self.gen,
        )
        if self.record:
            self.strokes.append({k: v.detach().cpu() for k, v in stroke.items()})
        self.t += 1
        phi_new = self._potential(self.canvas)
        reward = phi_new - self.phi - self.stroke_cost  # potential-based shaping, gamma = 1
        self.phi = phi_new
        done = self.t >= self.n_strokes
        info = {}
        if done:
            info = {"final_canvas": self.canvas.clone(), "final_score": phi_new.clone(), "prompt_idx": self.prompt_idx.clone()}
            obs = self.reset() if self.auto_reset else self._obs()
        else:
            obs = self._obs()
        return obs, reward, torch.full((self.num_envs,), done, device=self.device), info


class TinyHandsGymEnv(gym.Env):
    """Single-environment Gymnasium interface.

    Observation: Dict(canvas (3,H,W) float in [0,1], prompt (D,), progress (1,))
    Action: Box(-1, 1, (10,)) = start xy, control xy, end xy, width, rgb.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, reward: str = "shapes", n_strokes: int = 12, res: int = 64, device: str = "cpu",
                 reward_model: RewardModel | None = None, render_mode: str | None = None, **env_kwargs):
        if reward_model is None:
            from .prompts import TRAIN_PROMPTS
            from .reward import make_reward
            reward_model = make_reward(reward, TRAIN_PROMPTS, device=device, res=res)
        self.vec = TinyHandsVecEnv(reward_model, num_envs=1, n_strokes=n_strokes, res=res, device=device, **env_kwargs)
        self.render_mode = render_mode
        D = self.vec.embed_dim
        self.observation_space = gym.spaces.Dict({
            "canvas": gym.spaces.Box(0.0, 1.0, (3, res, res), np.float32),
            "prompt": gym.spaces.Box(-1.0, 1.0, (D,), np.float32),
            "progress": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
        })
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)

    @staticmethod
    def _np(obs):
        return {k: v[0].detach().cpu().numpy().astype(np.float32) for k, v in obs.items()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.vec.gen.manual_seed(seed)
        prompt_idx = None
        if options and "prompt_idx" in options:
            prompt_idx = torch.tensor([options["prompt_idx"]])
        obs = self.vec.reset(prompt_idx)
        return self._np(obs), {"prompt": self.vec.reward_model.prompts[int(self.vec.prompt_idx[0])]}

    def step(self, action):
        a = torch.as_tensor(np.asarray(action, dtype=np.float32)).view(1, -1)
        obs, r, done, info = self.vec.step(a)
        terminated = bool(done[0])
        out_info = {"score": float(info["final_score"][0])} if terminated else {}
        return self._np(obs), float(r[0]), terminated, False, out_info

    def render(self):
        img = self.vec.canvas[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return (img * 255).astype(np.uint8)
