"""Reward models.

The environment only needs a *potential* Phi(canvas, prompt). The per-step
reward is Phi(s') - Phi(s), i.e. potential-based shaping (Ng, Harada & Russell
1999). With gamma = 1 and a fixed horizon the episode return telescopes to
Phi(final) - Phi(blank): the agent gets dense feedback for every stroke, but the
optimal policy is unchanged, it is still "make the final drawing score well".
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .prompts import TEMPLATE

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def random_augment(x: torch.Tensor, n_aug: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """n_aug random affine views of each image (rotate, zoom, shift), padded with
    white paper. Averaging the reward over views stops the agent from winning
    with pixel-exact adversarial patterns that only fool one exact framing."""
    B = x.shape[0]
    xr = x.repeat(n_aug, 1, 1, 1)
    N = xr.shape[0]
    r = torch.rand(N, 4, device=x.device, generator=generator) * 2 - 1
    ang = r[:, 0] * 0.2
    s = 1.0 + r[:, 1] * 0.12
    tx, ty = r[:, 2] * 0.08, r[:, 3] * 0.08
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(xr.shape), align_corners=False)
    return 1.0 - F.grid_sample(1.0 - xr, grid, padding_mode="zeros", align_corners=False)


class RewardModel(torch.nn.Module):
    """Interface: prompts, text_emb (P, D), policy_emb (P, D') and potential(canvas, prompt_idx)."""

    prompts: list[str]
    text_emb: torch.Tensor
    policy_emb: torch.Tensor

    def potential(self, canvas, prompt_idx, augment=True):  # pragma: no cover
        raise NotImplementedError

    def embed_text(self, prompts: list[str]) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class CLIPReward(RewardModel):
    """Phi = scale * cos(CLIP_image(canvas), CLIP_text(template(prompt))).

    mode="contrast": similarity to the target prompt MINUS the mean similarity
                     to all training prompts (default). The shared part of the
                     prompts ("a crayon drawing of ..., drawn by a small child")
                     cancels out, so a generic crayon picture that is vaguely
                     similar to every prompt earns nothing. Plain "cos" let the
                     first agent collapse to one drawing for every prompt.
    mode="cos"     : plain similarity to the target prompt.
    mode="logprob" : log-probability of the target among all prompts.

    The policy is given a *centred* prompt embedding: the CLIP text embedding
    minus the mean embedding of the training prompts, renormalised. Raw
    embeddings of different prompts have cosine ~0.9 to each other (shared
    template), which makes them hard for the policy to tell apart.
    """

    def __init__(
        self,
        prompts: list[str],
        model_name: str = "ViT-B-32",
        pretrained: str | None = "openai",
        template: str = TEMPLATE,
        n_aug: int = 2,
        scale: float = 100.0,
        mode: str = "contrast",
        device="cpu",
        precision: str = "auto",
        seed: int = 0,
        center: bool = True,
    ):
        super().__init__()
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
        model.eval().requires_grad_(False)
        if precision == "fp16" or (precision == "auto" and str(device).startswith("cuda")):
            model = model.half()
        self.model = model
        self.dtype = next(model.parameters()).dtype
        self.tokenizer = open_clip.get_tokenizer(model_name)
        size = model.visual.image_size
        self.image_size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        self.model_name, self.pretrained = model_name, pretrained
        self.template, self.n_aug, self.scale, self.mode = template, n_aug, scale, mode
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.prompts = list(prompts)
        self.register_buffer("text_emb", self.embed_text(self.prompts), persistent=False)
        from .prompts import TRAIN_PROMPTS
        self.center = center
        self.register_buffer("policy_center", self.embed_text(TRAIN_PROMPTS).mean(0), persistent=False)
        self.register_buffer("policy_emb", self.policy_embed(self.prompts), persistent=False)

    @torch.no_grad()
    def policy_embed(self, prompts: list[str]) -> torch.Tensor:
        """Prompt embedding fed to the policy (centred on the training prompts)."""
        e = self.embed_text(prompts)
        return F.normalize(e - self.policy_center, dim=-1) if self.center else e

    @torch.no_grad()
    def embed_text(self, prompts: list[str]) -> torch.Tensor:
        toks = self.tokenizer([self.template.format(p) for p in prompts]).to(self.device)
        f = self.model.encode_text(toks).float()
        return F.normalize(f, dim=-1)

    def encode_image(self, canvas: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(canvas, size=self.image_size, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - CLIP_MEAN.to(x.device)) / CLIP_STD.to(x.device)
        f = self.model.encode_image(x.to(self.dtype)).float()
        return F.normalize(f, dim=-1)

    def _views(self, canvas, augment):
        if augment and self.n_aug > 0:
            return random_augment(canvas, self.n_aug, self.generator), self.n_aug
        return canvas, 1

    def potential(self, canvas, prompt_idx, augment=True):
        B = canvas.shape[0]
        x, k = self._views(canvas, augment)
        f = self.encode_image(x).view(k, B, -1)
        if self.mode == "cos":
            cos = (f * self.text_emb[prompt_idx][None]).sum(-1)
            return self.scale * cos.mean(0)
        if self.mode == "contrast":
            sims = f @ self.text_emb.T  # (k, B, P)
            target = sims.gather(-1, prompt_idx.view(1, B, 1).expand(k, B, 1))[..., 0]
            return self.scale * (target - sims.mean(-1)).mean(0)
        if self.mode == "logprob":
            logits = 100.0 * f @ self.text_emb.T  # (k, B, P)
            logp = logits.log_softmax(-1).gather(-1, prompt_idx.view(1, B, 1).expand(k, B, 1))[..., 0]
            return logp.mean(0)
        raise ValueError(self.mode)

    @torch.no_grad()
    def logits(self, canvas, text_emb: torch.Tensor | None = None):
        """Zero-shot classification logits over text_emb (default: self.prompts)."""
        te = self.text_emb if text_emb is None else text_emb
        return 100.0 * self.encode_image(canvas) @ te.T


class EnsembleReward(RewardModel):
    """Average potential over several reward models (e.g. two CLIP backbones).
    An adversarial scribble that fools one network rarely fools another."""

    def __init__(self, members: list[RewardModel]):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.prompts = members[0].prompts
        self.register_buffer("text_emb", members[0].text_emb, persistent=False)
        self.register_buffer("policy_emb", members[0].policy_emb, persistent=False)

    def embed_text(self, prompts):
        return self.members[0].embed_text(prompts)

    def policy_embed(self, prompts):
        return self.members[0].policy_embed(prompts)

    def logits(self, canvas, text_emb=None):
        return self.members[0].logits(canvas, text_emb)

    def potential(self, canvas, prompt_idx, augment=True):
        return torch.stack([m.potential(canvas, prompt_idx, augment) for m in self.members]).mean(0)


class ShapesReward(RewardModel):
    """Sanity-check task with no neural network: draw a circle, cross, square
    or triangle to match a target image. Phi = scale * (ink on target - 0.25 * ink off target).

    If PPO cannot solve this, something is wrong with the RL loop, not CLIP.
    It also lets the tests run offline in seconds."""

    SHAPES = ["a circle", "a cross", "a square", "a triangle"]

    def __init__(self, res: int = 64, scale: float = 10.0, device="cpu", embed_dim: int = 16, **_):
        super().__init__()
        self.prompts = list(self.SHAPES)
        self.scale = scale
        self.register_buffer("targets", self._make_targets(res).to(device), persistent=False)
        g = torch.Generator().manual_seed(1234)
        emb = F.normalize(torch.randn(len(self.prompts), embed_dim, generator=g), dim=-1)
        self.register_buffer("text_emb", emb.to(device), persistent=False)
        self.register_buffer("policy_emb", emb.to(device), persistent=False)

    @staticmethod
    def _seg_dist(px, py, ax, ay, bx, by):
        abx, aby = bx - ax, by - ay
        t = (((px - ax) * abx + (py - ay) * aby) / (abx**2 + aby**2)).clamp(0, 1)
        return ((px - ax - t * abx) ** 2 + (py - ay - t * aby) ** 2).sqrt()

    def _make_targets(self, res):
        c = (torch.arange(res) + 0.5) / res
        py, px = torch.meshgrid(c, c, indexing="ij")
        w = 0.035

        def poly(pts):
            d = torch.stack([self._seg_dist(px, py, *pts[i], *pts[(i + 1) % len(pts)]) for i in range(len(pts))]).min(0).values
            return d

        circle = ((px - 0.5) ** 2 + (py - 0.5) ** 2).sqrt().sub(0.3).abs()
        cross = torch.minimum(self._seg_dist(px, py, 0.2, 0.2, 0.8, 0.8), self._seg_dist(px, py, 0.8, 0.2, 0.2, 0.8))
        square = poly([(0.22, 0.22), (0.78, 0.22), (0.78, 0.78), (0.22, 0.78)])
        tri = poly([(0.5, 0.18), (0.82, 0.78), (0.18, 0.78)])
        ink = torch.stack([(d < w).float() for d in (circle, cross, square, tri)])  # (4,H,W)
        return (1.0 - ink)[:, None].expand(-1, 3, -1, -1).clone()

    def embed_text(self, prompts):
        idx = [self.prompts.index(p) for p in prompts]
        return self.text_emb[idx]

    policy_embed = embed_text

    def potential(self, canvas, prompt_idx, augment=True):
        # Ink coverage of the target minus a penalty for ink outside it, normalised
        # so a perfect drawing scores ~scale and a blank page scores 0.
        ink = 1.0 - canvas.min(1).values  # any coloured crayon counts as ink
        tgt = 1.0 - self.targets[prompt_idx][:, 0]
        hit = (ink * tgt).sum((1, 2))
        miss = (ink * (1 - tgt)).sum((1, 2))
        return self.scale * (hit - 0.25 * miss) / tgt.sum((1, 2))


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """'ViT-B-32:openai' -> ('ViT-B-32', 'openai'); 'ViT-B-32:none' -> random weights."""
    name, _, pre = spec.partition(":")
    pre = pre or "openai"
    return name, (None if pre.lower() == "none" else pre)


def make_reward(
    kind: str,
    prompts: list[str],
    device="cpu",
    res: int = 64,
    n_aug: int = 2,
    mode: str = "contrast",
    clip_models: list[str] | None = None,
    seed: int = 0,
    center: bool = True,
) -> RewardModel:
    if kind == "shapes":
        return ShapesReward(res=res, device=device)
    clip_models = clip_models or ["ViT-B-32:openai"]
    if kind == "clip":
        clip_models = clip_models[:1]
    elif kind != "clip-ensemble":
        raise ValueError(f"unknown reward {kind!r}")
    members = []
    for i, spec in enumerate(clip_models):
        name, pre = parse_model_spec(spec)
        members.append(CLIPReward(prompts, name, pre, n_aug=n_aug, mode=mode, device=device, seed=seed + i,
                                  center=center))
    return members[0] if len(members) == 1 else EnsembleReward(members)
