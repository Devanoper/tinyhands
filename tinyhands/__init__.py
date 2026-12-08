"""TinyHands: a GPU-batched RL environment where an agent learns to draw like a toddler."""
from gymnasium.envs.registration import register

from .env import TinyHandsGymEnv, TinyHandsVecEnv

__version__ = "0.1.0"

register(id="TinyHands-v0", entry_point="tinyhands.env:TinyHandsGymEnv", kwargs={"reward": "clip-ensemble"})
register(id="TinyHandsShapes-v0", entry_point="tinyhands.env:TinyHandsGymEnv", kwargs={"reward": "shapes"})
