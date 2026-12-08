"""Prompt sets. Categories are drawn from Google QuickDraw so results can be
compared with how real people doodle the same things."""

TEMPLATE = "a crayon drawing of {}, drawn by a small child"

TRAIN_PROMPTS = [
    "a sun", "a house", "a tree", "a cat", "a fish",
    "a flower", "a car", "a star", "a heart", "a smiley face",
    "an apple", "a boat", "a cloud", "a moon", "an umbrella",
    "a snowman", "a bird", "a mountain", "a butterfly", "a rainbow",
]

# Never seen during training: used to test zero-shot generalisation.
HELDOUT_PROMPTS = ["a dog", "a rocket", "an ice cream cone", "an airplane", "a spider"]

ALL_PROMPTS = TRAIN_PROMPTS + HELDOUT_PROMPTS

# Small fixed set used for sample grids during training.
SAMPLE_PROMPTS = ["a sun", "a house", "a tree", "a cat", "a flower", "a smiley face", "a fish", "a rainbow"]


def short(prompt: str) -> str:
    for art in ("a ", "an "):
        if prompt.startswith(art):
            return prompt[len(art):]
    return prompt
