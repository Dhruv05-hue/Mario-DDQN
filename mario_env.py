import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import FrameStackObservation



from wrappers import (
    GrayScaleObservation,
    ResizeObservation,
    FrameSkip,
)

def create_mario_env(render_mode="rgb_array"):

    env = gym_super_mario_bros.make(
        "SuperMarioBros-1-1-v0",
         render_mode=render_mode
    )

    env = JoypadSpace(
        env,
        SIMPLE_MOVEMENT
    )

    env = GrayScaleObservation(env)

    env = ResizeObservation(env)

    env = FrameSkip(env, skip=4)

    env = FrameStackObservation(env, 4)

    return env