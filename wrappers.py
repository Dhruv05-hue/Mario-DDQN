import gymnasium as gym
import cv2
import numpy as np
from nes_py.wrappers import JoypadSpace

class GrayScaleObservation(gym.ObservationWrapper):

    def __init__(self, env):
        super().__init__(env)

        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(240, 256),
            dtype=np.uint8
        )

    def observation(self, observation):
        gray = cv2.cvtColor(
            observation,
            cv2.COLOR_RGB2GRAY
        )

        return gray
    


class ResizeObservation(gym.ObservationWrapper):

    def __init__(self, env):
        super().__init__(env)

        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(84, 84),
            dtype=np.uint8
        )

    def observation(self, observation):
        resized = cv2.resize(
            observation,
            (84, 84),
            interpolation=cv2.INTER_AREA
        )

        return resized
    

    
class FrameSkip(gym.Wrapper):

    def __init__(self, env, skip):
        super().__init__(env)

        self.skip = skip

    def step(self, action):

        total_reward = 0

        for _ in range(self.skip):

            next_state, reward, terminated, truncated, info = self.env.step(action)

            total_reward += reward

            if terminated or truncated:
                break

        return next_state, total_reward, terminated, truncated, info