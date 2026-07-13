from mario_env import create_mario_env
from agent import MarioAgent
from tqdm import tqdm

import torch


# ---------------- Hyperparameters ----------------

ACTION_DIM = 6
REPLAY_CAPACITY = 100000
BATCH_SIZE = 32
GAMMA = 0.99
LEARNING_RATE = 0.00025

EPISODES = 5000
TARGET_UPDATE = 10000

EPSILON = 1.0
EPSILON_MIN = 0.1
EPSILON_DECAY = 0.999995


# ---------------- Training ----------------

def train():

    env = create_mario_env()

    agent = MarioAgent(
        action_dim=ACTION_DIM,
        replay_capacity=REPLAY_CAPACITY,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        learning_rate=LEARNING_RATE
    )

    epsilon = EPSILON
    step_count = 0
    best_reward = float("-inf")

    for episode in tqdm(range(EPISODES), desc="Training"):

        state, _ = env.reset()

        done = False

        episode_reward = 0

        while not done:

            # Select Action
            action = agent.select_action(
                state,
                epsilon
            )

            # Environment Step
            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            # Store Experience
            agent.remember(
                state,
                action,
                reward,
                next_state,
                done
            )

            # Train
            loss = agent.train_step()

            # Update State
            state = next_state

            episode_reward += reward

            step_count += 1

            # Update Target Network
            if step_count % TARGET_UPDATE == 0:
                agent.update_target_network()

            # Epsilon Decay
            epsilon = max(
                EPSILON_MIN,
                epsilon * EPSILON_DECAY
            )

        # Save Model Every 100 Episodes
        if episode_reward > best_reward:

            best_reward = episode_reward

            torch.save(
                agent.online_net.state_dict(),
                "best_model.pt"
            )

        print( f" New Best Reward: {best_reward:.2f}")
            

        # Print Progress
        print(
            f"Episode: {episode + 1} | "
            f"Reward: {episode_reward:.2f} | "
            f"Epsilon: {epsilon:.3f}"
        )

    env.close()


# ---------------- Main ----------------

if __name__ == "__main__":
    train()