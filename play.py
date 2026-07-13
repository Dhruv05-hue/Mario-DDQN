import cv2
import torch

from mario_env import create_mario_env
from agent import MarioAgent


# ---------------- Hyperparameters ----------------

ACTION_DIM = 6
REPLAY_CAPACITY = 1      # Not used
BATCH_SIZE = 1           # Not used
GAMMA = 0.99             # Not used
LEARNING_RATE = 0.00025  # Not used


# ---------------- Play ----------------

def play():

    # Create Environment
    env = create_mario_env(render_mode="rgb_array")

    # Create a resizable window
    cv2.namedWindow(
        "Mario DDQN",
        cv2.WINDOW_NORMAL
    )

    # Window size
    cv2.resizeWindow(
        "Mario DDQN",
        1024,
        960
    )

    # Move window near the center of the screen
    cv2.moveWindow(
        "Mario DDQN",
        450,
        40
    )

    # Create Agent
    agent = MarioAgent(
        action_dim=ACTION_DIM,
        replay_capacity=REPLAY_CAPACITY,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        learning_rate=LEARNING_RATE
    )

    # Load Trained Model
    torch.load(
    "best_model.pt",
    map_location=agent.device
    )

    agent.online_net.eval()

    # Reset Environment
    state, _ = env.reset()

    done = False
    total_reward = 0

    while not done:

        # Select Best Action
        action = agent.select_action(
            state,
            epsilon=0.10
        )

        # Take Action
        next_state, reward, terminated, truncated, _ = env.step(action)

        # ---------------- Display Frame ----------------

        frame = env.render()

        if frame is not None:

            # RGB -> BGR for OpenCV
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_RGB2BGR
            )

            # Scale image while preserving aspect ratio
            scale = 4

            frame = cv2.resize(
                frame,
                (
                    frame.shape[1] * scale,
                    frame.shape[0] * scale
                ),
                interpolation=cv2.INTER_NEAREST
            )

            cv2.imshow(
                "Mario DDQN",
                frame
            )

            # 30 FPS (looks natural)
            key = cv2.waitKey(33)

            if key == ord("q"):
                break

        # ------------------------------------------------

        done = terminated or truncated

        total_reward += reward

        state = next_state

    print(f"\nTotal Reward: {total_reward:.2f}")

    env.close()

    cv2.destroyAllWindows()


# ---------------- Main ----------------

if __name__ == "__main__":
    play()