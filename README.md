# Mario-DDQN

A Double Deep Q-Network (DDQN) implementation from scratch for **Super Mario Bros** using **PyTorch** and **Gymnasium**.

This project trains an AI agent to play Super Mario Bros by learning through interaction with the environment using Deep Reinforcement Learning.

---

## Features

- Double Deep Q-Network (DDQN)
- Experience Replay Buffer
- Target Network
- ε-Greedy Exploration
- Frame Skipping
- Frame Stacking
- Grayscale Observation
- Image Resizing (84×84)
- CNN-based Q-Network
- Model Saving & Loading
- Gameplay Testing with OpenCV Rendering

---

## Tech Stack

- Python
- PyTorch
- Gymnasium
- gym-super-mario-bros
- NES-Py
- OpenCV
- NumPy

---

## Project Structure

```
Mario-DDQN/
│
├── agent.py
├── mario_env.py
├── model.py
├── play.py
├── replay_buffer.py
├── train.py
├── wrappers.py
├── mario_ddqn.pt
└── README.md
```

---

## Model Architecture

Input:
- 4 Stacked Frames (84 × 84)

Neural Network:

- Conv2D (32 filters)
- ReLU
- Conv2D (64 filters)
- ReLU
- Conv2D (64 filters)
- ReLU
- Flatten
- Linear (3136 → 512)
- ReLU
- Linear (512 → Action Space)

---

## Hyperparameters

| Parameter | Value |
|-----------|------:|
| Episodes | 5000 |
| Batch Size | 32 |
| Replay Buffer | 100000 |
| Gamma | 0.99 |
| Learning Rate | 0.00025 |
| Target Update | 10000 Steps |
| Initial Epsilon | 1.0 |
| Minimum Epsilon | 0.1 |

---

## Training

Run:

```bash
python train.py
```

The trained model is saved as:

```
mario_ddqn.pt
```

---

##  Testing

Run:

```bash
python play.py
```

The trained agent plays the game using the learned policy.

---

## Concepts Implemented

- Deep Reinforcement Learning
- Double DQN
- Bellman Equation
- Experience Replay
- CNN Feature Extraction
- Target Network Synchronization
- ε-Greedy Policy
- Q-Learning

---


##  Author

**Dhruv**

GitHub: https://github.com/Dhruv05-hue