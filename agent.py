import random

import torch
import torch.nn as nn
import torch.optim as optim

from model import MarioNet
from replay_buffer import ReplayBuffer


class MarioAgent:

    def __init__(
        self,
        action_dim,
        replay_capacity,
        batch_size,
        gamma,
        learning_rate
    ):

        # ---------------- Hyperparameters ----------------

        self.action_dim = action_dim
        self.batch_size = batch_size
        self.gamma = gamma

        # ---------------- Device ----------------

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ---------------- Networks ----------------

        self.online_net = MarioNet(action_dim).to(self.device)
        self.target_net = MarioNet(action_dim).to(self.device)

        # Copy Online Network → Target Network
        self.target_net.load_state_dict(
            self.online_net.state_dict()
        )

        self.target_net.eval()

        # ---------------- Replay Buffer ----------------

        self.memory = ReplayBuffer(replay_capacity)

        # ---------------- Optimizer ----------------

        self.optimizer = optim.Adam(
            self.online_net.parameters(),
            lr=learning_rate
        )

        # ---------------- Loss Function ----------------

        self.loss_fn = nn.SmoothL1Loss()

    # =====================================================
    # Select Action (ε-Greedy)
    # =====================================================

    def select_action(self, state, epsilon):

        # Convert numpy array to tensor
        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ) / 255.0

        # Explore
        if random.random() < epsilon:
            return random.randrange(self.action_dim)

        # Exploit
        state = state.unsqueeze(0)

        with torch.no_grad():

            q_values = self.online_net(state)

            action = torch.argmax(q_values).item()

        return action

    # =====================================================
    # Store Experience
    # =====================================================

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        state = torch.as_tensor(
            state,
            dtype=torch.float32
        )

        next_state = torch.as_tensor(
            next_state,
            dtype=torch.float32
        )

        self.memory.add(
            state,
            action,
            reward,
            next_state,
            done
        )

    # =====================================================
    # Train DDQN
    # =====================================================

    def train_step(self):

        # Wait until enough experiences exist
        if len(self.memory) < self.batch_size:
            return None

        # Sample Mini Batch
        batch = self.memory.sample(self.batch_size)

        # Separate Experiences
        states, actions, rewards, next_states, dones = zip(*batch)

        # ---------------- Convert To Tensors ----------------

        states = (
            torch.stack(states)
            .float()
            .to(self.device)
        ) / 255.0

        next_states = (
            torch.stack(next_states)
            .float()
            .to(self.device)
        ) / 255.0

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        # ---------------- Current Q ----------------

        current_q = self.online_net(states)

        current_q = current_q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # ---------------- Future Q (Double DQN) ----------------

        with torch.no_grad():

            # Online Network chooses action
            next_actions = self.online_net(
                next_states
            ).argmax(dim=1)

            # Target Network evaluates action
            target_q = self.target_net(
                next_states
            )

            future_q = target_q.gather(
                1,
                next_actions.unsqueeze(1)
            ).squeeze(1)

        # ---------------- Bellman Target ----------------

        target = rewards + (
            1 - dones
        ) * self.gamma * future_q

        # ---------------- Loss ----------------

        loss = self.loss_fn(
            current_q,
            target
        )

        # ---------------- Backpropagation ----------------

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.online_net.parameters(),
            max_norm=10
        )

        self.optimizer.step()

        return loss.item()

    # =====================================================
    # Synchronize Target Network
    # =====================================================

    def update_target_network(self):

        self.target_net.load_state_dict(
            self.online_net.state_dict()
        )

        self.target_net.eval()