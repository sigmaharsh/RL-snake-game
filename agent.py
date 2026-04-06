"""
agent.py — DQN Agent with target network and epsilon-greedy exploration
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import DQN
from replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        state_size: int = 11,
        action_size: int = 3,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_capacity: int = 100_000,
        target_update_freq: int = 500,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.policy_net = DQN(state_size, 256, 128, action_size).to(self.device)
        self.target_net = DQN(state_size, 256, 128, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        self.memory = ReplayBuffer(buffer_capacity)
        self.steps_done = 0
        self.last_loss = 0.0

    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(t)
            return int(q_values.argmax().item())

    # ------------------------------------------------------------------
    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    def train_step(self) -> float:
        if len(self.memory) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        s  = torch.FloatTensor(states).to(self.device)
        a  = torch.LongTensor(actions).to(self.device)
        r  = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d  = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        current_q = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Target Q values (Double DQN style)
        with torch.no_grad():
            # Select action using policy net, evaluate with target net
            next_actions = self.policy_net(ns).argmax(1)
            next_q = self.target_net(ns).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = r + self.gamma * next_q * (1 - d)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.steps_done += 1

        # Update target network
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.last_loss = float(loss.item())
        return self.last_loss

    # ------------------------------------------------------------------
    def save(self, path: str):
        self.policy_net.save(path)

    def load(self, path: str):
        self.policy_net.load(path, self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def get_epsilon(self) -> float:
        return round(self.epsilon, 4)
