import torch
import torch.nn as nn
import numpy as np
import random
from collections import deque

# Seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class DQN(nn.Module):
    """
    Deep Q-Network: maps state vectors to Q-values for each action.
    Three fully connected layers with ReLU activations.
    """
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """
    Experience replay buffer storing (state, action, reward, next_state, done) tuples.
    Samples random minibatches to break correlation between consecutive experiences.
    """
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    DQN agent with epsilon-greedy exploration, experience replay,
    and a target network for stable training.
    """
    def __init__(self, state_dim, action_dim,
                 lr=1e-3, gamma=0.99,
                 eps_start=1.0, eps_end=0.05, eps_decay=5000,
                 batch_size=64, target_update=100):

        self.action_dim = action_dim
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.steps = 0

        self.policy_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.loss_history = []

    def select_action(self, state, legal_actions):
        """
        Epsilon-greedy action selection with legal action masking.
        Illegal actions are set to -inf so they are never chosen greedily.
        """
        self.steps += 1
        eps_threshold = self.eps_end + (self.eps - self.eps_end) * \
            np.exp(-self.steps / self.eps_decay)

        if random.random() < eps_threshold:
            return random.choice(legal_actions)

        state_tensor = torch.tensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze()

        # Mask all illegal actions
        mask = torch.full((self.action_dim,), float('-inf'))
        for a in legal_actions:
            mask[a] = 0.0
        q_values = q_values + mask
        return int(q_values.argmax().item())

    def train_step(self):
        """Sample a minibatch and perform one gradient descent step."""
        if len(self.buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.batch_size)

        states = torch.tensor(states)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards)
        next_states = torch.tensor(next_states)
        dones = torch.tensor(dones)

        # Current Q-values
        q_current = self.policy_net(states).gather(
            1, actions.unsqueeze(1)).squeeze()

        # Target Q-values (Bellman equation)
        with torch.no_grad():
            q_next = self.target_net(next_states).max(1)[0]
        q_target = rewards + self.gamma * q_next * (1 - dones)

        loss = nn.MSELoss()(q_current, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.loss_history.append(loss.item())

    def update_target(self):
        """Sync target network weights with policy network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path='dqn_model.pt'):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path='dqn_model.pt'):
        self.policy_net.load_state_dict(torch.load(path))
        self.update_target()