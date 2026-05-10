import agent
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging
import io
import os

logging.basicConfig(
    level=os.environ["LOG_LEVEL"], 
    filename=os.environ["LOG_FILE"],
    filemode='a',
    format='%(asctime)s, %(levelname)s, %(name)s (%(process)d): %(message)s'
)

logger = logging.getLogger('algorithm')

class Trainer:
    def __init__(self, actor_params, critic_params, actor_optim, critic_optim, alpha, gamma, tau, window, qunatile, device, checkpoint=None):
        # register constants
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.window = window
        self.qunatile = qunatile
        self.device = device
        self.history = dict()

        # initialize agent and target networks
        self.actor = agent.Actor(**actor_params).to(device)
        self.critic = agent.Critic(**critic_params).to(device)
        self.target = agent.Critic(**critic_params).to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.actor.train()
        self.critic.train()
        self.target.requires_grad_(False)

        # initialize optimizers
        self.actor_optimizer = optim.AdamW(self.actor.parameters(), **actor_optim)
        self.critic_optimizer = optim.AdamW(self.critic.parameters(), **critic_optim)

        # initialize loss functions
        self.bellman_loss = nn.MSELoss()
        self.reconstruction_loss = nn.MSELoss()

        # load checkpoint
        if checkpoint is not None:
            self.read(checkpoint)

    def read(self, path):
        state_dict = torch.load(path, map_location=self.device, weights_only=False)
        self.history = state_dict['history']
        self.actor.load_state_dict(state_dict['actor'])
        self.critic.load_state_dict(state_dict['critic'])
        self.target.load_state_dict(state_dict['target'])
        self.actor_optimizer.load_state_dict(state_dict['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])
        logger.info(f"checkpoint loaded, path={path}")

    def write(self, path):
        state_dict = {
            'history': self.history,
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target': self.target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }
        torch.save(state_dict, path)
        logger.info(f"checkpoint saved, path={path}")

    def compile(self, model_queue):
        data = self.actor.state_dict()
        buffer = io.BytesIO()
        torch.save(data, buffer)
        buffer.seek(0)
        model_queue.put(buffer)
        logger.info('actor compiled and submitted')

    def register(self, data):
        for key in data:
            if key in self.history:
                self.history[key].append(data[key])
            else:
                self.history[key] = [data[key]]

    def plot(self, output_dir, keys=None):
        if keys is None:
            keys = self.history.keys()
        for key in keys:
            plt.figure(figsize=(5, 5), dpi=300)
            plt.plot(self.history[key])
            plt.xlabel("Step")
            plt.ylabel("Value")
            plt.title(key)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/{key}.png")
            plt.close()
        logger.info("figures plotted")

    def step(self, batch):
        # compute targets
        with torch.no_grad():
            next_action, next_gaussian, next_jacobian = self.actor(batch['embedding'], batch['next_state'], batch['mask'])
            target_q1, target_q2 = self.target(batch['embedding'], batch['next_state'], next_action, batch['mask'])
            targets = batch['reward'] + self.gamma * (torch.min(target_q1, target_q2) - self.alpha * (next_gaussian - next_jacobian))

        # update critics
        current_q1, current_q2 = self.critic(batch['embedding'], batch['this_state'], batch['action'], batch['mask'])
        critic_loss = self.bellman_loss(current_q1, targets) + self.bellman_loss(current_q2, targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad = torch.tensor(self.history["critic_grad"][-self.window:], dtype=torch.float, requires_grad=False).quantile(self.qunatile) if "critic_grad" in self.history else torch.inf
        critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=critic_grad, error_if_nonfinite=True)
        self.critic_optimizer.step()

        # update actor
        this_action, this_gaussian, this_jacobian = self.actor(batch['embedding'], batch['this_state'], batch['mask'])
        current_q1, current_q2 = self.critic(batch['embedding'], batch['this_state'], this_action, batch['mask'])
        actor_loss = (self.alpha * (this_gaussian - this_jacobian) - torch.min(current_q1, current_q2)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_grad = torch.tensor(self.history["actor_grad"][-self.window:], dtype=torch.float, requires_grad=False).quantile(self.qunatile) if "actor_grad" in self.history else torch.inf
        actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=actor_grad, error_if_nonfinite=True)
        self.actor_optimizer.step()

        # update target networks
        with torch.no_grad():
            for current_param, target_param in zip(self.critic.parameters(), self.target.parameters()):
                target_param.data.lerp_(current_param.data, self.tau)     
        
        data = {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'critic_grad': critic_grad.item(),
            'actor_grad': actor_grad.item(),
            'log_gaussian': this_gaussian.mean().item(),
            'log_jacobian': this_jacobian.mean().item(),
            'mean_q1': current_q1.mean().item(),
            'mean_q2': current_q2.mean().item(),
            'target_q1': target_q1.mean().item(),
            'target_q2': target_q2.mean().item()
        }
        self.register(data)
        return data

class Buffer:
    def __init__(self, embedding_channels, state_channels, action_channels, max_len, capacity, batch_size, combinations, storage=None):
        # register parameters
        self.capacity = capacity
        self.batch_size = batch_size
        self.combinations = torch.tensor(combinations, dtype=torch.float, device="cpu", requires_grad=False)

        # initialize storage
        self.embeddings = torch.zeros((capacity, embedding_channels, max_len), dtype=torch.float, device="cpu", requires_grad=False)
        self.this_states = torch.zeros((capacity, state_channels, max_len), dtype=torch.float, device="cpu", requires_grad=False)
        self.next_states = torch.zeros((capacity, state_channels, max_len), dtype=torch.float, device="cpu", requires_grad=False)
        self.actions = torch.zeros((capacity, action_channels, max_len), dtype=torch.float, device="cpu", requires_grad=False)
        self.masks = torch.zeros((capacity, max_len), dtype=torch.bool, device="cpu", requires_grad=False)
        self.rewards = torch.zeros((capacity, self.combinations.size(0)), dtype=torch.float, device="cpu", requires_grad=False)

        # initialize pointers
        self.size = 0
        self.head = 0

        # load storage
        if storage is not None:
            self.read(storage)

    def read(self, path):
        state_dict = torch.load(path, map_location="cpu", weights_only=False)
        self.size = min(self.capacity, state_dict['size'])
        self.head = min(self.capacity, state_dict['head']) % self.capacity
        self.embeddings[:self.size] = state_dict['embeddings'][:self.size]
        self.this_states[:self.size] = state_dict['this_states'][:self.size]
        self.next_states[:self.size] = state_dict['next_states'][:self.size]
        self.actions[:self.size] = state_dict['actions'][:self.size]
        self.masks[:self.size] = state_dict['masks'][:self.size]
        self.rewards[:self.size] = state_dict['rewards'][:self.size]
        logger.info(f"storage loaded, path={path}")

    def write(self, path):
        state_dict = {
            'embeddings': self.embeddings,
            'this_states': self.this_states,
            'next_states': self.next_states,
            'actions': self.actions,
            'masks': self.masks,
            'rewards': self.rewards,
            'size': self.size,
            'head': self.head
        }
        torch.save(state_dict, path)
        logger.info(f"storage saved, path={path}")

    def fetch(self, data_queue):
        while not data_queue.empty():
            transition = data_queue.get()
            self.embeddings[self.head] = transition['embedding']
            self.this_states[self.head] = transition['this_state']
            self.next_states[self.head] = transition['next_state']
            self.actions[self.head] = transition['action']
            self.masks[self.head] = transition['mask']
            self.rewards[self.head] = transition['reward']
            self.head = (self.head + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            logger.info(f'sample fetched, head={self.head}, capacity={self.size}/{self.capacity}')

    def sample(self, device):
        indices = torch.randint(0, self.size, (self.batch_size,))
        batch = {
            'embedding': self.embeddings[indices].to(device),
            'this_state': self.this_states[indices].to(device),
            'next_state': self.next_states[indices].to(device),
            'action': self.actions[indices].to(device),
            'mask': self.masks[indices].to(device),
            'reward': (self.rewards[indices] @ self.combinations).to(device)
        }
        logger.info(f'batch sampled, length={(~batch["mask"]).sum(dim=1, dtype=torch.float).mean():.4f}, state={(((batch["next_state"] - batch["this_state"])**2).sum() / (batch["this_state"].size(1) * (~batch["mask"]).sum())).sqrt():.4f}, action={((batch["action"]**2).sum() / (batch["action"].size(1) * (~batch["mask"]).sum())).sqrt():.4f}, reward={batch["reward"].mean():.4f}')
        return batch

def main(model_queue, model_stop, data_queue, data_stop, trainer_params, buffer_params, start_steps, stop_steps, compile_steps, plot_steps, save_steps, output_dir):
    logger.info('algorithm module loaded')
    trainer = Trainer(**trainer_params)
    buffer = Buffer(**buffer_params)
    trainer.compile(model_queue)
    while buffer.size < buffer.batch_size:
        buffer.fetch(data_queue)

    for i in tqdm(range(start_steps, stop_steps), desc="Step"):
        buffer.fetch(data_queue)
        batch = buffer.sample(trainer.device)

        data = trainer.step(batch)
        logger.info(f'step [{i + 1}/{stop_steps - start_steps}], {", ".join([f"{k}={v:.4f}" for k, v in data.items()])}')
        
        if (i + 1) % compile_steps == 0:
            trainer.compile(model_queue)

        if (i + 1) % plot_steps == 0:
            trainer.plot(output_dir)

        if (i + 1) % save_steps == 0:
            trainer.write(f"{output_dir}/checkpoint_{i+1}.pt")
            buffer.write(f"{output_dir}/storage.pt")

    model_stop.set()
    data_stop.set()
