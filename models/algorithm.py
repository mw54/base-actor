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
    def __init__(self, actor_params, critic_params, actor_optim, critic_optim, alpha, gamma, tau, expectile, device, checkpoint=None):
        # register constants
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.expectile = expectile
        self.device = device
        self.history = dict()

        # initialize agent and target networks
        self.actor = agent.Actor(**actor_params).to(device)
        self.critics = agent.Critics(**critic_params).to(device)
        self.targets = agent.Critics(**critic_params).to(device)
        self.targets.load_state_dict(self.critics.state_dict())
        self.targets.requires_grad_(False)

        # initialize optimizers
        self.actor_optimizer = optim.AdamW(self.actor.parameters(), maximize=True, **actor_optim)
        self.critic_optimizer = optim.AdamW(self.critics.parameters(), maximize=False, **critic_optim)

        # initialize gradient maxnorm
        self.actor_norm = torch.tensor(1.0, dtype=torch.float, device=device, requires_grad=False)
        self.critic_norm = torch.tensor(1.0, dtype=torch.float, device=device, requires_grad=False)

        # load checkpoint
        if checkpoint is not None:
            self.read(checkpoint)

    def read(self, path):
        state_dict = torch.load(path, map_location=self.device, weights_only=False)
        self.history = state_dict['history']
        self.actor.load_state_dict(state_dict['actor'])
        self.critics.load_state_dict(state_dict['critics'])
        self.targets.load_state_dict(state_dict['targets'])
        self.actor_optimizer.load_state_dict(state_dict['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])
        self.actor_norm = state_dict['actor_norm']
        self.critic_norm = state_dict['critic_norm']
        logger.info(f"checkpoint loaded, path={path}")

    def write(self, path):
        state_dict = {
            'history': self.history,
            'actor': self.actor.state_dict(),
            'critics': self.critics.state_dict(),
            'targets': self.targets.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'actor_norm': self.actor_norm,
            'critic_norm': self.critic_norm
        }
        torch.save(state_dict, path)
        logger.info(f"checkpoint saved, path={path}")

    def update(self, model_queue):
        data = self.actor.state_dict()
        buffer = io.BytesIO()
        torch.save(data, buffer)
        buffer.seek(0)
        model_queue.put(buffer)
        logger.info('actor update and submitted')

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
            next_action, next_gaussian, next_kronecker, next_jacobian = self.actor(batch['embedding'], batch['next_state'], batch['mask'])
            next_value = self.targets.evaluate(batch['embedding'], batch['next_state'], next_action, batch['mask'], sample=2, minimum=True)
            target = batch['reward'] + self.gamma * (next_value - self.alpha * (next_gaussian - next_kronecker - next_jacobian))

        # update critics
        this_values = self.critics(batch['embedding'], batch['this_state'], batch['action'], batch['mask'])
        critic_loss = torch.mean((this_values - target)**2, dim=0).sum()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(self.critics.parameters(), max_norm=self.critic_norm, error_if_nonfinite=True)
        self.critic_optimizer.step()

        # update actor
        self.critics.train(False) # disable dropout for actor update
        this_action, this_gaussian, this_kronecker, this_jacobian = self.actor(batch['embedding'], batch['this_state'], batch['mask'])
        this_value = self.critics.evaluate(batch['embedding'], batch['this_state'], this_action, batch['mask'], sample=None, minimum=False)
        actor_loss = torch.mean(this_value - self.alpha * (this_gaussian - this_kronecker - this_jacobian))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.actor_norm, error_if_nonfinite=True)
        self.actor_optimizer.step()
        self.critics.train(True) # enable dropout for critic update and target calculation

        # update target networks
        with torch.no_grad():
            torch._foreach_lerp_(list(self.targets.parameters()), list(self.critics.parameters()), self.tau)
            self.actor_norm += self.tau * (actor_grad - self.actor_norm) * (self.expectile if actor_grad > self.actor_norm else 1 - self.expectile)
            self.critic_norm += self.tau * (critic_grad - self.critic_norm) * (self.expectile if critic_grad > self.critic_norm else 1 - self.expectile)
        
        data = {
            'critic_loss': critic_loss.item(),
            'critic_grad': critic_grad.item(),
            'critic_norm': self.critic_norm.item(),
            'actor_loss': actor_loss.item(),
            'actor_grad': actor_grad.item(),
            'actor_norm': self.actor_norm.item(),
            'log_gaussian': this_gaussian.mean().item(),
            'log_kronecker': this_kronecker.mean().item(),
            'log_jacobian': this_jacobian.mean().item(),
            'this_value': this_value.mean().item(),
            'next_value': next_value.mean().item()
        }
        self.register(data)
        return data

class Buffer:
    def __init__(self, embedding_channels, state_channels, action_channels, max_len, capacity, combinations, storage=None):
        # register parameters
        self.capacity = capacity
        self.combinations = torch.tensor(combinations, dtype=torch.float, device="cpu", requires_grad=False)

        # initialize storage
        self.embeddings = torch.zeros((capacity, max_len, embedding_channels), dtype=torch.float, device="cpu", requires_grad=False)
        self.masks = torch.zeros((capacity, max_len), dtype=torch.bool, device="cpu", requires_grad=False)
        self.this_states = torch.zeros((capacity, max_len, state_channels), dtype=torch.float, device="cpu", requires_grad=False)
        self.next_states = torch.zeros((capacity, max_len, state_channels), dtype=torch.float, device="cpu", requires_grad=False)
        self.actions = torch.zeros((capacity, max_len, action_channels), dtype=torch.float, device="cpu", requires_grad=False)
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
        self.masks[:self.size] = state_dict['masks'][:self.size]
        self.this_states[:self.size] = state_dict['this_states'][:self.size]
        self.next_states[:self.size] = state_dict['next_states'][:self.size]
        self.actions[:self.size] = state_dict['actions'][:self.size]
        self.rewards[:self.size] = state_dict['rewards'][:self.size]
        logger.info(f"storage loaded, path={path}")

    def write(self, path):
        state_dict = {
            'embeddings': self.embeddings,
            'masks': self.masks,
            'this_states': self.this_states,
            'next_states': self.next_states,
            'actions': self.actions,
            'rewards': self.rewards,
            'size': self.size,
            'head': self.head
        }
        torch.save(state_dict, path)
        logger.info(f"storage saved, path={path}")

    def fetch(self, data_queue, batch_size:int=None):
        if batch_size is None:
            batch_size = data_queue.qsize()
        for _ in range(batch_size):
            transition = data_queue.get()
            self.embeddings[self.head] = transition['embedding']
            self.masks[self.head] = transition['mask']
            self.this_states[self.head] = transition['this_state']
            self.next_states[self.head] = transition['next_state']
            self.actions[self.head] = transition['action']
            self.rewards[self.head] = transition['reward']
            self.head = (self.head + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
        logger.info(f'batch fetched, size={batch_size}, head={self.head}, capacity={self.size}/{self.capacity}')

    def sample(self,device, batch_size):
        indices = torch.randint(0, self.size, (batch_size,))
        batch = {
            'embedding': self.embeddings[indices].to(device),
            'mask': self.masks[indices].to(device),
            'this_state': self.this_states[indices].to(device),
            'next_state': self.next_states[indices].to(device),
            'action': self.actions[indices].to(device),
            'reward': (self.rewards[indices] @ self.combinations).to(device)
        }
        length = (~batch["mask"]).sum(dim=1, dtype=torch.float).mean()
        state = (((batch["next_state"] - batch["this_state"])**2).sum() / (batch["this_state"].size(1) * (~batch["mask"]).sum())).sqrt()
        action = ((batch["action"]**2).sum() / (batch["action"].size(1) * (~batch["mask"]).sum())).sqrt()
        reward = batch["reward"].mean()
        logger.info(f'batch sampled, length={length:.4g}, state={state:.4g}, action={action:.4g}, reward={reward:.4g}')
        return batch

def main(model_queue, model_stop, data_queue, data_stop, actor_params, critic_params, trainer_params, buffer_params, warmup_batch, trainer_batch, buffer_batch, start_steps, stop_steps, update_steps, plot_steps, save_steps, output_dir):
    logger.info('algorithm module loaded')
    trainer = Trainer(actor_params, critic_params, **trainer_params)
    buffer = Buffer(**buffer_params)
    trainer.update(model_queue)
    buffer.fetch(data_queue, warmup_batch)
    for i in tqdm(range(start_steps, stop_steps), desc="Step"):
        batch = buffer.sample(trainer.device, trainer_batch)
        data = trainer.step(batch)
        buffer.fetch(data_queue, buffer_batch)
        logger.info(f'step [{i + 1}/{stop_steps - start_steps}], {", ".join([f"{k}={v:.4g}" for k, v in data.items()])}')

        if (i + 1) % update_steps == 0:
            trainer.update(model_queue)

        if (i + 1) % plot_steps == 0:
            trainer.plot(output_dir)

        if (i + 1) % save_steps == 0:
            trainer.write(f"{output_dir}/checkpoint_{i+1}.pt")
            buffer.write(f"{output_dir}/storage.pt")

    model_stop.set()
    data_stop.set()
