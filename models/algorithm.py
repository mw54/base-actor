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
    def __init__(self, policy_params, critic_params, policy_optim, critic_optim, alpha, beta, gamma, tau, delta_mean, delta_logstd, epsilon_critic, epsilon_policy, maxnorm_quantile, maxnorm_update, device, checkpoint=None):
        # register constants
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.delta_mean = delta_mean
        self.delta_logstd = delta_logstd
        self.epsilon_critic = epsilon_critic
        self.epsilon_policy = epsilon_policy
        self.maxnorm_quantile = maxnorm_quantile
        self.maxnorm_update = maxnorm_update
        self.device = device
        self.history = dict()

        # initialize agent and target networks
        self.current_policy = agent.Policy(**policy_params).to(device)
        self.current_critic = agent.Critic(**critic_params).to(device)
        self.target_policy = agent.Policy(**policy_params).to(device)
        self.target_critic = agent.Critic(**critic_params).to(device)
        self.target_policy.load_state_dict(self.current_policy.state_dict())
        self.target_critic.load_state_dict(self.current_critic.state_dict())
        self.target_policy.requires_grad_(False)
        self.target_critic.requires_grad_(False)

        # initialize optimizers
        self.policy_optimizer = optim.AdamW(self.current_policy.parameters(), maximize=True, **policy_optim)
        self.critic_optimizer = optim.AdamW(self.current_critic.parameters(), maximize=False, **critic_optim)

        # initialize gradient maxnorm
        self.critic_maxnorm = 100.0
        self.policy_maxnorm = 100.0

        # load checkpoint
        if checkpoint is not None:
            self.read(checkpoint)

    def read(self, path):
        state_dict = torch.load(path, map_location=self.device, weights_only=False)
        self.history = state_dict['history']
        self.current_policy.load_state_dict(state_dict['current_policy'])
        self.current_critic.load_state_dict(state_dict['current_critic'])
        self.target_policy.load_state_dict(state_dict['target_policy'])
        self.target_critic.load_state_dict(state_dict['target_critic'])
        self.policy_optimizer.load_state_dict(state_dict['policy_optimizer'])
        self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])
        self.policy_maxnorm = state_dict['policy_maxnorm']
        self.critic_maxnorm = state_dict['critic_maxnorm']
        logger.info(f"checkpoint loaded, path={path}")

    def write(self, path):
        state_dict = {
            'history': self.history,
            'current_policy': self.current_policy.state_dict(),
            'current_critic': self.current_critic.state_dict(),
            'target_policy': self.target_policy.state_dict(),
            'target_critic': self.target_critic.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'policy_maxnorm': self.policy_maxnorm,
            'critic_maxnorm': self.critic_maxnorm
        }
        torch.save(state_dict, path)
        logger.info(f"checkpoint saved, path={path}")

    def compile(self, model_queue, target:bool=True, behavior:bool=True):
        policy = self.current_policy.state_dict()
        if target:
            self.target_policy.load_state_dict(policy)
        if behavior:
            buffer = io.BytesIO()
            torch.save(policy, buffer)
            buffer.seek(0)
            model_queue.put(buffer)
        logger.info('policy compiled and submitted')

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

    def step(self, batch, critic:bool=True, policy:bool=True):
        # projected policy and importance weighting
        current_mean, current_logstd = self.current_policy(batch["embedding"], batch["this_state"], batch["mask"])
        target_mean, target_logstd = self.target_policy(batch["embedding"], batch["this_state"], batch["mask"])
        with torch.no_grad():
            kl_mean, kl_logstd = agent.divergence(current_mean, current_logstd, target_mean, target_logstd, batch["mask"])
            weight_mean = torch.sqrt(self.delta_mean / kl_mean.clamp(min=0.0)).clamp(max=1.0)[:,:,None]
            weight_logstd = torch.sqrt(self.delta_logstd / kl_logstd.clamp(min=0.0)).clamp(max=1.0)[:,:,None]
        projected_mean = torch.lerp(target_mean, current_mean, weight_mean)
        projected_logstd = torch.lerp(target_logstd, current_logstd, weight_logstd)
        projected_logprob = agent.evaluate(batch["action"], projected_mean, projected_logstd, batch["mask"])
        importance = torch.exp(projected_logprob - batch["logprob"])

        data = {
            'kl_mean': kl_mean.mean().item(),
            'kl_logstd': kl_logstd.mean().item(),
            'weight_mean': weight_mean.mean().item(),
            'weight_logstd': weight_logstd.mean().item(),
            'importance': importance.mean().item(),
            'probability': projected_logprob.mean().item()
        }

        if critic:
            # forward passes
            this_values = self.current_critic(batch["embedding"], batch["this_state"], batch["mask"])
            with torch.no_grad():
                next_values = self.target_critic(batch["embedding"], batch["next_state"], batch["mask"])
                targets = batch["reward"] + self.gamma * next_values
            errors = (this_values - targets)**2

            # critic update
            critic_loss = torch.mean(importance.detach().clamp(max=self.epsilon_critic) * errors)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_gradnorm = nn.utils.clip_grad_norm_(self.current_critic.parameters(), max_norm=self.critic_maxnorm, error_if_nonfinite=True)
            self.critic_optimizer.step()

             # update target networks
            with torch.no_grad():
                torch._foreach_lerp_(list(self.target_critic.parameters()), list(self.current_critic.parameters()), self.tau)
                self.critic_maxnorm *= (1 + self.maxnorm_update * self.maxnorm_quantile) if critic_gradnorm > self.critic_maxnorm else (1 - self.maxnorm_update * (1 - self.maxnorm_quantile))

            data.update({
                'critic_loss': critic_loss.item(),
                'critic_gradnorm': critic_gradnorm.item(),
                'critic_maxnorm': self.critic_maxnorm,
                'value': this_values.mean().item(),
                'target': next_values.mean().item(),
                'error': errors.mean().item(),
            })

        if policy:
            # forward passes
            with torch.no_grad():
                this_values = self.current_critic(batch["embedding"], batch["this_state"], batch["mask"])
                next_values = self.current_critic(batch["embedding"], batch["next_state"], batch["mask"])
                advantage = batch["reward"] + self.gamma * next_values.min(dim=-1, keepdim=True).values - this_values.min(dim=-1, keepdim=True).values
            divergence = sum(agent.divergence(current_mean, current_logstd, projected_mean.detach(), projected_logstd.detach(), batch["mask"]))
            entropy = agent.entropy(current_mean, current_logstd, batch["mask"])

            # policy update
            policy_loss = torch.mean(importance.clamp(max=self.epsilon_policy) * advantage - self.alpha * divergence + self.beta * entropy)
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            policy_gradnorm = nn.utils.clip_grad_norm_(self.current_policy.parameters(), max_norm=self.policy_maxnorm, error_if_nonfinite=True)
            self.policy_optimizer.step()
        
            # update target networks
            with torch.no_grad():
                self.policy_maxnorm *= (1 + self.maxnorm_update * self.maxnorm_quantile) if policy_gradnorm > self.policy_maxnorm else  (1 - self.maxnorm_update * (1 - self.maxnorm_quantile))
            
            data.update({
                'policy_loss': policy_loss.item(),
                'policy_gradnorm': policy_gradnorm.item(),
                'policy_maxnorm': self.policy_maxnorm,
                'advantage': advantage.mean().item(),
                'divergence': divergence.mean().item(),
                'entropy': entropy.mean().item()
            })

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
        self.logprobs = torch.zeros((capacity, 1), dtype=torch.float, device="cpu", requires_grad=False)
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
        self.logprobs[:self.size] = state_dict['logprobs'][:self.size]
        self.rewards[:self.size] = state_dict['rewards'][:self.size]
        logger.info(f"storage loaded, path={path}")

    def write(self, path):
        state_dict = {
            'embeddings': self.embeddings,
            'masks': self.masks,
            'this_states': self.this_states,
            'next_states': self.next_states,
            'actions': self.actions,
            'logprobs': self.logprobs,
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
            self.logprobs[self.head] = transition['logprob']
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
            'logprob': self.logprobs[indices].to(device),
            'reward': (self.rewards[indices] @ self.combinations).to(device)
        }
        length = (~batch["mask"]).sum(dim=1, dtype=torch.float).mean()
        state = (((batch["next_state"] - batch["this_state"])**2).sum() / (batch["this_state"].size(1) * (~batch["mask"]).sum())).sqrt()
        action = ((batch["action"]**2).sum() / (batch["action"].size(1) * (~batch["mask"]).sum())).sqrt()
        logprob = batch["logprob"].mean()
        reward = batch["reward"].mean()
        logger.info(f'batch sampled, length={length:.4f}, state={state:.4f}, action={action:.4f}, logprob={logprob:4f}, reward={reward:.4f}')
        return batch

def main(model_queue, model_stop, data_queue, data_stop, policy_params, critic_params, trainer_params, buffer_params, trainer_batch, buffer_batch, start_steps, stop_steps, compile_steps, plot_steps, save_steps, output_dir):
    logger.info('algorithm module loaded')
    trainer = Trainer(policy_params, critic_params, **trainer_params)
    buffer = Buffer(**buffer_params)
    trainer.compile(model_queue)
    buffer.fetch(data_queue, trainer_batch)
    for i in tqdm(range(start_steps, stop_steps), desc="Step"):
        batch = buffer.sample(trainer.device, trainer_batch)
        data = trainer.step(batch)
        buffer.fetch(data_queue, buffer_batch)
        logger.info(f'step [{i + 1}/{stop_steps - start_steps}], {", ".join([f"{k}={v:.4f}" for k, v in data.items()])}')
        
        if (i + 1) % compile_steps == 0:
            trainer.compile(model_queue)

        if (i + 1) % plot_steps == 0:
            trainer.plot(output_dir)

        if (i + 1) % save_steps == 0:
            trainer.write(f"{output_dir}/checkpoint_{i+1}.pt")
            buffer.write(f"{output_dir}/storage_{i+1}.pt")

    model_stop.set()
    data_stop.set()
