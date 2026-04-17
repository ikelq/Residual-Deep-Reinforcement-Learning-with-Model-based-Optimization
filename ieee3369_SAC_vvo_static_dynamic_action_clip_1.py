import copy
import random
from typing import Dict, List, Tuple
import pickle
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandapower as pp
import pandapower.converter as pc
from pandas.core.frame import DataFrame
from torch.distributions import Normal
import pandas as pd
import datetime

# small C_v

from IPython.display import clear_output

if torch.backends.cudnn.enabled:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed = 777
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)


def Relu(x: np.ndarray):
    return np.maximum(0, x)

class grid_case:

    def __init__(self,
                 load_pu: np.ndarray,
                 gene_pu: np.ndarray,
                 ieee_model,
                 id_iber,
                 id_svc):
        """Initializate."""
        self.id_iber = id_iber
        self.id_svc = id_svc
        self.model = copy.deepcopy(ieee_model)
        self.load_pu = load_pu
        self.gene_pu = gene_pu
        self.action_dim = len(self.id_iber) + len(self.id_svc)
        self.step_n = 0
        self.done = False
        self.n_bus = len(self.model.bus)

        # 1.32
        for i in self.id_iber:
            pp.create_sgen(self.model, bus=i, p_mw=0, q_mvar=0, name='IBVR', scaling=1.0, in_service=True,
                           max_p_mw=4, min_p_mw=0, max_q_mvar=2, min_q_mvar=-2, controllable=True)
        for i in self.id_svc:
            pp.create_sgen(self.model, bus=i, p_mw=0, q_mvar=0, name='SVC', scaling=1.0, in_service=True,
                           max_p_mw=0, min_p_mw=0, max_q_mvar=2.5, min_q_mvar=-2.5, controllable=True)

        pp.runpp(self.model, algorithm='bfsw')
        self.observation_space = copy.deepcopy(np.hstack(
            (np.array(self.model.res_bus.vm_pu), np.array(self.model.res_bus.p_mw), np.array(self.model.res_bus.q_mvar),
             np.zeros(self.action_dim))))

        self.id_Gp = self.id_iber
        self.id_Gp = [x-1 for x in self.id_Gp]
        self.id_Gq = self.id_iber + self.id_svc
        self.id_Gq = [x+self.n_bus-1-1 for x in self.id_Gq]

        self.id_bus_load = self.model.load.bus.values

        # self.observation_space = np.hstack((np.ones(33), np.zeros(33*2+4)))
        # np.zeros(self.net.mu.shape[1] + self.net.label_mu.shape[1] + len(self.id_Gq))
        # self.injection_pq = np.zeros(self.net.mu.shape[1])
        self.injection_pq = np.hstack((self.model.res_bus.p_mw.values[1:], self.model.res_bus.q_mvar.values[1:]))
        self.action_space = np.zeros(self.action_dim)

        self.init_load_p_mw = copy.deepcopy(self.model.load.p_mw)
        self.init_load_q_mvar = copy.deepcopy(self.model.load.q_mvar)
        self.init_max_q_mavr = copy.deepcopy(self.model.sgen.max_q_mvar)
        self.init_min_q_mavr = copy.deepcopy(self.model.sgen.min_q_mvar)

        self.init_line_r_ohm_per_km = copy.deepcopy(self.model.line.r_ohm_per_km)
        self.init_line_x_ohm_per_km = copy.deepcopy(self.model.line.x_ohm_per_km)

        # self.load_pu = self.load_pu[:,np.newaxis] * np.ones_like(self.init_load_p_mw)[np.newaxis,:]
        # self.load_pu[:300*96,:] = self.load_pu[:300*96,:] * np.random.uniform(low=0.8,high=1.2,size= self.load_pu[:300*96,:].shape)
        # self.load_pu[96*380:96*385,:] = 1.1 * self.load_pu[96*380:96*385,:]
        # self.load_pu[96*385:96*395, :] = 1.2 * self.load_pu[96*385:96*395, :]
        #
        # self.gene_pu = self.gene_pu[:,np.newaxis] * np.ones_like(self.id_iber)[np.newaxis,:]
        # self.gene_pu[:300*96,:] = self.gene_pu[:300*96,:] * np.random.uniform(low=0.8,high=1.2,size= self.gene_pu[:300*96,:].shape)
        # self.gene_pu[96*380:96*385,:] = 1.1 * self.gene_pu[96*380:96*385,:]
        # self.gene_pu[96*385:96*395, :] = 1.2 * self.gene_pu[96*385:96*395, :]
        #
        # np.save('sac'+str(self.n_bus)+'load', self.load_pu)
        # np.save( 'sac'+str(self.n_bus) + 'gen', self.gene_pu)
        self.load_pu = np.load('./opf_results/extend'+str(self.n_bus)+'load.npy')
        self.gene_pu = np.load('./opf_results/extend'+str(self.n_bus) + 'gen.npy')


    def adv_action_clip(self, action: np.ndarray) -> np.ndarray:
        """Change the range (-1, 1) to (low, high)."""
        low = np.array(self.model.sgen.min_q_mvar)
        high = np.array(self.model.sgen.max_q_mvar)
        scale_factor = (high - low) / 2
        reloc_factor = high - scale_factor
        action = (action - reloc_factor) / scale_factor
        return action

    def action_clip(self, action: np.ndarray) -> np.ndarray:
        """Change the range (-1, 1) to (low, high)."""

        # low = np.maximum(base_action +low, self.model.sgen.min_q_mvar.values)
        # high = np.minimum(base_action +high,self.model.sgen.max_q_mvar.values)
        low = np.array(self.model.sgen.min_q_mvar)
        high = np.array(self.model.sgen.max_q_mvar)
        # if self.id_policy == 3:
        #     low = np.array(self.model.sgen.min_q_mvar)-base_action
        #     high = np.array(self.model.sgen.max_q_mvar)-base_action
        # if self.id_policy == 0:
        #     low = np.array(self.model.sgen.min_q_mvar)
        #     high = np.array(self.model.sgen.max_q_mvar)
        # if self.id_policy == 1 or self.id_policy == 2:
        #     low = -self.delta - np.minimum(base_action-self.delta-self.model.sgen.min_q_mvar.values,0)
        #     high = self.delta - np.maximum(base_action+self.delta-self.model.sgen.max_q_mvar.values,0)
            # low = -self.delta - np.minimum(base_action+low-self.model.sgen.min_q_mvar.values,0)
            # high = self.delta - np.maximum(base_action+high-self.model.sgen.max_q_mvar.values,0)

        # low = - np.array([2.6, 2.6, 2.6, 2.6, 0, 0])
        # high =  np.array([2.6, 2.6, 2.6, 2.6, 3.5, 3.5])

        scale_factor = (high - low) / 2
        reloc_factor = high - scale_factor

        action = action * scale_factor + reloc_factor
        # action = self.delta*action
        action = np.clip(action, low, high)

        return action

    def step_model(self,
             action: np.ndarray
             ):
        self.step_n = self.step_n + 1
        action = self.action_clip(action)
        # action = action + self.action_opf*action_opf
        self.model.sgen.q_mvar = action
        self.model.load.p_mw = self.load_pu[self.step_n-1] * self.init_load_p_mw
        self.model.load.q_mvar = self.load_pu[self.step_n-1] * self.init_load_q_mvar
        self.model.sgen.p_mw[:len(env.id_iber)] = self.gene_pu[self.step_n-1]
        #
        # self.model.line.r_ohm_per_km = self.init_line_r_ohm_per_km*(1+0.2*(np.random.rand(1)-0.5))
        # self.model.line.x_ohm_per_km = self.init_line_x_ohm_per_km*(1+0.2*(np.random.rand(1)-0.5))

        pp.runpp(self.model, algorithm='bfsw')
        violation_M = Relu(self.model.res_bus.vm_pu - 1.05).sum()
        violation_N = Relu(0.95-self.model.res_bus.vm_pu).sum()
        grid_loss = -self.model.res_line.pl_mw.sum()
        # grid_loss1 = self.model.res_bus.p_mw.sum()

        reward_p = grid_loss
        reward_v = - cv * violation_M - cv * violation_N
        reward = np.array((reward_p, reward_v))

        violation = 0
        if (1 * (self.model.res_bus.vm_pu > 1.05).sum() + 1 * (self.model.res_bus.vm_pu < 0.95).sum()) > 0:
            violation = 1

        next_state = np.hstack((np.array(self.model.res_bus.vm_pu), np.array(self.model.res_bus.p_mw), np.array(self.model.res_bus.q_mvar), action))
        voltage_M = self.model.res_bus.vm_pu.max()
        voltage_N = self.model.res_bus.vm_pu.min()

        #         new disturbance
        self.model.load.p_mw = self.load_pu[self.step_n] * self.init_load_p_mw
        self.model.load.q_mvar = self.load_pu[self.step_n] * self.init_load_q_mvar
        self.model.sgen.q_mvar = action
        self.model.sgen.p_mw[:len(env.id_iber)] = self.gene_pu[self.step_n]
        pp.runpp(self.model, algorithm='bfsw')

        new_state = np.hstack((np.array(self.model.res_bus.vm_pu), np.array(self.model.res_bus.p_mw), np.array(self.model.res_bus.q_mvar), action))

        return next_state, reward, self.done, violation, violation_M, violation_N,voltage_M,voltage_N, grid_loss, new_state

    def reset(self):
        self.done = False
        return self.observation_space

class ReplayBuffer:
    """A simple numpy replay buffer."""

    def __init__(self, obs_dim: int, action_dim: int, size: int, batch_size: int = 32):
        """Initializate."""
        self.obs_buf = np.zeros([size, obs_dim], dtype=np.float32)
        self.next_obs_buf = np.zeros([size, obs_dim], dtype=np.float32)
        self.acts_buf = np.zeros([size, action_dim], dtype=np.float32)
        self.rews_buf = np.zeros([size,2], dtype=np.float32)
        self.done_buf = np.zeros([size], dtype=np.float32)
        self.max_size, self.batch_size = size, batch_size
        self.ptr, self.size, = 0, 0

    def store(
            self,
            obs: np.ndarray,
            act: np.ndarray,
            rew: float,
            next_obs: np.ndarray,
            done: bool,
    ):
        """Store the transition in buffer."""
        self.obs_buf[self.ptr] = obs
        self.next_obs_buf[self.ptr] = next_obs
        self.acts_buf[self.ptr] = act
        self.rews_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self) -> Dict[str, np.ndarray]:
        """Randomly sample a batch of experiences from memory."""
        idxs = np.random.choice(self.size, size=self.batch_size, replace=False)
        return dict(obs=self.obs_buf[idxs],
                    next_obs=self.next_obs_buf[idxs],
                    acts=self.acts_buf[idxs],
                    rews=self.rews_buf[idxs],
                    done=self.done_buf[idxs])

    def __len__(self) -> int:
        return self.size

class GaussianNoise:
    """Gaussian Noise.
    Taken from https://github.com/vitchyr/rlkit
    """

    def __init__(
        self,
        action_dim: int,
        min_sigma: float = 1.0,
        max_sigma: float = 1.0,
        decay_period: int = 1000000,
    ):
        """Initialize."""
        self.action_dim = action_dim
        self.max_sigma = max_sigma
        self.min_sigma = min_sigma
        self.decay_period = decay_period

    def sample(self, t: int = 0) -> float:
        """Get an action with gaussian noise."""
        sigma = self.max_sigma - (self.max_sigma - self.min_sigma) * min(
            1.0, t / self.decay_period
        )
        return np.random.normal(0, sigma, size=self.action_dim)

def init_layer_uniform(layer: nn.Linear, init_w: float = 3e-3) -> nn.Linear:
    """Init uniform parameters on the single layer."""
    layer.weight.data.uniform_(-init_w, init_w)
    layer.bias.data.uniform_(-init_w, init_w)

    return layer


class Actor(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            log_std_min: float = -20,
            log_std_max: float = 2,
            n_layer = [512, 512],
    ):
        """Initialize."""
        super(Actor, self).__init__()

        # set the log std range
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # set the hidden layers
        self.hidden1 = nn.Linear(in_dim, n_layer[0])
        self.hidden2 = nn.Linear(n_layer[0], n_layer[1])
        # self.hidden1e = nn.Linear(in_dim, n_layer[0])
        # self.hidden2e = nn.Linear(n_layer[0], n_layer[1])
        # self.hidden3 = nn.Linear(n_layer[1], n_layer[2])

        # set log_std layer
        self.log_std_layer = nn.Linear(n_layer[1], out_dim)
        self.log_std_layer = init_layer_uniform(self.log_std_layer)

        # set mean layer
        self.mu_layer = nn.Linear(n_layer[1], out_dim)
        self.mu_layer = init_layer_uniform(self.mu_layer)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward method implementation."""
        x = F.relu(self.hidden1(state))
        x = F.relu(self.hidden2(x))
        # xe = F.relu(self.hidden1e(state))
        # xe = F.relu(self.hidden2e(xe))
        # x = F.relu(self.hidden3(x))

        # get mean
        mu = self.mu_layer(x)
        # .tanh()

        # get std
        log_std = self.log_std_layer(x).tanh()
        log_std = self.log_std_min + 0.5 * (
                self.log_std_max - self.log_std_min
        ) * (log_std + 1)
        std = torch.exp(log_std)

        # sample actions
        dist = Normal(mu, std)
        z = dist.rsample()

        # normalize action and log_prob
        # see appendix C of [2]
        action = z.tanh()
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-7)
        log_prob = log_prob.sum(-1, keepdim=True)

        return action, log_prob, mu.tanh()


class CriticQ(nn.Module):
    def __init__(self,
                 in_dim: int,
                 n_layer = [512, 512]):
        """Initialize."""
        super(CriticQ, self).__init__()

        self.hidden1 = nn.Linear(in_dim, n_layer[0])
        self.hidden2 = nn.Linear(n_layer[0], n_layer[1])
        # self.hidden3 = nn.Linear(n_layer[1], n_layer[2])
        self.out = nn.Linear(n_layer[1], 1)
        self.out = init_layer_uniform(self.out)

    def forward(
            self, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Forward method implementation."""
        x = torch.cat((state, action), dim=-1)
        x = F.relu(self.hidden1(x))
        x = F.relu(self.hidden2(x))
        # x = F.relu(self.hidden3(x))
        value = self.out(x)

        return value

class SACAgent:

    def __init__(
            self,
            env,
            memory_size: int,
            batch_size: int,
            gamma: float = 0.9,
            tau: float = 5e-3,
            initial_random_steps: int = 1e4,
            policy_update_freq: int = 1,
            seed: int = 777,
            env_name=33
    ):
        """Initialize."""
        obs_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.shape[0]

        self.env = env
        self.memory = ReplayBuffer(obs_dim, self.action_dim, memory_size, batch_size)
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.initial_random_steps = initial_random_steps
        self.policy_update_freq = policy_update_freq
        self.seed = seed
        self.env.name = env_name

        # if self.env.name == 33 or self.env.name == 69:

        # if self.env.name == 118:
        #     self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '1.3avvo' + '.npy')
        #     self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '1.3avvo' + '.npy')
        # else:
        #     self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '0.5avvo' + '.npy')
        #     self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '0.5avvo' + '.npy')


        if id_policy == 1:
            self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '0.5avvo' + '.npy')
            self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '0.5avvo' + '.npy')
        if id_policy == 4:
            self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '0.5avvot' + '.npy')
            self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '0.5avvot' + '.npy')
        if id_policy == 5:
            self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '0.5avvot7' + '.npy')
            self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '0.5avvot7' + '.npy')

        if id_policy == 6:
            self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '0.3avvo' + '.npy')
            self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '0.3avvo' + '.npy')

        if id_policy == 7:
            self.action_opf = np.load('./opf_results/action' + str(self.env.name) + str(self.seed) + '0.4avvo' + '.npy')
            self.reward_opf = np.load('./opf_results/rewardst' + str(self.env.name) + str(self.seed) + '0.4avvo' + '.npy')

        

        self.action_opf = self.env.adv_action_clip(self.action_opf)

        # device: cpu / gpu
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(self.device)


        # automatic entropy tuning
        self.target_entropy = -np.prod((self.action_dim,)).item()  # heuristic
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)

        # actor
        self.actor = Actor(obs_dim, self.action_dim).to(self.device)

        # q function
        self.qf_1 = CriticQ(obs_dim + self.action_dim).to(self.device)
        self.qf_target1 = CriticQ(obs_dim + self.action_dim).to(self.device)
        self.qf_target1.load_state_dict(self.qf_1.state_dict())

        self.qf_2 = CriticQ(obs_dim + self.action_dim).to(self.device)
        self.qf_target2 = CriticQ(obs_dim + self.action_dim).to(self.device)
        self.qf_target2.load_state_dict(self.qf_2.state_dict())

        # optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.qf_1_optimizer = optim.Adam(self.qf_1.parameters(), lr=3e-4)
        self.qf_2_optimizer = optim.Adam(self.qf_2.parameters(), lr=3e-4)

        # transition to store in memory
        self.transition = list()

        # total steps count
        self.total_step = 0

        # mode: train / test
        self.is_test = False

        self.actor_loss = torch.zeros(1)

        self.state = self.env.reset()

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select an action from the input state."""
        # if initial random action should be conducted
        # if self.total_step < self.initial_random_steps*3 and not self.is_test:
        #     # selected_action = self.env.action_space.sample()
        #     # selected_action = np.clip(np.random.randn(self.action_dim),-1,1)
        #     selected_action = np.random.randn(self.action_dim)
        #     selected_actiont = selected_action
        # else:
        #     selected_action = self.actor(
        #         torch.FloatTensor(state).to(self.device)
        #     )[0].detach().cpu().numpy()
        #     selected_actiont = self.actor(torch.FloatTensor(state).to(self.device))[2].detach().cpu().numpy()

        selected_action = self.actor(torch.FloatTensor(state).to(self.device))[0].detach().cpu().numpy()
        selected_actiont = self.actor(torch.FloatTensor(state).to(self.device))[2].detach().cpu().numpy()

        if self.is_test:
            selected_action = self.actor(
                torch.FloatTensor(state).to(self.device)
            )[2].detach().cpu().numpy()

        # self.transition = [state, selected_action]

        return selected_action, selected_actiont


    def step_model(self, action: np.ndarray) -> Tuple[np.ndarray, np.float64, bool]:
        """Take an action and return the response of the env."""
        next_state, reward, done, violation, violation_M, violation_N, voltage_M, voltage_N, grid_loss, new_state = self.env.step_model(action)
        return next_state, reward, done, violation, violation_M, violation_N, voltage_M, voltage_N, grid_loss, new_state


    def update_model(self) -> Tuple[torch.Tensor, ...]:
        """Update the model by gradient descent."""
        device = self.device  # for shortening the following lines

        samples = self.memory.sample_batch()
        state = torch.FloatTensor(samples["obs"]).to(device)
        next_state = torch.FloatTensor(samples["next_obs"]).to(device)
        action = torch.FloatTensor(samples["acts"]).to(device)
        reward = torch.FloatTensor(samples["rews"]).to(device)
        done = torch.FloatTensor(samples["done"].reshape(-1, 1)).to(device)
        next_action, log_prob, _ = self.actor(next_state)

        # train alpha (dual problem)
        alpha_loss = (
                -self.log_alpha.exp() * (log_prob + self.target_entropy).detach()
        ).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        alpha = self.log_alpha.exp()  # used for the actor loss calculation

        # q function loss
        mask = 1 - done
        q_1_pred = self.qf_1(state, action)
        q_2_pred = self.qf_2(state, action)
        # v_target = self.vf_target(next_state)

        # q_pred = torch.min(self.qf_1(next_state, next_action), self.qf_2(next_state, next_action))

        # q_target = reward[:, 0].reshape(-1, 1) + reward[:, 1].reshape(-1, 1)+ self.gamma * mask * (q_pred - alpha * log_prob)
        q1_target = reward[:, 0].reshape(-1, 1)
        q2_target = reward[:, 1].reshape(-1, 1)

        qf_1_loss = F.mse_loss(q_1_pred, q1_target+q2_target)
        qf_2_loss = F.mse_loss(q_2_pred, q1_target+q2_target)

        # train Q functions
        self.qf_1_optimizer.zero_grad()
        qf_1_loss.backward()
        self.qf_1_optimizer.step()

        self.qf_2_optimizer.zero_grad()
        qf_2_loss.backward()
        self.qf_2_optimizer.step()

        qf_loss = qf_1_loss + qf_2_loss

        # if self.total_step % self.policy_update_freq == 0:
        if self.total_step > self.initial_random_steps:
            # actor loss
            action, log_prob, _ = self.actor(state)
            # advantage = self.qf_1(state, action) + self.qf_2(state, action)
            advantage = torch.min(self.qf_1(state, action), self.qf_2(state, action))
            # advantage = q_pred
            actor_loss = (alpha * log_prob - advantage).mean()

            # train actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # target update (vf)
            self._target_soft_update()
        else:
            actor_loss = torch.zeros(1)

        return actor_loss.detach().cpu().numpy(), qf_loss.detach().cpu().numpy(),  alpha_loss.detach().cpu().numpy()

    def train(self, num_frames: int, plotting_interval: int = 400, id_policy: int = 0, gamma_delta: float = 0.0):
        """Train the agent."""
        if id_policy ==2:
            residual_critic = 1
        else:
            residual_critic = 0
        self.is_test = False
        actor_losses, qf_losses,  alpha_losses = [], [], []
        scores = []
        violation_sum_s = []
        violation_sum_M_s = []
        violation_sum_N_s = []
        grid_loss_sum_s = []
        score = 0
        violation_sum = 0
        violation_sum_M = 0
        violation_sum_N = 0
        grid_loss_sum = 0

        scorest = []
        violation_sum_st = []
        violation_sum_M_st = []
        violation_sum_N_st = []
        grid_loss_sum_st = []
        scoret = 0
        violation_sumt = 0
        violation_sum_Mt = 0
        violation_sum_Nt = 0
        grid_loss_sumt = 0

        decision_times0, decision_times, train_times = [], [], []

        base_action = 1
        if id_policy == 0:
            base_action = 0

        for self.total_step in range(1, num_frames + 1):
            start_time = datetime.datetime.now()
            action, action0 = self.select_action(self.state)
            end_time0 = datetime.datetime.now()
            action_opf = self.action_opf[self.env.step_n]
            reward_opf = self.reward_opf[self.env.step_n]

            actionf = gamma_delta*action + base_action*action_opf
            actionf0 = gamma_delta*action0 + base_action*action_opf
            end_time = datetime.datetime.now()
            decision_time0 = (end_time0 - start_time).total_seconds()
            decision_time = (end_time - start_time).total_seconds()

            next_state, reward, done, violation, violation_M, violation_N, voltage_M, voltage_N, grid_loss, new_state = self.step_model(actionf)
            self.env.step_n = self.env.step_n - 1
            next_state1, reward1, done1, violation1, violation_M1, violation_N1, voltage_M, voltage_N, grid_loss1, new_state1 = self.step_model(actionf0)
            # reward[0] = 10*(reward[0]- reward_opf[0])

            self.transition = [self.state, action, 1*(reward- residual_critic*reward_opf), next_state, done]
            self.memory.store(*self.transition)

            if self.env.step_n > 96*390:
                self.env.step_n = 0
            # state = next_state
            self.state = new_state
            score += reward.sum()
            violation_sum = violation_sum + violation
            violation_sum_M = violation_sum_M + violation_M
            violation_sum_N = violation_sum_N + violation_N
            grid_loss_sum = grid_loss_sum + grid_loss

            scoret += reward1.sum()
            violation_sumt = violation_sumt + violation1
            violation_sum_Mt = violation_sum_Mt + violation_M1
            violation_sum_Nt = violation_sum_Nt + violation_N1
            grid_loss_sumt = grid_loss_sumt + grid_loss1

            if self.total_step % 96 == 0:
                # state = env.reset()
                scores.append(score)
                violation_sum_s.append(violation_sum)
                violation_sum_M_s.append(violation_sum_M)
                violation_sum_N_s.append(violation_sum_N)
                grid_loss_sum_s.append(grid_loss_sum)
                score = 0
                violation_sum = 0
                violation_sum_M = 0
                violation_sum_N = 0
                grid_loss_sum = 0

                scorest.append(scoret)
                violation_sum_st.append(violation_sumt)
                violation_sum_M_st.append(violation_sum_Mt)
                violation_sum_N_st.append(violation_sum_Nt)
                grid_loss_sum_st.append(grid_loss_sumt)
                scoret = 0
                violation_sumt = 0
                violation_sum_Mt = 0
                violation_sum_Nt = 0
                grid_loss_sumt = 0

            # if training is ready
            for i in range(4):
                if (
                        len(self.memory) >= self.batch_size
                        and self.total_step > self.initial_random_steps
                ):
                    losses = self.update_model()
            if 'losses' in locals():
                actor_losses.append(losses[0])
                qf_losses.append(losses[1])
                alpha_losses.append(losses[2])

            # plotting
            if self.total_step % plotting_interval == 0:
                self._plot(
                    self.total_step,
                    scores,
                    violation_sum_s,
                    violation_sum_M_s,
                    violation_sum_N_s,
                    grid_loss_sum_s,
                    actor_losses,
                    qf_losses,
                    alpha_losses
                )


            train_end_time = datetime.datetime.now()
            train_time = (train_end_time - start_time).total_seconds()

            decision_times0.append(decision_time0)
            decision_times.append(decision_time)
            train_times.append(train_time)

        data_tr = {"scores": scores,
                   "violation_sum_s": violation_sum_s,
                   "violation_sum_M_s": violation_sum_M_s,
                   "violation_sum_N_s": violation_sum_N_s,
                   "grid_loss_sum_s": grid_loss_sum_s
                   }
        data_train = DataFrame(data_tr)
        data_train.to_csv('trainsacvvo' + str(self.env.name) + str(self.seed) + str(id_policy) + 'gamma_delta'+str(gamma_delta) + 'c1.csv')

        data_tr_test = {"scorest": scorest,
                        "violation_sum_st": violation_sum_st,
                        "violation_sum_M_st": violation_sum_M_st,
                        "violation_sum_N_st": violation_sum_N_st,
                        "grid_loss_sum_st": grid_loss_sum_st
                        }
        data_train_test = DataFrame(data_tr_test)
        data_train_test.to_csv('traintestsacvvo' + str(self.env.name) + str(self.seed) +str(id_policy) + 'gamma_delta'+str(gamma_delta) + 'c1.csv')

        data_tr_loss = {"actor_losses": actor_losses,
                        "qf_losses": qf_losses,
                        "alpha_losses": alpha_losses
                        }
        data_train_loss = DataFrame(data_tr_loss)
        data_train_loss.to_csv('trainlosssacvvo' + str(self.env.name) + str(self.seed)+str(id_policy) + 'gamma_delta'+str(gamma_delta) + 'c1.csv')

        torch.save(self.actor.state_dict(), 'actor_p_params' + 'sac' + str(self.env.name) + str(self.seed) + str(id_policy)+ 'iterative0'+ 'gamma_delta' + str(gamma_delta) + 'c1.pth')

        data_time = {"decision_times0": decision_times0,
                     "decision_times": decision_times,
                "train_times": train_times
                }
        data_time = DataFrame(data_time)
        data_time.to_csv('data_time' + str(self.env.name) +str(id_policy) + 'gamma_delta'+str(gamma_delta) + 'c1.csv')


        # torch.save(self.log_alpha, 'log_alpha_params' + 'sac'+'.pth')
        # torch.save(self.actor.state_dict(), 'actor_p_params' + 'sac' + '.pth')
        # torch.save(self.qf_1.state_dict(), 'critic1_p_params' + 'sac' + '.pth')
        # torch.save(self.qf_2.state_dict(), 'critic2_p_params' + 'sac' + '.pth')
        # torch.save(self.qf_target1.state_dict(), 'critic_target1_p_params' + 'sac' + '.pth')
        # torch.save(self.qf_target2.state_dict(), 'critic_target2_p_params' + 'sac' + '.pth')

    def test(self, test_frams):
        """Test the agent."""
        self.is_test = True
        self.env.step_n = test_frams-1
        # state = self.env.reset()
        state = self.state

        # # initial state for real model
        action, _ = self.select_action(state)
        next_state, reward, done, violation, violation_M, violation_N, voltage_M, voltage_N, grid_loss, new_state = self.step_model(action)

        state = new_state

        device = self.device  # for shortening the following lines

        scores_t = []
        violation_sum_s_t = []
        violation_sum_M_s_t = []
        violation_sum_N_s_t = []
        grid_loss_sum_s_t = []
        score = 0
        violation_sum = 0
        violation_sum_M = 0
        violation_sum_N = 0
        grid_loss_sum = 0

        violation_s_t = []
        violations_M_t = []
        violations_N_t = []
        grid_loses_t = []
        actions= []

        while self.env.step_n < 96*390:
            action, _ = self.select_action(state)
            next_state, reward, done, violation, violation_M, violation_N, voltage_M, voltage_N, grid_loss,  new_state = self.step_model(action)

            violation_s_t.append(violation)
            violations_M_t.append(violation_M)
            violations_N_t.append(violation_N)
            grid_loses_t.append(grid_loss)
            actions.append(action)

            # state = next_state
            state = new_state
            score += reward.sum()
            violation_sum = violation_sum + violation
            violation_sum_M = violation_sum_M + violation_M
            violation_sum_N = violation_sum_N + violation_N
            grid_loss_sum = grid_loss_sum + grid_loss

            if self.env.step_n % 96 == 0:
                scores_t.append(score)
                violation_sum_s_t.append(violation_sum)
                violation_sum_M_s_t.append(violation_sum_M)
                violation_sum_N_s_t.append(violation_sum_N)
                grid_loss_sum_s_t.append(grid_loss_sum)
                score = 0
                violation_sum = 0
                violation_sum_M = 0
                violation_sum_N = 0
                grid_loss_sum = 0

        def subplot(loc: int, title: str, values: List[float]):
            plt.subplot(loc)
            plt.title(title)
            plt.plot(values)

        subplot_params = [
            (151, f"scores_t", scores_t),
            (152, f"violation_sum_s_t", violation_sum_s_t),
            (153, f"violation_sum_M_s_t", violation_sum_M_s_t),
            (154, f"violation_sum_N_s_t", violation_sum_N_s_t),
            (155, "grid_loss_sum_s_t", grid_loss_sum_s_t)
        ]

        clear_output(True)
        plt.figure(figsize=(30, 6))
        for loc, title, values in subplot_params:
            subplot(loc, title, values)
        plt.show()

        data_te = {"scores_t": scores_t,
                   "violation_sum_s_t": violation_sum_s_t,
                   "violation_sum_M_s_t": violation_sum_M_s_t,
                   "violation_sum_N_s_t": violation_sum_N_s_t,
                   "grid_loss_sum_s_t": grid_loss_sum_s_t,
                   }

        data_test = DataFrame(data_te)
        data_test.to_csv('testsac'+str(self.env.name)+str(self.seed) +'.csv')

        data_te_step = {"violation_s_t": violation_s_t,
                   "violations_M_t": violations_M_t,
                   "violations_N_t": violations_N_t,
                   "grid_loses_t": grid_loses_t,
                   }
        data_test_step = DataFrame(data_te_step)
        data_test_step.to_csv('testsac_step' +str(self.env.name) + str(self.seed) + '.csv')
        data_test_step_action = DataFrame(actions)
        data_test_step_action.to_csv(
            'testsac_step_action' + str(self.env.name) + str(self.seed) + '.csv')

    def _target_soft_update(self):
        """Soft-update: target = tau*local + (1-tau)*target."""
        tau = self.tau

        # for t_param, l_param in zip(
        #         self.vf_target.parameters(), self.vf.parameters()
        # ):
        #     t_param.data.copy_(tau * l_param.data + (1.0 - tau) * t_param.data)
        for t_param, l_param in zip(
                self.qf_target1.parameters(), self.qf_1.parameters()
        ):
            t_param.data.copy_(tau * l_param.data + (1.0 - tau) * t_param.data)
        for t_param, l_param in zip(
                self.qf_target2.parameters(), self.qf_2.parameters()
        ):
            t_param.data.copy_(tau * l_param.data + (1.0 - tau) * t_param.data)

    def _plot(
            self,
            frame_idx: int,
            scores: List[float],
            violation_sum_s: List[float],
            violation_sum_M_s: List[float],
            violation_sum_N_s: List[float],
            grid_loss_sum_s: List[float],
            actor_losses: List[float],
            qf_losses: List[float],
            alpha_losses: List[float],
    ):
        """Plot the training progresses."""

        def subplot(loc: int, title: str, values: List[float]):
            plt.subplot(loc)
            plt.title(title)
            plt.plot(values)

        subplot_params = [
            (241, f"frame {frame_idx}. score: {np.mean(scores[-10:])}", scores),
            (242, f"actor_loss", actor_losses),
            (243, f"qf_loss", qf_losses),
            (244, "alpha_loss ", alpha_losses),
            (245, f"violation_sum_s {self.env.name}", violation_sum_s),
            (246, "violation_sum_M_s", violation_sum_M_s),
            (247, "violation_sum_N_s", violation_sum_N_s),
            (248, f"grid_loss_sum_s {np.mean(grid_loss_sum_s[-10:])}", grid_loss_sum_s),
        ]

        clear_output(True)
        plt.figure(figsize=(20, 10))
        for loc, title, values in subplot_params:
            subplot(loc, title, values)
        plt.show()

if __name__ == "__main__":
    load_pu = np.load('./opf_results/load96.npy')
    gene_pu = np.load('./opf_results/gen96.npy')

    # parameters
    num_frames = 96*300
    test_frames = 96*360
    memory_size = 30000
    batch_size = 128
    initial_random_steps = 96*20
    
    import argparse
    parser = argparse.ArgumentParser(description='manual to this script') 
    parser.add_argument("--id_policy", default=1, type=int) 
    parser.add_argument("--env_name", default=69, type=int) 
    args = parser.parse_args()

    env_name = args.env_name
    # torch.cuda.set_device(args.cudaid)

    if env_name == 69:
        ieee_model = pc.from_mpc('./opf_results/case69.mat', f_hz=50, casename_mpc_file='mpc', validate_conversion=False)
        id_iber = [51, 44, 13, 23, 54, 64]
        id_svc = [20,  61]
        cv = 30
    if env_name ==33:
        ieee_model = pc.from_mpc('./opf_results/case33_bw.mat', f_hz=50, casename_mpc_file='mpc', validate_conversion=False)
        id_iber = [17, 21, 24]
        id_svc = [32]
        cv = 10
    if env_name == 118:
        ieee_model = pc.from_mpc('./opf_results/case118zh.mat', f_hz=50, casename_mpc_file='mpc', validate_conversion=False)
        id_iber = [33, 50, 53, 68, 74, 97, 107, 111]
        id_svc = [44, 104]
        load_scale = 1
        gen_scale = 2
        cv = 10

    if env_name == 141:
        ieee_model = pc.from_mpc('./opf_results/case141.mat', f_hz=50, casename_mpc_file='mpc', validate_conversion=False)
        id_iber = [83, 67, 68, 70, 71, 81, 86, 99, 104,     8, 12, 118,  131,  122, 126, 136,  33,  139]
        id_svc =  [28, 40, 61, 75, 108, 126, 87]
        cv = 30

    #  id_policy   0 1 2 3
    #  0 the original SAC
    #  1 residual action small decision space
    #  2 residual critic
    #  3 residual action, equal decision space
    #  gamma_delta 0.1 0.2 0.3 0.4 0.5 0.6
        
    #  4 5    topology change
    #  6 7    0.3 0.4 parameter error 
    id_policy = args.id_policy
    # for gamma_delta in [1.0]:
    # for gamma_delta in [1.0, 0.5, 0.6, 0.7, 0.8, 0.9]:
    # for gamma_delta in [0.1, 0.04, 0.06, 0.08, 0.2, 0.3, 0.4]:
    for gamma_delta in [0.04, 0.08, 0.1, 0.6, 0.7, 0.8, 0.9, 1.0]:
    # for gamma_delta in [0.02, 0.06, 0.2, 0.3, 0.4, 0.5]:
    # for gamma_delta in [0.1, 0.2, 0.3, 0.4, 0.5,0.6, 0.7, 0.8, 0.9, 1.0]:
    # for gamma_delta in [0.6, 0.7, 0.8, 0.9, 1.0]:
        env = grid_case(load_pu,  gene_pu,  ieee_model, id_iber, id_svc)
        agent = SACAgent(
            env,
            memory_size,
            batch_size,
            initial_random_steps=initial_random_steps,
            seed = seed,
            gamma = 0,
            env_name = env_name
        )

        agent.train(num_frames, plotting_interval=40000, id_policy=id_policy, gamma_delta=gamma_delta)
        # agent.test(test_frames)


# f = open('agent.pkl', 'wb')
# pickle.dump(agent, f)
# f.close()
#  save buffer only eliminating voltage violation
# f = open('agentmemory33rand.pkl', 'wb')
# pickle.dump(agent.memory, f)
# f.close()
#
# f = open('agentmemory69rand.pkl', 'wb')
# pickle.dump(agent.memory, f)
# f.close()
# f = open('agentmemory'+str(env_name)+'randnoise'+str(noise)+'.pkl', 'wb')
# pickle.dump(agent.memory, f)
# f.close()

# f = open('agentmemory69expertnosie.pkl', 'wb')
# pickle.dump(agent.memory, f)
# f.close()
#
# fl = open('agentmemory.pkl', 'rb')
# memory1 = pickle.load(fl)
# fl.close()