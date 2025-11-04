import torch
import torch.nn as nn
from torch.optim import Adam, RMSprop
import numpy as np
import random
from copy import deepcopy
from numpy import savetxt
from numpy import loadtxt
from utils import to_tensor_var
from Model import ActorNetwork, CriticNetwork
from prioritized_memory import Memory
from mec_env import ENV_MODE, K_CHANNEL, S_E, N_UNITS
import os
import glob
from torch.optim.lr_scheduler import StepLR

class CCM_MADDPG(object):
    def __init__(self, InfdexofResult, env, env_eval, n_agents, n_edges, n_services, state_dim, action_dim, action_lower_bound, action_higher_bound,
                 memory_capacity=10000, target_tau=0.005, reward_gamma=0.99, reward_scale=1., done_penalty=None,
                 actor_output_activation=torch.tanh, actor_lr=0.0003, critic_lr=0.0003,
                 optimizer_type="adam", max_grad_norm=0.5, batch_size=64, episodes_before_train=64,
                 epsilon_start=0.9, epsilon_end=0.01, epsilon_decay=None, use_cuda=False, 
                 max_instances_per_edge=5, edge_capacity=None):
        self.n_agents = n_agents  # 用户设备数量
        self.n_edges = n_edges    # 边缘设备数量
        self.n_services = n_services  # 服务类型数量
        self.max_instances_per_edge = max_instances_per_edge  # 每个边缘最大服务实例数
        
        # 边缘设备的资源容量配置
        if edge_capacity is None:
            self.edge_capacity = {
                'cpu': [100] * n_edges,    # CPU资源(单位:核心)
                'memory': [8] * n_edges,    # 内存资源(单位:GB)
                'bandwidth': [1000] * n_edges  # 带宽资源(单位:Mbps)
            }
        else:
            self.edge_capacity = edge_capacity
            
        self.env = env
        self.env_eval = env_eval
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 动作空间设计
        self.edge_selection_dim = n_edges  # 用于选择目标边缘设备
        self.resource_dim = 2  # 资源分配维度（资源分配 + 传输功率）
        self.total_action_dim = self.edge_selection_dim + self.resource_dim  # 总动作维度
        
        self.action_lower_bound = action_lower_bound
        self.action_higher_bound = action_higher_bound

        self.env_state = env.reset_mec()
        self.n_episodes = 0
        self.roll_out_n_steps = 1

        self.reward_gamma = reward_gamma
        self.reward_scale = reward_scale
        self.done_penalty = done_penalty

        self.memory = Memory(memory_capacity)
        self.actor_output_activation = actor_output_activation
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.optimizer_type = optimizer_type
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.episodes_before_train = episodes_before_train

        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.target_tau = target_tau

        # 添加学习率调度器
        self.actor_lr_scheduler = None
        self.critic_lr_scheduler = None
        
        # 改进的探索策略
        self.noise_scale = epsilon_start
        self.noise_decay = 0.995  # 每episode衰减0.5%
        self.min_noise = epsilon_end

        # 网络架构
        # 1. 服务放置Actor (每个边缘设备一个)
        self.placement_actors = []
        self.placement_actors_target = []
        for _ in range(self.n_edges):
            actor = ActorNetwork(self.state_dim, self.n_services, nn.functional.sigmoid)
            self.placement_actors.append(actor)
            self.placement_actors_target.append(deepcopy(actor))

        # 2. 任务卸载Actor (每个用户设备一个)
        self.offload_actors = []
        self.offload_actors_target = []
        for _ in range(self.n_agents):
            actor = ActorNetwork(self.state_dim, self.total_action_dim, self.actor_output_activation)
            self.offload_actors.append(actor)
            self.offload_actors_target.append(deepcopy(actor))

        # 3. Critic网络 (全局评价网络)
        critic_state_dim = self.n_agents * self.state_dim  # 全局状态维度
        critic_action_dim = self.n_agents * self.total_action_dim  # 全局动作维度
        critic_pestate_dim = self.state_dim  # 个体状态维度
        critic_peraction_dim = self.total_action_dim  # 个体动作维度
        
        self.critics = [CriticNetwork(
            critic_state_dim, 
            critic_action_dim,
            critic_pestate_dim,
            critic_peraction_dim
        )]
        self.critics_target = deepcopy(self.critics)

        # 优化器
        if optimizer_type == "adam":
            self.placement_actors_optimizer = [Adam(a.parameters(), lr=self.actor_lr) for a in self.placement_actors]
            self.offload_actors_optimizer = [Adam(a.parameters(), lr=self.actor_lr) for a in self.offload_actors]
            self.critics_optimizer = [Adam(c.parameters(), lr=self.critic_lr) for c in self.critics]
            
            # 添加学习率调度器
            self.actor_lr_scheduler = [StepLR(opt, step_size=500, gamma=0.9) for opt in self.placement_actors_optimizer + self.offload_actors_optimizer]
            self.critic_lr_scheduler = [StepLR(opt, step_size=500, gamma=0.9) for opt in self.critics_optimizer]
            
        elif optimizer_type == "rmsprop":
            self.placement_actors_optimizer = [RMSprop(a.parameters(), lr=self.actor_lr) for a in self.placement_actors]
            self.offload_actors_optimizer = [RMSprop(a.parameters(), lr=self.actor_lr) for a in self.offload_actors]
            self.critics_optimizer = [RMSprop(c.parameters(), lr=self.critic_lr) for c in self.critics]

        if self.use_cuda:
            for actor in self.placement_actors + self.placement_actors_target:
                actor.cuda()
            for actor in self.offload_actors + self.offload_actors_target:
                actor.cuda()
            for critic in self.critics + self.critics_target:
                critic.cuda()

        # 评估指标
        self.eval_episode_rewards = []
        self.server_episode_constraint_exceeds = []
        self.energy_episode_constraint_exceeds = []
        self.time_episode_constraint_exceeds = []
        self.placement_metrics = {
            'service_coverage': [],
            'resource_utilization': [],
            'placement_cost': []
        }
        # 每个边缘设备的指标
        self.edge_metrics = {
            'utilization': [[] for _ in range(n_edges)],
            'load_balance': [],
            'response_time': [[] for _ in range(n_edges)]
        }
        
        self.eval_step_rewards = []
        self.mean_rewards = []
        
        self.episodes = []
        self.Training_episodes = []
        
        self.Training_episode_rewards = []
        self.Training_step_rewards = []
        
        self.InfdexofResult = InfdexofResult
        self.results = []
        self.Training_results = []
        self.serverconstraints = []
        self.energyconstraints = []
        self.timeconstraints = []
        
        self.progress_callback = None
    def register_progress_callback(self, callback):
        """注册进度回调函数"""
        self.progress_callback = callback
    def interact(self, MAX_EPISODES, EPISODES_BEFORE_TRAIN, NUMBER_OF_EVAL_EPISODES):
        """训练交互循环"""
        # 创建检查点目录
        os.makedirs('checkpoints', exist_ok=True)
        
        # 检查是否有之前的检查点
        checkpoints = sorted(glob.glob('checkpoints/checkpoint_*.pth'))
        start_episode = 0
        
        if checkpoints:
            latest_checkpoint = checkpoints[-1]
            print(f"发现检查点: {latest_checkpoint}")
            start_episode = self.load_checkpoint(latest_checkpoint)
            print(f"从回合 {start_episode} 继续训练")
        
        while self.n_episodes < MAX_EPISODES:
            try:
                self.env_state = self.env.reset_mec()
                episode_reward = 0  # 使用单个变量跟踪回合奖励
                
                # 首先进行服务放置决策
                placement_action, _ = self.choose_action(self.env_state, False)
                self.env.update_service_placement(placement_action)
                
                if self.n_episodes >= EPISODES_BEFORE_TRAIN:
                    self.evaluate(NUMBER_OF_EVAL_EPISODES) 
                    
                    # 计算并更新进度（在evaluateAtTraining之前获取奖励）
                    if self.progress_callback is not None:
                        # 使用最近一个回合的奖励而不是平均值
                        latest_reward = self.Training_episode_rewards[-1] if self.Training_episode_rewards else 0
                        metrics = self.calculate_placement_metrics(placement_action, self.env_state)
                        self.progress_callback(
                            self.n_episodes,
                            latest_reward,
                            metrics['service_coverage'] * 100,  # 已经是比例，转换为百分比
                            metrics['resource_utilization'] * 100  # 已经是比例，转换为百分比
                        )
                    
                    # 在获取奖励后再清空列表
                    self.evaluateAtTraining(NUMBER_OF_EVAL_EPISODES)
                
                self.agent_rewards = [[] for n in range(self.n_agents)]   
                done = False
                
                while not done:
                    state = self.env_state
                    # 获取当前的服务放置状态
                    current_placement = self.get_current_placement()
                    
                    # 任务卸载决策
                    _, offload_action = self.choose_action(state, False)
                    next_state, reward, done, energy_exceeds, time_exceeds = self.env.step_mec(offload_action)
                    
                    # 保持奖励的原始范围，只处理无效值
                    reward = np.nan_to_num(reward, nan=0.0, posinf=3.0, neginf=-2.0)
                    total_reward = reward  # 不再clip，保持原始奖励信号
                    
                    # 累积回合奖励
                    episode_reward += np.mean(total_reward)
                    
                    if done:
                        # 适当调整回合奖励范围
                        episode_reward = np.clip(episode_reward, -30, 50)
                        self.Training_episode_rewards.append(episode_reward)
                        self.n_episodes += 1
                        
                        # 每100回合保存一次检查点
                        if self.n_episodes % 100 == 0:
                            self.save_checkpoint(self.n_episodes)
                    else:
                        self.env_state = next_state
                    
                    # 存储经验
                    self.append_sample(state, current_placement, offload_action, total_reward, next_state, done)
                    
                    # 训练网络
                    if self.n_episodes >= EPISODES_BEFORE_TRAIN:
                        self.train()
                        
            except Exception as e:
                print(f"训练过程中出现错误: {str(e)}")
                # 保存当前检查点
                self.save_checkpoint(self.n_episodes)
                raise e
    def _soft_update_target(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(
                (1. - self.target_tau) * t.data + self.target_tau * s.data)
    def append_sample(self, states, placement_actions, offload_actions, rewards, next_states, dones):
        """存储经验到回放缓冲区
        
        Args:
            states: [n_agents, state_dim] 当前状态
            placement_actions: [n_edges, n_services] 服务放置动作
            offload_actions: [n_agents, total_action_dim] 任务卸载动作
            rewards: [n_agents,] 奖励
            next_states: [n_agents, state_dim] 下一个状态
            dones: bool 是否结束
        """
        # 1. 转换为tensor并调整维度
        states_var = to_tensor_var(states, self.use_cuda).view(1, self.n_agents, self.state_dim)
        placement_actions_var = to_tensor_var(placement_actions, self.use_cuda).view(1, self.n_edges, self.n_services)
        offload_actions_var = to_tensor_var(offload_actions, self.use_cuda).view(1, self.n_agents, self.total_action_dim)
        rewards_var = to_tensor_var(rewards, self.use_cuda).view(1, self.n_agents)
        next_states_var = to_tensor_var(next_states, self.use_cuda).view(1, self.n_agents, self.state_dim)
        
        # 2. 准备Critic网络的输入
        # 全局状态和动作
        global_states = states_var.view(1, -1)  # [1, n_agents * state_dim]
        global_actions = offload_actions_var.view(1, -1)  # [1, n_agents * total_action_dim]
        global_next_states = next_states_var.view(1, -1)  # [1, n_agents * state_dim]
        
        # 个体状态和动作 (使用第一个智能体的数据)
        local_states = states_var[:, 0, :]  # [1, state_dim]
        local_actions = offload_actions_var[:, 0, :]  # [1, total_action_dim]
        local_next_states = next_states_var[:, 0, :]  # [1, state_dim]
        
        # 3. 计算下一个时间步的动作
        with torch.no_grad():
            # 获取下一个服务放置动作
            next_placement_actions = []
            for edge_id in range(self.n_edges):
                next_placement_action = self.placement_actors_target[edge_id](next_states_var[:, edge_id, :])
                next_placement_actions.append(next_placement_action)
            next_placement_actions_var = torch.cat(next_placement_actions, dim=1)  # [1, n_edges * n_services]
            
            # 获取下一个任务卸载动作
            next_offload_actions = []
            for agent_id in range(self.n_agents):
                next_offload_action = self.offload_actors_target[agent_id](next_states_var[:, agent_id, :])
                next_offload_actions.append(next_offload_action)
            next_offload_actions_var = torch.cat(next_offload_actions, dim=1)  # [1, n_agents * total_action_dim]
            
            # 准备下一个时间步的全局和局部动作
            next_global_actions = next_offload_actions_var  # [1, n_agents * total_action_dim]
            next_local_actions = next_offload_actions[0]  # [1, total_action_dim]
            
            # 计算目标Q值
            next_q = self.critics_target[0](
                global_next_states,
                next_global_actions,
                local_next_states,
                next_local_actions
            )
            target_q = rewards_var.mean() + (1 - dones) * self.reward_gamma * next_q
            
            # 计算当前Q值
            current_q = self.critics[0](
                global_states,
                global_actions,
                local_states,
                local_actions
            )
            
            # 计算TD误差
            td_error = (target_q - current_q).pow(2).mean().item()
        
        # 4. 存储经验
        self.memory.addorupdate(td_error, (states, placement_actions, offload_actions, rewards, next_states, dones))
    def train(self):
        """训练网络"""
        if self.n_episodes <= self.episodes_before_train:
            return
            
        # 1. 从经验池采样
        mini_batch, idxs, is_weights = self.memory.sample(self.batch_size)
        mini_batch = np.array(mini_batch, dtype=object).transpose()
        
        # 2. 准备数据
        states = np.vstack(mini_batch[0])  # [batch_size * n_agents, state_dim]
        placement_actions = np.vstack(mini_batch[1])  # [batch_size * n_edges, n_services]
        offload_actions = np.vstack(mini_batch[2])  # [batch_size * n_agents, total_action_dim]
        rewards = np.vstack(mini_batch[3])  # [batch_size * n_agents]
        next_states = np.vstack(mini_batch[4])  # [batch_size * n_agents, state_dim]
        dones = mini_batch[5].astype(int)  # [batch_size]
        
        # 3. 转换为tensor并调整维度
        states_var = to_tensor_var(states, self.use_cuda).view(self.batch_size, self.n_agents, -1)
        placement_actions_var = to_tensor_var(placement_actions, self.use_cuda).view(self.batch_size, self.n_edges, -1)
        offload_actions_var = to_tensor_var(offload_actions, self.use_cuda).view(self.batch_size, self.n_agents, -1)
        rewards_var = to_tensor_var(rewards, self.use_cuda).view(self.batch_size, self.n_agents)
        next_states_var = to_tensor_var(next_states, self.use_cuda).view(self.batch_size, self.n_agents, -1)
        dones_var = to_tensor_var(dones, self.use_cuda).view(self.batch_size, 1)
        is_weights_var = to_tensor_var(is_weights, self.use_cuda).view(self.batch_size, 1)
        
        # 4. 准备Critic网络的输入
        # 全局状态和动作
        global_states = states_var.view(self.batch_size, -1)  # [batch_size, n_agents * state_dim]
        global_actions = offload_actions_var.view(self.batch_size, -1)  # [batch_size, n_agents * total_action_dim]
        global_next_states = next_states_var.view(self.batch_size, -1)  # [batch_size, n_agents * state_dim]
        
        # 个体状态和动作
        local_states = states_var[:, 0, :]  # [batch_size, state_dim]
        local_actions = offload_actions_var[:, 0, :]  # [batch_size, total_action_dim]
        local_next_states = next_states_var[:, 0, :]  # [batch_size, state_dim]
        
        # 5. 计算目标Q值
        with torch.no_grad():
            # 获取下一个服务放置动作
            next_placement_actions = []
            for edge_id in range(self.n_edges):
                next_placement_action = self.placement_actors_target[edge_id](next_states_var[:, edge_id, :])
                next_placement_actions.append(next_placement_action)
            next_placement_actions_var = torch.cat(next_placement_actions, dim=1)  # [batch_size, n_edges * n_services]
            
            # 获取下一个任务卸载动作
            next_offload_actions = []
            for agent_id in range(self.n_agents):
                next_offload_action = self.offload_actors_target[agent_id](next_states_var[:, agent_id, :])
                next_offload_actions.append(next_offload_action)
            next_offload_actions_var = torch.cat(next_offload_actions, dim=1)  # [batch_size, n_agents * total_action_dim]
            
            # 准备下一个时间步的全局和局部动作
            next_global_actions = next_offload_actions_var  # [batch_size, n_agents * total_action_dim]
            next_local_actions = next_offload_actions[0]  # [batch_size, total_action_dim]
            
            # 计算目标Q值
            next_q = self.critics_target[0](
                global_next_states,
                next_global_actions,
                local_next_states,
                next_local_actions
            )
            target_q = rewards_var.mean(dim=1, keepdim=True) + (1 - dones_var) * self.reward_gamma * next_q
        
        # 6. 更新Critic网络
        current_q = self.critics[0](
            global_states,
            global_actions,
            local_states,
            local_actions
        )
        
        # 计算加权TD误差
        critic_loss = (is_weights_var * (current_q - target_q).pow(2)).mean()
        
        # 更新Critic
        self.critics_optimizer[0].zero_grad()
        critic_loss.backward()
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.critics[0].parameters(), self.max_grad_norm)
        self.critics_optimizer[0].step()
        
        # 7. 更新Actor网络
        # 更新服务放置Actor
        for edge_id in range(self.n_edges):
            self.placement_actors_optimizer[edge_id].zero_grad()
            
            # 获取当前边缘设备的新动作
            new_placement_action = self.placement_actors[edge_id](states_var[:, edge_id, :])
            
            # 准备完整的服务放置动作
            placement_actions_list = []
            for i in range(self.n_edges):
                if i == edge_id:
                    placement_actions_list.append(new_placement_action)
                else:
                    placement_actions_list.append(placement_actions_var[:, i, :].detach())
            new_placement_actions_var = torch.cat(placement_actions_list, dim=1)
            
            # 计算Actor损失
            actor_loss = -self.critics[0](
                global_states,
                global_actions.detach(),  # 固定任务卸载动作
                local_states,
                local_actions.detach()
            ).mean()
            
            # 更新Actor
            actor_loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.placement_actors[edge_id].parameters(), self.max_grad_norm)
            self.placement_actors_optimizer[edge_id].step()
        
        # 更新任务卸载Actor
        for agent_id in range(self.n_agents):
            self.offload_actors_optimizer[agent_id].zero_grad()
            
            # 获取当前智能体的新动作
            new_offload_action = self.offload_actors[agent_id](states_var[:, agent_id, :])
            
            # 准备完整的任务卸载动作
            offload_actions_list = []
            for i in range(self.n_agents):
                if i == agent_id:
                    offload_actions_list.append(new_offload_action)
                else:
                    offload_actions_list.append(offload_actions_var[:, i, :].detach())
            new_offload_actions_var = torch.cat(offload_actions_list, dim=1)
            
            # 准备新的全局和局部动作
            new_global_actions = new_offload_actions_var.view(self.batch_size, -1)
            new_local_actions = new_offload_action if agent_id == 0 else local_actions.detach()
            
            # 计算Actor损失
            actor_loss = -self.critics[0](
                global_states,
                new_global_actions,
                local_states,
                new_local_actions
            ).mean()
            
            # 更新Actor
            actor_loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.offload_actors[agent_id].parameters(), self.max_grad_norm)
            self.offload_actors_optimizer[agent_id].step()
        
        # 8. 软更新目标网络
        self._soft_update_target(self.critics_target[0], self.critics[0])
        for i in range(self.n_edges):
            self._soft_update_target(self.placement_actors_target[i], self.placement_actors[i])
        for i in range(self.n_agents):
            self._soft_update_target(self.offload_actors_target[i], self.offload_actors[i])
            
        # 9. 更新学习率调度器
        if hasattr(self, 'actor_lr_scheduler') and self.actor_lr_scheduler:
            for scheduler in self.actor_lr_scheduler:
                scheduler.step()
        if hasattr(self, 'critic_lr_scheduler') and self.critic_lr_scheduler:
            for scheduler in self.critic_lr_scheduler:
                scheduler.step()
        
        # 10. 梯度检查和记录
        if self.n_episodes % 100 == 0:
            print(f"Episode {self.n_episodes}: Actor LR={self.placement_actors_optimizer[0].param_groups[0]['lr']:.6f}, "
                  f"Critic LR={self.critics_optimizer[0].param_groups[0]['lr']:.6f}, "
                  f"Noise={self.noise_scale:.3f}")
    def save_models(self, path):
        checkpoint = {
            'actors': [actor.state_dict() for actor in self.placement_actors],
            'actors_target': [actor_target.state_dict() for actor_target in self.placement_actors_target],
            'critics': [critic.state_dict() for critic in self.critics],
            'critics_target': [critic_target.state_dict() for critic_target in self.critics_target],
            # Add other model parameters as needed
        }
        torch.save(checkpoint, path)    
        
    def check_parameter_difference(self, model, loaded_state_dict):
        current_state_dict = model.state_dict()
        for name, param in current_state_dict.items():
            if name in loaded_state_dict:
                if not torch.equal(param, loaded_state_dict[name]):
                    #print(f"Parameter '{name}' has changed since the last checkpoint.")
                    return 1
                else:
                    #print(f"Parameter '{name}' has not changed since the last checkpoint.")
                    return 0
            else:
                print(f"Parameter '{name}' is not present in the loaded checkpoint.")
                exit()
            
    def getactionbound(self, a, b, x, i):
        x = (x - a) * (self.action_higher_bound[i] - self.action_lower_bound[i]) / (b - a) \
            + self.action_lower_bound[i]
        return x

    # choose an action based on state with random noise added for exploration in training
    def choose_action(self, state, evaluation):
        """选择动作，包括服务放置和任务卸载决策"""
        # 确保状态维度正确 [batch_size, n_agents, state_dim]
        if len(state.shape) == 2:
            state = state.reshape(1, -1, state.shape[-1])
        state_var = to_tensor_var(state, self.use_cuda)
        
        # 1. 服务放置决策
        placement_actions = []
        for edge_id in range(self.n_edges):
            action = self.placement_actors[edge_id](state_var[:, edge_id, :])
            if not evaluation:
                noise = torch.randn_like(action) * self.get_exploration_noise()
                action = torch.clamp(action + noise, 0, 1)
            placement_actions.append(action)
        placement_action = torch.cat(placement_actions, dim=1)
        
        # 2. 任务卸载决策
        offload_actions = []
        for agent_id in range(self.n_agents):
            action = self.offload_actors[agent_id](state_var[:, agent_id, :])
            if not evaluation:
                noise = torch.randn_like(action) * self.get_exploration_noise()
                action = torch.clamp(action + noise, -1, 1)
            offload_actions.append(action)
        offload_action = torch.cat(offload_actions, dim=1)
        
        # 3. 处理边缘选择
        edge_selection = offload_action[:, :self.n_edges]
        resource_request = offload_action[:, self.n_edges:]
        
        # 4. 转换为one-hot向量
        edge_probs = nn.functional.softmax(edge_selection, dim=1)
        if evaluation:
            edge_selection = torch.zeros_like(edge_probs).scatter_(
                1, edge_probs.max(1)[1].unsqueeze(1), 1
            )
        else:
            edge_selection = torch.zeros_like(edge_probs)
            for i in range(state_var.size(0)):
                selected_edge = torch.multinomial(edge_probs[i], 1)
                edge_selection[i, selected_edge] = 1
        
        # 5. 组合最终动作
        final_action = torch.cat([edge_selection, resource_request], dim=1)
        
        # 6. 转换为numpy并调整维度
        if self.use_cuda:
            placement_action = placement_action.cpu()
            final_action = final_action.cpu()
        
        placement_action = placement_action.detach().numpy()
        final_action = final_action.detach().numpy()
        
        # 调整维度为 [n_agents, action_dim]
        if len(final_action.shape) == 2:
            final_action = final_action.reshape(self.n_agents, -1)
        
        return placement_action, final_action

    def get_exploration_noise(self):
        """获取自适应探索噪声"""
        # 更新噪声尺度
        self.noise_scale = max(self.noise_scale * self.noise_decay, self.min_noise)
        return self.noise_scale

    def evaluate(self, EVAL_EPISODES):
        """评估当前策略
        
        Args:
            EVAL_EPISODES: 评估的回合数
        """
        # 重置评估指标
        self.eval_episode_rewards = []
        self.server_episode_constraint_exceeds = []
        self.energy_episode_constraint_exceeds = []
        self.time_episode_constraint_exceeds = []
        placement_metrics_list = []
        edge_metrics_list = []
        
        # 进行多回合评估
        for _ in range(EVAL_EPISODES):
            # 重置环境
            state = self.env_eval.reset_mec()
            episode_reward = 0
            server_exceeds = 0
            energy_exceeds = 0
            time_exceeds = 0
            
            # 一个回合的交互
            done = False
            while not done:
                # 获取动作
                placement_action, offload_action = self.choose_action(state, evaluation=True)
                
                # 更新服务放置
                self.env_eval.update_service_placement(placement_action)
                
                # 执行动作
                next_state, reward, done, energy_exceed, time_exceed = self.env_eval.step_mec(offload_action)
                
                # 计算指标
                placement_metrics = self.calculate_placement_metrics(placement_action, state)
                edge_metrics = self.calculate_edge_metrics(state, offload_action[:, :self.n_edges], offload_action[:, self.n_edges:])
                
                # 确保奖励是有效值
                reward = np.nan_to_num(reward, nan=0.0, posinf=1.0, neginf=-1.0)
                reward = np.clip(reward, -5, 5)  # 限制奖励范围
                
                # 累积奖励和违约次数
                episode_reward += np.mean(reward)
                energy_exceeds += energy_exceed
                time_exceeds += time_exceed
                
                # 保存指标
                placement_metrics_list.append(placement_metrics)
                edge_metrics_list.append(edge_metrics)
                
                # 更新状态
                state = next_state
            
            # 保存回合指标
            self.eval_episode_rewards.append(episode_reward)
            self.energy_episode_constraint_exceeds.append(energy_exceeds)
            self.time_episode_constraint_exceeds.append(time_exceeds)
        
        # 计算平均指标 (处理无效值)
        valid_rewards = np.array([r for r in self.eval_episode_rewards if not np.isnan(r) and not np.isinf(r)])
        mean_reward = np.mean(valid_rewards) if len(valid_rewards) > 0 else 0.0
        
        mean_energy_exceeds = np.mean(self.energy_episode_constraint_exceeds)
        mean_time_exceeds = np.mean(self.time_episode_constraint_exceeds)
        
        # 计算服务放置指标的平均值 (确保在[0,1]范围内)
        mean_service_coverage = np.clip(np.mean([m['service_coverage'] for m in placement_metrics_list]), 0, 1)
        mean_resource_utilization = np.clip(np.mean([m['resource_utilization'] for m in placement_metrics_list]), 0, 1)
        mean_placement_cost = np.clip(np.mean([m['placement_cost'] for m in placement_metrics_list]), 0, 1)
        
        # 计算边缘设备指标的平均值
        mean_edge_utilization = np.clip(np.mean([m['utilization'] for m in edge_metrics_list], axis=0), 0, 1)
        mean_load_balance = np.mean([m['load_balance'] for m in edge_metrics_list])
        mean_response_time = np.clip(np.mean([m['response_time'] for m in edge_metrics_list], axis=0), 0, 10)
        
        # 保存评估结果
        self.results.append([
            self.n_episodes,
            mean_reward,
            mean_energy_exceeds,
            mean_time_exceeds,
            mean_service_coverage,
            mean_resource_utilization,
            mean_placement_cost,
            mean_load_balance
        ])
        
        # 更新边缘设备指标
        for edge_id in range(self.n_edges):
            self.edge_metrics['utilization'][edge_id].append(mean_edge_utilization[edge_id])
            self.edge_metrics['response_time'][edge_id].append(mean_response_time[edge_id])
        self.edge_metrics['load_balance'].append(mean_load_balance)
        
        # 保存评估指标
        self.placement_metrics['service_coverage'].append(mean_service_coverage)
        self.placement_metrics['resource_utilization'].append(mean_resource_utilization)
        self.placement_metrics['placement_cost'].append(mean_placement_cost)
        
        # 保存到文件
        savetxt(f'results/result{self.InfdexofResult}.csv', self.results, delimiter=',')
        
        # 保存placement metrics为numpy文件
        os.makedirs('./CSV/placement_metrics', exist_ok=True)
        if self.placement_metrics['service_coverage']:
            np.save(f'./CSV/placement_metrics/service_coverage_{self.InfdexofResult}.npy', 
                   np.array(self.placement_metrics['service_coverage']))
        if self.placement_metrics['resource_utilization']:
            np.save(f'./CSV/placement_metrics/resource_utilization_{self.InfdexofResult}.npy', 
                   np.array(self.placement_metrics['resource_utilization']))
        if self.placement_metrics['placement_cost']:
            np.save(f'./CSV/placement_metrics/placement_cost_{self.InfdexofResult}.npy', 
                   np.array(self.placement_metrics['placement_cost']))
    def evaluateAtTraining(self, EVAL_EPISODES):
        # 确保有奖励值
        if not self.Training_episode_rewards:
            mean_reward = 0.0
        else:
            # 过滤掉无效值
            valid_rewards = np.array([r for r in self.Training_episode_rewards if not np.isnan(r) and not np.isinf(r)])
            if len(valid_rewards) > 0:
                mean_reward = np.mean(valid_rewards)
            else:
                mean_reward = 0.0
        
        self.Training_episode_rewards = []
        self.Training_episodes.append(self.n_episodes+1)
        self.Training_results.append(mean_reward)
        
        # 保存结果前也过滤无效值
        valid_results = np.array([r for r in self.Training_results if not np.isnan(r) and not np.isinf(r)])
        if len(valid_results) == 0:
            valid_results = np.array([0.0])
            
        savetxt('./CSV/AtTraining/CCM_MADRL'+self.InfdexofResult+'.csv', valid_results)
    def choose_placement_action(self, state, evaluation):
        """选择服务放置动作"""
        placement_state_var = to_tensor_var([state], self.use_cuda)
        placement_action = np.zeros((self.n_edges, self.n_services))
        
        # 获取每个边缘设备的服务放置决策
        for edge_id in range(self.n_edges):
            action_var = self.placement_actors[edge_id](placement_state_var[:,edge_id,:])
            if self.use_cuda:
                placement_action[edge_id] = action_var.data.cpu().numpy()[0]
            else:
                placement_action[edge_id] = action_var.data.numpy()[0]
        
        if not evaluation:
            # 添加探索噪声
            epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                                      np.exp(-1. * self.n_episodes / self.epsilon_decay)
            noise = np.random.randn(self.n_edges, self.n_services) * epsilon
            placement_action = np.clip(placement_action + noise, 0, 1)  # 确保在[0,1]范围内
        
        # 约束处理
        for edge_id in range(self.n_edges):
            # 将放置决策转换为整数
            instances = np.round(placement_action[edge_id])
            # 确保不超过每个边缘的最大实例数
            if np.sum(instances) > self.max_instances_per_edge:
                # 根据价值排序选择最重要的服务
                sorted_indices = np.argsort(placement_action[edge_id])[::-1]
                instances[sorted_indices[self.max_instances_per_edge:]] = 0
            placement_action[edge_id] = instances
        
        return placement_action

    def calculate_placement_metrics(self, placement_action, state):
        """计算服务放置相关的指标"""
        if placement_action is None:
            return {
                'service_coverage': 0.0,
                'resource_utilization': 0.0,
                'placement_cost': 0.0
            }
            
        # 服务覆盖率：简化为放置的服务实例数与所需服务数的比例
        # 假设每个agent都需要一个服务实例
        total_services_needed = self.n_agents  # 简化假设
        services_covered = np.sum(placement_action)
        coverage = np.clip(services_covered / total_services_needed, 0, 1) if total_services_needed > 0 else 1.0
        
        # 资源利用率：每个边缘设备的利用率
        edge_utilizations = []
        for edge_placement in placement_action:
            instances = np.sum(edge_placement)
            utilization = instances / self.max_instances_per_edge  
            edge_utilizations.append(utilization)
        resource_utilization = np.mean(edge_utilizations)
        
        # 确保resource_utilization在合理范围内
        resource_utilization = np.clip(resource_utilization, 0, 1)
        
        # 放置成本 (归一化到[0,1]范围)
        total_instances = np.sum(placement_action)
        max_possible_instances = self.n_edges * self.max_instances_per_edge
        placement_cost = np.clip(total_instances / max_possible_instances, 0, 1)
        
        return {
            'service_coverage': coverage,
            'resource_utilization': resource_utilization,
            'placement_cost': placement_cost
        }

    def calculate_edge_metrics(self, state, edge_selection, resource_request):
        """计算每个边缘设备的性能指标"""
        edge_metrics = {
            'utilization': np.zeros(self.n_edges),
            'load_balance': 0,
            'response_time': np.zeros(self.n_edges)
        }
        
        total_utilization = 0
        active_edges = 0
        
        # 计算每个边缘的资源利用率
        for edge_id in range(self.n_edges):
            selected_agents = np.where(edge_selection[:, edge_id] == 1)[0]
            if len(selected_agents) > 0:
                active_edges += 1
                # CPU利用率
                cpu_usage = np.sum(state[selected_agents, 3]) / (self.edge_capacity['cpu'][edge_id] + 1e-10)
                # 带宽利用率
                bandwidth_usage = np.sum(resource_request[selected_agents, 0]) / (self.edge_capacity['bandwidth'][edge_id] + 1e-10)
                # 综合利用率 (添加clip以确保在[0,1]范围内)
                edge_metrics['utilization'][edge_id] = np.clip((cpu_usage + bandwidth_usage) / 2, 0, 1)
                total_utilization += edge_metrics['utilization'][edge_id]
                
                # 计算响应时间 (添加clip以避免过大的值)
                processing_time = np.sum(state[selected_agents, 3]) / (self.edge_capacity['cpu'][edge_id] + 1e-10)
                transmission_time = np.sum(state[selected_agents, 2]) / (self.edge_capacity['bandwidth'][edge_id] + 1e-10)
                edge_metrics['response_time'][edge_id] = np.clip(processing_time + transmission_time, 0, 10)
        
        # 计算负载均衡度 (使用变异系数代替标准差)
        if active_edges > 0:
            mean_utilization = total_utilization / active_edges
            if mean_utilization > 0:
                variance = np.sum((edge_metrics['utilization'] - mean_utilization) ** 2) / active_edges
                edge_metrics['load_balance'] = np.sqrt(variance) / (mean_utilization + 1e-10)
            else:
                edge_metrics['load_balance'] = 0
        else:
            edge_metrics['load_balance'] = 0
        
        return edge_metrics

    def calculate_reward_with_edge_metrics(self, state, edge_selection, resource_request, base_reward):
        """计算考虑边缘设备性能的奖励"""
        edge_metrics = self.calculate_edge_metrics(state, edge_selection, resource_request)
        
        # 计算服务放置效果
        placement_metrics = self.calculate_placement_metrics(self.get_current_placement(), state)
        
        # 奖励组成部分
        utilization_reward = np.mean(edge_metrics['utilization'])  # 鼓励高资源利用率
        balance_reward = np.exp(-edge_metrics['load_balance']) - 0.5  # 鼓励负载均衡
        response_time_penalty = -np.mean(edge_metrics['response_time']) / 10  # 惩罚高响应时间
        
        # 服务放置奖励
        coverage_reward = placement_metrics['service_coverage'] - 0.5  # 鼓励高服务覆盖率
        placement_penalty = -placement_metrics['placement_cost'] / 10  # 惩罚高放置成本
        
        # 综合奖励 (添加权重)
        edge_reward = (
            0.3 * utilization_reward + 
            0.2 * balance_reward + 
            0.2 * response_time_penalty +
            0.2 * coverage_reward +
            0.1 * placement_penalty
        )
        
        # 结合原有奖励 (调整权重)
        total_reward = 0.7 * base_reward + 0.3 * edge_reward
        
        # 确保奖励在合理范围内
        total_reward = np.clip(total_reward, -5, 5)
        
        return total_reward, edge_metrics

    def save_checkpoint(self, episode):
        """保存检查点
        
        Args:
            episode: 当前回合数
        """
        checkpoint = {
            'episode': episode,
            'placement_actors_state_dict': [actor.state_dict() for actor in self.placement_actors],
            'offload_actors_state_dict': [actor.state_dict() for actor in self.offload_actors],
            'placement_actors_target_state_dict': [actor.state_dict() for actor in self.placement_actors_target],
            'offload_actors_target_state_dict': [actor.state_dict() for actor in self.offload_actors_target],
            'critics_state_dict': [critic.state_dict() for critic in self.critics],
            'critics_target_state_dict': [critic.state_dict() for critic in self.critics_target],
            'placement_actors_optimizer_state_dict': [opt.state_dict() for opt in self.placement_actors_optimizer],
            'offload_actors_optimizer_state_dict': [opt.state_dict() for opt in self.offload_actors_optimizer],
            'critics_optimizer_state_dict': [opt.state_dict() for opt in self.critics_optimizer],
            'memory': self.memory,
            'results': self.results,
            'eval_episode_rewards': self.eval_episode_rewards,
            'placement_metrics': self.placement_metrics,
            'edge_metrics': self.edge_metrics
        }
        torch.save(checkpoint, f'checkpoints/checkpoint_{episode}.pth')
        
    def load_checkpoint(self, checkpoint_path):
        """加载检查点
        
        Args:
            checkpoint_path: 检查点文件路径
        """
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        
        # 加载网络参数
        for i, state_dict in enumerate(checkpoint['placement_actors_state_dict']):
            self.placement_actors[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['offload_actors_state_dict']):
            self.offload_actors[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['placement_actors_target_state_dict']):
            self.placement_actors_target[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['offload_actors_target_state_dict']):
            self.offload_actors_target[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['critics_state_dict']):
            self.critics[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['critics_target_state_dict']):
            self.critics_target[i].load_state_dict(state_dict)
            
        # 加载优化器状态
        for i, state_dict in enumerate(checkpoint['placement_actors_optimizer_state_dict']):
            self.placement_actors_optimizer[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['offload_actors_optimizer_state_dict']):
            self.offload_actors_optimizer[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['critics_optimizer_state_dict']):
            self.critics_optimizer[i].load_state_dict(state_dict)
            
        # 加载其他状态
        self.memory = checkpoint['memory']
        self.results = checkpoint['results']
        self.eval_episode_rewards = checkpoint['eval_episode_rewards']
        self.placement_metrics = checkpoint['placement_metrics']
        self.edge_metrics = checkpoint['edge_metrics']
        
        return checkpoint['episode']
                                        
    def get_current_placement(self):
        """获取当前的服务放置状态"""
        if hasattr(self.env, 'current_placement') and self.env.current_placement is not None:
            return self.env.current_placement
        else:
            return np.zeros((self.n_edges, self.n_services))  # 正确的形状
