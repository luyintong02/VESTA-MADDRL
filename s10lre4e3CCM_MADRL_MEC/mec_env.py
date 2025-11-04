import numpy as np
from copy import deepcopy
LAMBDA_E = 0.5
LAMBDA_T = 0.5
MIN_SIZE = 1 #MB*1024*8
MAX_SIZE = 50 #MB*1024*8 #bits
MAX_CYCLE = 737.5 # cycles as in reference 
MIN_CYCLE = 300 # cycles (customized)
MIN_DDL = 0.1 # seconds
MAX_DDL = 1 # seconds
MIN_RES = 0.4 #GHz*10**9 #cycles per second
MAX_RES = 1.5 #GHz*10**9 #cycles per second
MAX_POWER = 24 # 10**(24/10) # 24 dBm converting 24 dB to watt(j/s)
MIN_POWER = 1 # 10**(1/10) # converting 1 dBm to watt(j/s)
CAPABILITY_E = 4#16.5 #GHz*10**9 #cycles per second
K_ENERGY_LOCAL = 5 * 1e-27 # no conversion
# maximum battery capacity and harvesting rate of devices
MAX_ENE =  3.2 # MJ*10**6 # in joules
MIN_ENE = 0.5 # MJ*10**6 # in joules
HARVEST_RATE = 0.001 # in joules

# to be checked for unit
MAX_GAIN = 14 # dB no units actually but conver to linear if it is dB but not dBm
MIN_GAIN = 5 # no units actually but conver to linear if it is dB
#NOISE_VARIANCE = 100 dBm  # if dB convert it to Watt, say that the gian is already divided by \ro, in the where part of the shannon
W_BANDWIDTH = 40 #MHZ

#server constraints
K_CHANNEL = 10 # number of channels
S_E = 400 #MB*1024*8 # server storage in MB, converted to bits
N_UNITS = 8 # number of processing units at server

ENV_MODE = "H2" # ["H2", "TOBM"]

MAX_STEPS = 10

# 服务相关常量
N_EDGES = 5  # 边缘设备数量
N_SERVICES = 3  # 服务类型数量
MAX_INSTANCES_PER_EDGE = 5  # 每个边缘设备最大服务实例数

class MecEnv(object):
    def __init__(self, n_agents, env_seed = None):     
        if env_seed is not None: 
            np.random.seed(env_seed)
        self.state_size = 7
        self.action_size = 3
        self.n_agents = n_agents
        self.W_BANDWIDTH = W_BANDWIDTH
        
        # 服务放置相关的状态
        self.current_placement = None
        self.service_demands = np.zeros((self.n_agents, N_SERVICES))  # 每个用户对服务的需求
        
        # state
        self.S_power = np.zeros(self.n_agents)
        self.Initial_energy = np.zeros(self.n_agents)
        self.S_energy = np.zeros(self.n_agents)
        self.S_gain = np.zeros(self.n_agents)
        self.S_size = np.zeros(self.n_agents)
        self.S_cycle = np.zeros(self.n_agents)  
        self.S_ddl = np.zeros(self.n_agents)
        self.S_res = np.zeros(self.n_agents)
        self.action_lower_bound = [0,  0.01, 0.01] #[0,  MIN_RES, MIN_POWER]
        self.action_higher_bound = [1, 1, 1] #[1, MAX_RES, MAX_POWER]        
        for n in range(self.n_agents):
            self.S_power[n] = np.random.uniform(MIN_POWER, MAX_POWER)
            self.Initial_energy[n] = np.random.uniform(MIN_ENE, MAX_ENE)
            self.S_gain[n] = np.random.uniform(MIN_GAIN, MAX_GAIN)
            self.S_res[n] = np.random.uniform(MIN_RES, MAX_RES)
            # 随机生成服务需求
            self.service_demands[n] = np.random.randint(0, 2, N_SERVICES)
    def update_service_placement(self, placement):
        """更新服务放置状态"""
        self.current_placement = placement
        
    def get_current_placement(self):
        """获取当前的服务放置状态"""
        return self.current_placement if self.current_placement is not None else np.zeros((N_EDGES, N_SERVICES))
        
    def reset_mec(self, eval_env_seed = None):# reset is used for the evaluating environment
        if eval_env_seed is not None:
            np.random.seed(eval_env_seed)
        self.step = 0
        
        # 重置服务放置状态
        self.current_placement = None
        
        for n in range(self.n_agents):
            self.S_size[n] =  np.random.uniform(MIN_SIZE, MAX_SIZE)
            self.S_cycle[n] = np.random.uniform(MIN_CYCLE, MAX_CYCLE)
            self.S_ddl[n] = np.random.uniform(MIN_DDL, MAX_DDL - MAX_DDL/10)
            self.S_energy[n] = deepcopy(self.Initial_energy[n]) 
            # 重新生成服务需求
            self.service_demands[n] = np.random.randint(0, 2, N_SERVICES)
        self.S_enery = np.clip(self.S_energy, MIN_ENE, MAX_ENE)
        State_ = []
        State_ = [[self.S_power[n], self.S_gain[n], self.S_energy[n], self.S_size[n], self.S_cycle[n], \
            self.S_ddl[n], self.S_res[n]] for n in range(self.n_agents)]
        State_ = np.array(State_)
        return State_
    def step_mec(self, action):
        """执行一步环境交互
        
        Args:
            action: numpy array, 形状为[n_agents, action_dim]
                   action_dim = edge_selection_dim + resource_dim
                   其中edge_selection_dim部分是one-hot向量，表示选择的边缘设备
                   resource_dim部分是资源请求
        """
        # 1. 提取动作分量
        edge_selection = action[:, :N_EDGES]  # [n_agents, n_edges]
        resource_actions = action[:, N_EDGES:]  # [n_agents, 2] (资源和功率)
        
        # 2. 从one-hot向量中获取选择的边缘设备
        selected_edges = np.argmax(edge_selection, axis=1)  # [n_agents]
        x_n = np.any(edge_selection > 0.5, axis=1).astype(float)  # [n_agents] 是否选择卸载
        
        # 3. 获取资源分配
        A_res = np.clip(resource_actions[:, 0], 0.01, 1.0)  # [n_agents] 资源分配
        A_power = np.clip(resource_actions[:, 1], 0.01, 1.0)  # [n_agents] 传输功率
        
        # 4. 计算本地执行时间
        Time_local = self.S_size * 8 * 1024 * self.S_cycle / (A_res * MAX_RES)
        
        # 5. 计算传输时间
        DataRate = np.maximum(
            self.W_BANDWIDTH * np.log2(1 + A_power * MAX_POWER * self.S_gain / (10**(-10))),
            0.01
        )
        Time_off = self.S_size * 8 * 1024 / DataRate
        
        # 6. 计算边缘执行时间
        Time_proc = self.S_size * 8 * 1024 * self.S_cycle / (CAPABILITY_E * 10**9)
        Time_finish = np.zeros(self.n_agents)
        
        if ENV_MODE == "H2":
            # 按传输时间排序
            SortedOff = np.argsort(Time_off)
            MECtime = np.zeros(N_UNITS)
            counting = 0
            
            # 处理卸载任务
            for i in range(self.n_agents):
                agent_idx = SortedOff[i]
                if x_n[agent_idx] >= 0.5 and counting < N_UNITS:
                    # 直接分配给空闲单元
                    Time_finish[agent_idx] = Time_off[agent_idx] + Time_proc[agent_idx]
                    MECtime[np.argmin(MECtime)] = Time_finish[agent_idx]
                    counting += 1
                elif x_n[agent_idx] >= 0.5:
                    # 需要等待其他任务完成
                    min_mec_time = np.min(MECtime)
                    min_mec_idx = np.argmin(MECtime)
                    Time_finish[agent_idx] = max(Time_off[agent_idx], min_mec_time) + Time_proc[agent_idx]
                    MECtime[min_mec_idx] = Time_finish[agent_idx]
            
            # 最终完成时间
            Time_n = np.where(x_n >= 0.5, Time_finish, Time_local)
            
        elif ENV_MODE == "TOBM":
            # 并发处理模式
            Time_n = np.where(x_n >= 0.5, Time_off + Time_proc, Time_local)
        else:
            print(ENV_MODE, " is unknown")
            exit()
        
        # 7. 归一化时间
        Time_n = np.clip(Time_n, 0, MAX_DDL) / MAX_DDL
        T_mean = np.mean(Time_n)
        
        # 8. 计算能量消耗
        Energy_local = K_ENERGY_LOCAL * self.S_size * 8 * 1024 * self.S_cycle * (A_res * MAX_RES)
        Energy_max_local = K_ENERGY_LOCAL * self.S_size * 8 * 1024 * self.S_cycle * (self.S_res * 10**9)
        Energy_off = A_power * MAX_POWER * Time_off
        Energy_n = np.where(x_n >= 0.5, Energy_off, Energy_local)
        
        # 9. 更新能量状态
        self.S_energy = np.clip(
            self.S_energy - Energy_n * 1e-6 + np.random.normal(HARVEST_RATE, 0, size=self.n_agents) * 1e-6,
            0, MAX_ENE
        )
        
        # 10. 处理能量耗尽的情况
        Time_n = np.where(self.S_energy <= 0, 1.0, Time_n)
        
        # 11. 计算惩罚项
        Time_penalty = np.maximum(Time_n - self.S_ddl/MAX_DDL, 0)
        Energy_penalty = np.maximum(MIN_ENE - self.S_energy, 0) * 10**6
        
        # 12. 计算违约率
        time_penalty_nonzero_count = np.count_nonzero(Time_penalty) / self.n_agents
        energy_penalty_nonzero_count = np.count_nonzero(Energy_penalty) / self.n_agents
        
        # 13. 计算奖励 - 重新设计更稳定的奖励函数
        # 使用更保守的归一化
        max_local_energy = K_ENERGY_LOCAL * MAX_SIZE * 8 * 1024 * MAX_CYCLE * MAX_RES
        norm_energy = np.clip(Energy_n / max_local_energy, 0, 1)
        norm_time = Time_n  # 已经归一化到[0,1]
        
        # 基础奖励：改为更积极的奖励设计
        # 时间奖励：优先考虑延迟性能
        time_reward = np.where(norm_time <= 0.8, 1.0 - norm_time, -2.0 * (norm_time - 0.8))
        
        # 能量奖励：鼓励节能但不过度惩罚
        energy_reward = np.where(norm_energy <= 0.7, 0.5 * (1.0 - norm_energy), -1.0 * (norm_energy - 0.7))
        
        # 组合基础奖励
        base_reward = LAMBDA_T * time_reward + LAMBDA_E * energy_reward
        
        # 约束违反惩罚：更温和的惩罚机制
        time_violation = np.where(Time_n > self.S_ddl/MAX_DDL, -0.5, 0.0)
        energy_violation = np.where(self.S_energy <= MIN_ENE * 0.1, -0.5, 0.0)
        
        # 负载均衡奖励：简化计算
        edge_loads = np.zeros(N_EDGES)
        total_offloaded = 0
        for i in range(self.n_agents):
            if x_n[i] >= 0.5:
                edge_loads[selected_edges[i]] += 1
                total_offloaded += 1
        
        # 负载均衡奖励
        if total_offloaded > 0:
            load_std = np.std(edge_loads)
            load_balance_reward = 0.3 * np.exp(-load_std / 5.0)  # 更温和的负载均衡奖励
        else:
            load_balance_reward = 0.1  # 保持小的基础奖励
        
        # 卸载率奖励：鼓励适度卸载
        offload_ratio = np.mean(x_n)
        if 0.3 <= offload_ratio <= 0.7:
            offload_reward = 0.2
        else:
            offload_reward = 0.2 - 0.1 * abs(offload_ratio - 0.5)
        
        # 最终奖励组合：确保有正向激励
        Reward = base_reward + time_violation + energy_violation + load_balance_reward + offload_reward
        
        # 奖励标准化到合理范围 [-1, 2]，更多正奖励
        Reward = np.tanh(Reward)  # 平滑化处理
        Reward = Reward + 0.2  # 增加基线奖励，避免总是负值
        
        # 限制奖励范围
        Reward = np.clip(Reward, -1.0, 2.0)
        
        # 14. 生成新任务
        for n in range(self.n_agents):
            self.S_size[n] = np.random.uniform(MIN_SIZE, MAX_SIZE)
            self.S_cycle[n] = np.random.uniform(MIN_CYCLE, MAX_CYCLE)
            self.S_ddl[n] = np.random.uniform(MIN_DDL, MAX_DDL - MAX_DDL/10)
            # 重新生成服务需求
            self.service_demands[n] = np.random.randint(0, 2, N_SERVICES)
        
        # 15. 准备下一个状态
        State_ = np.array([[
            self.S_power[n], self.S_gain[n], self.S_energy[n],
            self.S_size[n], self.S_cycle[n], self.S_ddl[n], self.S_res[n]
        ] for n in range(self.n_agents)])
        
        # 16. 更新步数
        self.step += 1
        done = self.step >= MAX_STEPS
        if done:
            self.step = 0
        
        return State_, Reward, done, energy_penalty_nonzero_count, time_penalty_nonzero_count