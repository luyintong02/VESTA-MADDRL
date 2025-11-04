import torch as th
from torch import nn

class ActorNetwork(nn.Module):
    """
    A network for actor
    """
    def __init__(self, state_dim, output_size, output_activation, init_w=3e-3):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_size)

        self.fc3.weight.data.uniform_(-init_w, init_w)
        self.fc3.bias.data.uniform_(-init_w, init_w)
        # activation function for the output
        self.output_activation = output_activation

    def __call__(self, state):
        out = nn.functional.relu(self.fc1(state))
        out = nn.functional.relu(self.fc2(out))
        if self.output_activation == nn.functional.softmax:
            out = self.output_activation(self.fc3(out), dim=-1)
        else:
            out = self.output_activation(self.fc3(out))
        return out

class CriticNetwork(nn.Module):
    """
    A network for critic that handles both service placement and task offloading actions
    """
    def __init__(self, state_dim, action_dim, pestate_dim, peraction_dim, init_w=3e-3):
        super(CriticNetwork, self).__init__()
        
        # 计算输入维度
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.pestate_dim = pestate_dim
        self.peraction_dim = peraction_dim
        
        # 使用分层网络结构
        # 1. 处理全局状态和动作
        self.global_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # 2. 处理个体状态和动作
        self.local_net = nn.Sequential(
            nn.Linear(pestate_dim + peraction_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 3. 合并网络
        self.combine_net = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 初始化最后一层
        self.combine_net[-1].weight.data.uniform_(-init_w, init_w)
        self.combine_net[-1].bias.data.uniform_(-init_w, init_w)

    def __call__(self, state, action, pestate, peaction):
        # 确保输入维度正确
        batch_size = state.size(0) if len(state.shape) > 1 else 1
        
        if len(state.shape) == 1:
            state = state.unsqueeze(0)
        if len(action.shape) == 1:
            action = action.unsqueeze(0)
        if len(pestate.shape) == 1:
            pestate = pestate.unsqueeze(0)
        if len(peaction.shape) == 1:
            peaction = peaction.unsqueeze(0)
            
        # 1. 处理全局信息
        global_input = th.cat([state, action], dim=1)
        global_features = self.global_net(global_input)
        
        # 2. 处理个体信息
        local_input = th.cat([pestate, peaction], dim=1)
        local_features = self.local_net(local_input)
        
        # 3. 合并特征
        combined_features = th.cat([global_features, local_features], dim=1)
        q_value = self.combine_net(combined_features)
        
        return q_value


