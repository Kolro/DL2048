import numpy as np
import random
import math
import time
import os
import json

from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# ==========================================
# 0. 全局配置与工具
# ==========================================
# 创建结果文件夹
RESULT_DIR = "experiment_results"
if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on Device: {device}")


# ==========================================
# 1. 游戏环境

class Game2048:
    def __init__(self, use_shaped_reward=False):
        """
        use_shaped_reward: True 使用改进后的奖励(单调性等), False 仅使用原始得分
        """
        self.use_shaped_reward = use_shaped_reward
        self.reset()

    def reset(self):
        self.grid = np.zeros((4, 4), dtype=int)
        self.score = 0
        self.add_new_tile()
        self.add_new_tile()
        return self.grid

    def add_new_tile(self):
        empty_cells = list(zip(*np.where(self.grid == 0)))
        if empty_cells:
            r, c = random.choice(empty_cells)
            self.grid[r, c] = 2 if random.random() < 0.9 else 4

    def compress(self, mat):
        new_mat = np.zeros((4, 4), dtype=int)
        for i in range(4):
            pos = 0
            for j in range(4):
                if mat[i][j] != 0:
                    new_mat[i][pos] = mat[i][j]
                    pos += 1
        return new_mat

    def merge(self, mat):
        score_gain = 0
        for i in range(4):
            for j in range(3):
                if mat[i][j] != 0 and mat[i][j] == mat[i][j + 1]:
                    mat[i][j] *= 2
                    score_gain += mat[i][j]
                    mat[i][j + 1] = 0
        return mat, score_gain

    def move_left(self, grid):
        grid = self.compress(grid)
        grid, score = self.merge(grid)
        grid = self.compress(grid)
        return grid, score

    def get_monotonicity_score(self, grid):
        score = 0
        for r in range(4):
            row = grid[r, :]
            if np.all(np.diff(row[row > 0]) >= 0) or np.all(np.diff(row[row > 0]) <= 0):
                score += 1
        for c in range(4):
            col = grid[:, c]
            if np.all(np.diff(col[col > 0]) >= 0) or np.all(np.diff(col[col > 0]) <= 0):
                score += 1
        return score

    def step(self, action):
        old_grid = self.grid.copy()
        temp_grid = self.grid.copy()
        step_score = 0

        # 1. 记录移动前最大数的位置
        max_val_before = np.max(self.grid)
        max_pos_before = np.argwhere(self.grid == max_val_before)

        # Action map: 0:Up, 1:Down, 2:Left, 3:Right
        if action == 0:
            temp_grid = np.rot90(temp_grid)
            temp_grid, step_score = self.move_left(temp_grid)
            temp_grid = np.rot90(temp_grid, -1)
        elif action == 1:
            temp_grid = np.rot90(temp_grid, -1)
            temp_grid, step_score = self.move_left(temp_grid)
            temp_grid = np.rot90(temp_grid)
        elif action == 2:
            temp_grid, step_score = self.move_left(temp_grid)
        elif action == 3:
            temp_grid = np.fliplr(temp_grid)
            temp_grid, step_score = self.move_left(temp_grid)
            temp_grid = np.fliplr(temp_grid)

        reward = 0
        done = False

        if not np.array_equal(old_grid, temp_grid):
            self.grid = temp_grid
            self.add_new_tile()
            self.score += step_score

            if self.use_shaped_reward:
                # === 改进组: 复合奖励 ===
                r_score = math.log2(step_score) if step_score > 0 else 0
                r_empty = len(list(zip(*np.where(self.grid == 0))))
                r_mono = self.get_monotonicity_score(self.grid)
                # 权重配置
                reward = r_score * 1.0 + r_empty * 2.0 + r_mono * 10.0
            else:

                reward = math.log2(step_score) if step_score > 0 else 0
        else:
            # 无效移动
            reward = -10.0 if self.use_shaped_reward else -1.0

        done = self.is_game_over()

        # 2. 检查移动后最大数的位置
        max_val_after = np.max(self.grid)
        max_pos_after = np.argwhere(self.grid == max_val_after)

        # 3. 施加惩罚
        # 假设我们希望最大数固定在左上角 (0,0)
        # 如果之前最大数在 (0,0)，现在不在了 -> 重罚
        corner_penalty = 0
        if 0 in self.grid[0][0:1]:  # 这里逻辑视情况而定，简单判定：
            # 更好的写法：如果当前最大值不在四个角落的任意一个
            corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
            is_in_corner = False
            for r, c in max_pos_after:
                if (r, c) in corners:
                    is_in_corner = True
                    break

            if not is_in_corner:
                corner_penalty = -50.0

        # 将 penalty 加到 total reward 里
        reward += corner_penalty

        return self.grid, reward, done

    def is_game_over(self):
        if np.any(self.grid == 0): return False
        for i in range(4):
            for j in range(4):
                if i < 3 and self.grid[i][j] == self.grid[i + 1][j]: return False
                if j < 3 and self.grid[i][j] == self.grid[i][j + 1]: return False
        return True


# ==========================================
# 2. 神经网络模型 (Models)
# ==========================================

# Model A: 基准组 - 简单 CNN
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(16, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 4)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# Model B: 改进组 - Dueling CNN
class DuelingCNN(nn.Module):
    def __init__(self):
        super(DuelingCNN, self).__init__()

        # === 1. 卷积层 (Feature Extractor) ===
        # 输入: 16通道 (One-Hot)
        # 输出: 64通道
        # 关键点: padding=1 保证 4x4 的尺寸不会变小
        self.conv1 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()

        # 第二层卷积: 64 -> 128
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()

        # 计算 Flatten 后的维度: 128个通道 * 4 * 4
        self.flatten_dim = 64 * 4 * 4

        # === 2. Dueling Heads ===
        # 分支A: Value
        self.value_fc = nn.Sequential(
            nn.Linear(self.flatten_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)  # 输出一个标量
        )

        # 分支B: Advantage
        self.advantage_fc = nn.Sequential(
            nn.Linear(self.flatten_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # 输出4个动作的值
        )

    def forward(self, x):
        # x shape: (Batch, 16, 4, 4)

        # 卷积提取特征
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))

        # 展平
        x = x.view(x.size(0), -1)

        # 分流计算 V 和 A
        value = self.value_fc(x)
        advantage = self.advantage_fc(x)

        # 聚合: Q = V + (A - mean(A))
        q_vals = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_vals


# ==========================================
# 3. 智能体 (Agent)
# ==========================================
class Agent:
    def __init__(self, model_type="simple", use_double_dqn=False, lr=1e-4):
        self.use_double_dqn = use_double_dqn
        self.model_type = model_type

        # 根据配置选择模型
        if model_type == "dueling_resnet":
            self.policy_net = DuelingCNN().to(device)
            self.target_net = DuelingCNN().to(device)
        else:
            self.policy_net = SimpleCNN().to(device)
            self.target_net = SimpleCNN().to(device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = deque(maxlen=50000)
        self.batch_size = 64
        self.gamma = 0.99

    def preprocess_state(self, grid):
        state_tensor = torch.zeros(1, 16, 4, 4)
        for r in range(4):
            for c in range(4):
                val = grid[r][c]
                if val > 0:
                    power = int(math.log2(val))
                    if power < 16:
                        state_tensor[0, power, r, c] = 1.0
                    else:
                        state_tensor[0, 15, r, c] = 1.0
        return state_tensor.to(device)

    def select_action(self, state, epsilon):
        if random.random() < epsilon:
            return random.randint(0, 3)
        with torch.no_grad():
            return self.policy_net(state).max(1)[1].item()

    def store_transition(self, state, action, reward, next_state, done):

        # 原始数据
        self.memory.append((state.cpu(), action, reward, next_state.cpu(), done))



        s_cpu = state.cpu().numpy()  # (1, 16, 4, 4)
        ns_cpu = next_state.cpu().numpy()



        s_flip = np.flip(s_cpu, axis=3).copy()  # axis 3 is width
        ns_flip = np.flip(ns_cpu, axis=3).copy()

        a_flip = action
        if action == 2:
            a_flip = 3
        elif action == 3:
            a_flip = 2

        # 存入翻转后的数据
        self.memory.append((torch.from_numpy(s_flip), a_flip, reward, torch.from_numpy(ns_flip), done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        batch = random.sample(self.memory, self.batch_size)
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = zip(*batch)

        state_batch = torch.cat(state_batch).to(device)
        next_state_batch = torch.cat(next_state_batch).to(device)
        action_batch = torch.LongTensor(action_batch).unsqueeze(1).to(device)
        reward_batch = torch.FloatTensor(reward_batch).unsqueeze(1).to(device)
        done_batch = torch.FloatTensor(done_batch).unsqueeze(1).to(device)

        q_values = self.policy_net(state_batch).gather(1, action_batch)

        # 核心区别：Double DQN vs Normal DQN
        with torch.no_grad():
            if self.use_double_dqn:
                # DDQN: Policy Net 选动作, Target Net 算分
                next_actions = self.policy_net(next_state_batch).max(1)[1].unsqueeze(1)
                next_q_values = self.target_net(next_state_batch).gather(1, next_actions)
            else:
                # Normal DQN: Target Net 选动作并算分
                next_q_values = self.target_net(next_state_batch).max(1)[0].unsqueeze(1)

            expected_q_values = reward_batch + (1 - done_batch) * self.gamma * next_q_values

        loss = F.mse_loss(q_values, expected_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


# ==========================================
# 4. 训练流程 (Training Runner)
# ==========================================
def run_experiment(config):
    exp_name = config["name"]
    print(f"\n{'=' * 20}\nStarting Experiment: {exp_name}\n{'=' * 20}")
    print(f"Config: {config}")

    game = Game2048(use_shaped_reward=config["shaped_reward"])
    agent = Agent(model_type=config["model"], use_double_dqn=config["double_dqn"], lr=config["lr"])

    # 记录数据字典
    history = {
        "episodes": [],
        "scores": [],
        "max_tiles": [],
        "losses": [],
        "epsilon": []
    }

    epsilon = config["eps_start"]
    eps_decay = config["eps_decay"]
    eps_min = config["eps_min"]

    start_time = time.time()

    for episode in range(config["episodes"]):
        grid = game.reset()
        state = agent.preprocess_state(grid)
        total_reward = 0
        total_loss = 0
        steps = 0

        while True:
            action = agent.select_action(state, epsilon)
            next_grid, reward, done = game.step(action)
            next_state = agent.preprocess_state(next_grid)

            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train_step()

            total_loss += loss
            state = next_state
            total_reward += reward
            steps += 1

            if done:
                # 更新 Epsilon
                epsilon = max(eps_min, epsilon * eps_decay)

                # 记录数据
                history["episodes"].append(episode)
                history["scores"].append(int(game.score))
                history["max_tiles"].append(int(np.max(game.grid)))
                history["losses"].append(total_loss / max(1, steps))
                history["epsilon"].append(epsilon)
                break

        if episode % config["target_update"] == 0:
            agent.update_target_net()

        # 打印进度
        if episode % 100 == 0:
            avg_score = np.mean(history["scores"][-100:])
            max_tile = np.max(history["max_tiles"][-100:])
            print(f"[{exp_name}] Ep {episode} | Avg Score: {avg_score:.1f} | Max Tile: {max_tile} | Eps: {epsilon:.3f}")

    duration = time.time() - start_time
    print(f"Experiment {exp_name} Finished in {duration:.2f} seconds.")

    # 保存数据
    json_path = os.path.join(RESULT_DIR, f"{exp_name}_data.json")
    with open(json_path, 'w') as f:
        json.dump(history, f)

    # 保存模型
    model_path = os.path.join(RESULT_DIR, f"{exp_name}_model.pth")
    torch.save(agent.policy_net.state_dict(), model_path)

    print(f"Saved data to {json_path}")
    print(f"Saved model to {model_path}")


# ==========================================
# 5. 主程序 (Main Execution)
# ==========================================
if __name__ == "__main__":
    # 配置 A: 基准组 (Baseline)
    # - 简单网络
    # - 普通 DQN
    # - 无 Reward Shaping (只有得分)
    # - Epsilon 衰减较慢 (模拟普通设置)
    baseline_config = {
        "name": "baseline_experiment",
        "model": "simple",
        "double_dqn": False,
        "shaped_reward": False,
        "lr": 1e-4,
        "episodes": 10000,
        "eps_start": 1.0,
        "eps_decay": 0.9995,
        "eps_min": 0.05,
        "target_update": 10
    }

    # 配置 B: 改进组 (Improved)
    # - Dueling ResNet
    # - Double DQN
    # - 开启 Reward Shaping (单调性 + 空地)
    # - Epsilon 衰减稍快
    improved_config = {
        "name": "improved_experiment",
        "model": "dueling_resnet",
        "double_dqn": True,
        "shaped_reward": True,
        "lr": 1e-4,
        "episodes": 6000,  # 建议服务器上跑 10000+
        "eps_start": 1.0,
        "eps_decay": 0.9993,
        "eps_min": 0.01,
        "target_update": 50
    }

    # 依次运行实验
    # print(">>> Starting Baseline Training...")
    # run_experiment(baseline_config)

    print("\n>>> Starting Improved Training...")
    run_experiment(improved_config)

    print("\nAll experiments done! Please check the 'experiment_results' folder.")