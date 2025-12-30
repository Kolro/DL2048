import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import math
import os
import sys
from tqdm import tqdm  # 进度条库，如果没有请 pip install tqdm



# 1. 游戏环境与模型定义 (保持一致)


class Game2048:
    def __init__(self):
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

    def step(self, action):
        temp_grid = self.grid.copy()
        step_score = 0
        if action == 0:  # Up
            temp_grid = np.rot90(temp_grid)
            temp_grid, step_score = self.move_left(temp_grid)
            temp_grid = np.rot90(temp_grid, -1)
        elif action == 1:  # Down
            temp_grid = np.rot90(temp_grid, -1)
            temp_grid, step_score = self.move_left(temp_grid)
            temp_grid = np.rot90(temp_grid)
        elif action == 2:  # Left
            temp_grid, step_score = self.move_left(temp_grid)
        elif action == 3:  # Right
            temp_grid = np.fliplr(temp_grid)
            temp_grid, step_score = self.move_left(temp_grid)
            temp_grid = np.fliplr(temp_grid)

        valid = False
        if not np.array_equal(self.grid, temp_grid):
            valid = True
            self.grid = temp_grid
            self.add_new_tile()
            self.score += step_score

        return self.grid, 0, self.is_game_over(), valid

    def is_game_over(self):
        if np.any(self.grid == 0): return False
        for i in range(4):
            for j in range(4):
                if i < 3 and self.grid[i][j] == self.grid[i + 1][j]: return False
                if j < 3 and self.grid[i][j] == self.grid[i][j + 1]: return False
        return True


# --- Baseline Model ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(16, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 4)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


# --- Improved Model ---
class DuelingCNN(nn.Module):
    def __init__(self):
        super(DuelingCNN, self).__init__()
        self.conv1 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.flatten_dim = 64 * 4 * 4
        self.hidden_dim = 256  # 确保这里是 256 以匹配权重文件
        self.value_fc = nn.Sequential(nn.Linear(self.flatten_dim, self.hidden_dim), nn.ReLU(),
                                      nn.Linear(self.hidden_dim, 1))
        self.advantage_fc = nn.Sequential(nn.Linear(self.flatten_dim, self.hidden_dim), nn.ReLU(),
                                          nn.Linear(self.hidden_dim, 4))

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = x.view(x.size(0), -1)
        value = self.value_fc(x)
        advantage = self.advantage_fc(x)
        q_vals = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_vals


# ==========================================
# 2. 评估逻辑
# ==========================================
def preprocess_state(grid, device):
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


def run_single_game(model, device):
    game = Game2048()
    grid = game.reset()
    done = False
    steps = 0
    max_steps = 5000  # 防止死循环

    while not done and steps < max_steps:
        state = preprocess_state(grid, device)
        with torch.no_grad():
            q_values = model(state)
            sorted_actions = torch.argsort(q_values, descending=True)[0].tolist()

        # 尝试动作直到成功
        for action in sorted_actions:
            grid, _, done, valid = game.step(action)
            if valid:
                break

        # 如果所有动作都无效，游戏结束
        if not valid:
            done = True

        steps += 1

    return np.max(game.grid)


def evaluate_model(model, device, episodes=500, desc="Evaluating"):
    max_tiles = []
    # 使用 tqdm 显示进度条
    for _ in tqdm(range(episodes), desc=desc, ncols=100):
        max_tile = run_single_game(model, device)
        max_tiles.append(max_tile)
    return max_tiles



# 3. 主程序：加载、评估、绘图

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")

    baseline_path = "experiment_results/baseline_experiment_model.pth"
    improved_path = "experiment_results/improved_experiment_model.pth"

    # 1. 加载模型
    print("-" * 30)
    print("Loading Models...")

    try:
        baseline_model = SimpleCNN().to(device)
        baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
        baseline_model.eval()
        print("Baseline Model Loaded.")
    except Exception as e:
        print(f"Failed to load Baseline: {e}")
        baseline_model = None

    try:
        improved_model = DuelingCNN().to(device)
        improved_model.load_state_dict(torch.load(improved_path, map_location=device))
        improved_model.eval()
        print("Improved Model Loaded.")
    except Exception as e:
        print(f"Failed to load Improved: {e}")
        improved_model = None

    if not baseline_model or not improved_model:
        print("Error: Could not load both models. Please check file paths.")
        sys.exit(1)

    # 2. 运行评估
    print("-" * 30)
    EPISODES = 1000
    print(f"Starting Evaluation ({EPISODES} games each)...")

    b_results = evaluate_model(baseline_model, device, EPISODES, desc="DQN")
    i_results = evaluate_model(improved_model, device, EPISODES, desc="Improved")

    # 3. 数据处理
    print("-" * 30)
    print("Processing Data...")

    df = pd.DataFrame({
        'Tile': b_results + i_results,
        'Model': ['DQN'] * len(b_results) + ['Improved'] * len(i_results)
    })

    # 统计每个 Tile 的出现次数和占比

    df = df[df['Tile'] >= 128]

    summary = df.groupby(['Model', 'Tile']).size().reset_index(name='Count')
    summary['Percentage'] = summary.groupby('Model')['Count'].transform(lambda x: x / x.sum() * 100)

    # 4. 打印 Markdown 表格
    print("\n=== Result Table (Copy to Paper) ===\n")
    pivot_table = summary.pivot(index='Tile', columns='Model', values='Percentage').fillna(0)
    # 按 Tile 大小排序
    pivot_table = pivot_table.sort_index(ascending=True)

    # 格式化打印
    print("| Max Tile | Baseline (%) | Improved (%) |")
    print("| :---: | :---: | :---: |")
    for tile, row in pivot_table.iterrows():
        b_val = row.get('DQN', 0)
        i_val = row.get('Improved', 0)
        # 高亮更优的结果
        b_str = f"**{b_val:.1f}**" if b_val > i_val else f"{b_val:.1f}"
        i_str = f"**{i_val:.1f}**" if i_val > b_val else f"{i_val:.1f}"
        print(f"| {int(tile)} | {b_str} | {i_str} |")
    print("\n" + "=" * 30)

    # 5. 绘制柱状图
    print("Generating Plot...")
    try:
        plt.style.use('seaborn-v0_8-paper')
    except:
        plt.style.use('ggplot')

    plt.figure(figsize=(10, 6))

    # 定义颜色
    colors = {'DQN': '#95a5a6', 'Improved': '#e74c3c'}

    ax = sns.barplot(data=summary, x='Tile', y='Percentage', hue='Model', palette=colors)

    # 添加数值标签
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', fontsize=9, padding=3)

    plt.xlabel('Max Tile Reached', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency (%)', fontsize=12, fontweight='bold')
    # plt.title(f'Figure 5-x: Max Tile Distribution over {EPISODES} Games', fontsize=14, pad=15)
    plt.legend(title='Agent', fontsize=11)
    plt.ylim(0, summary['Percentage'].max() * 1.15)  # 留出顶部空间放标签

    save_path = "experiment_results/max_tile_distribution_1000_games.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to: {save_path}")

    plt.show()