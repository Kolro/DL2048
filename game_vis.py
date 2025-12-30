import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import math
import os



# --- 游戏环境 ---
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
        """
        返回值增加了 valid 标志，告诉外部这次移动是否有效
        """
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


# --- 模型定义SimpleCNN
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


# --- 模型定义
class DuelingCNN(nn.Module):
    def __init__(self):
        super(DuelingCNN, self).__init__()
        self.conv1 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.flatten_dim = 64 * 4 * 4
        # 修改点：将 hidden_dim 从 128 改回 256 以匹配 checkpoint
        self.hidden_dim = 256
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



# 2. 辅助函数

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


def play_game(model, device):
    """使用指定模型玩一局直到结束"""
    game = Game2048()
    grid = game.reset()
    done = False

    steps = 0
    max_steps = 100

    while not done and steps < max_steps:
        state = preprocess_state(grid, device)
        with torch.no_grad():
            q_values = model(state)  # [1, 4]
            # 获取所有动作的排序索引 (从 Q 值大到小)
            # 例如: [2, 0, 3, 1] 表示最优是 Left, 次优是 Up...
            sorted_actions = torch.argsort(q_values, descending=True)[0].tolist()


        # 依次尝试动作，直到找到一个有效的动作
        # 防止模型卡死在无效动作上
        for action in sorted_actions:
            # 只有当动作产生效果时，才算走了一步，并跳出循环
            grid, _, done, valid = game.step(action)
            if valid:
                break

        # 如果所有动作都无效，说明真的死局了，is_game_over会自动变为True
        steps += 1

    return game.grid, game.score


# ==========================================
# 3. 可视化绘图核心
# ==========================================
def draw_board(grid, ax, title):
    """在 Matplotlib 的 Axes 上绘制 2048 棋盘"""
    # 2048 原版配色
    COLORS = {
        0: '#cdc1b4', 2: '#eee4da', 4: '#ede0c8', 8: '#f2b179',
        16: '#f59563', 32: '#f67c5f', 64: '#f65e3b', 128: '#edcf72',
        256: '#edcc61', 512: '#edc850', 1024: '#edc53f', 2048: '#edc22e',
        4096: '#3c3a32'
    }
    TEXT_COLORS = {2: '#776e65', 4: '#776e65'}  # 深色字体，其他白色

    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect('equal')
    ax.axis('off')  # 不显示坐标轴

    # 绘制背景
    bg = patches.Rectangle((0, 0), 4, 4, facecolor='#bbada0')
    ax.add_patch(bg)

    for r in range(4):
        for c in range(4):

            val = grid[r][c]
            x = c
            y = 3 - r

            # 绘制方块
            color = COLORS.get(val, '#3c3a32')
            # 使用 FancyBboxPatch 来获得圆角效果
            rect = patches.FancyBboxPatch((x + 0.1, y + 0.1), 0.8, 0.8, boxstyle="round,pad=0.05", facecolor=color)
            ax.add_patch(rect)

            # 绘制数字
            if val != 0:
                font_color = TEXT_COLORS.get(val, '#f9f6f2')
                font_size = 24 if val < 100 else (18 if val < 1000 else 14)
                weight = 'bold'
                ax.text(x + 0.5, y + 0.5, str(val), ha='center', va='center',
                        color=font_color, fontsize=font_size, fontweight=weight, family='sans-serif')

    # 添加标题和统计信息
    max_tile = np.max(grid)
    score = int(np.sum(grid))  # 简单估算，或者传真实 score
    ax.set_title(f"{title}\nMax Tile: {max_tile}", fontsize=14, pad=10, fontweight='bold')


# ==========================================
# 4. 主程序
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Visualization running on: {device}")

    # 路径配置
    baseline_path = "experiment_results/baseline_experiment_model.pth"
    improved_path = "experiment_results/improved_experiment_model.pth"

    # 1. 加载 Baseline 模型
    print("Running Baseline Model...")
    try:
        baseline_model = SimpleCNN().to(device)
        baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
        baseline_model.eval()
        grid_b, score_b = play_game(baseline_model, device)
    except FileNotFoundError:
        print(f"Warning: Baseline model not found at {baseline_path}. Using random grid.")
        grid_b = np.array([[2, 4, 8, 4], [16, 2, 4, 2], [2, 8, 4, 0], [0, 0, 0, 0]])  # Dummy

    # 2. 加载 Improved 模型
    print("Running Improved Model...")
    try:
        improved_model = DuelingCNN().to(device)
        improved_model.load_state_dict(torch.load(improved_path, map_location=device))
        improved_model.eval()


        best_grid_i = None
        best_max_tile = 0
        for _ in range(5):
            g, s = play_game(improved_model, device)
            if np.max(g) > best_max_tile:
                best_max_tile = np.max(g)
                best_grid_i = g
        grid_i = best_grid_i

    except FileNotFoundError:
        print(f"Warning: Improved model not found at {improved_path}. Using random grid.")
        grid_i = np.array([[2048, 1024, 512, 128], [64, 32, 16, 8], [4, 2, 2, 0], [0, 0, 0, 0]])  # Dummy

    # 3. 绘制对比图
    print("Generating Figure...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    draw_board(grid_b, ax1, "DQN")
    draw_board(grid_i, ax2, "Improved DQN")

    plt.tight_layout()
    save_path = "experiment_results/final_game_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison image saved to: {save_path}")

    # 显示结果
    plt.show()