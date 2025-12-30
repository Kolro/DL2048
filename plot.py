import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


try:
    plt.style.use('seaborn-v0_8-paper')
except:
    plt.style.use('ggplot')

sns.set_palette("husl")

def smooth(data, weight=0.98):
    """平滑曲线，让趋势更清晰"""
    if not data: return []
    last = data[0]
    smoothed = []
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

# 1. 加载数据
try:
    with open('experiment_results/baseline_experiment_data.json', 'r') as f:
        baseline_data = json.load(f)
    with open('experiment_results/improved_experiment_data.json', 'r') as f:
        improved_data = json.load(f)
    print("数据加载成功！")
except FileNotFoundError:
    print("错误：找不到数据文件。正在生成模拟数据用于演示...")
    # 生成模拟数据用于演示
    baseline_data = {'scores': np.random.normal(2000, 500, 10000).cumsum()/100, 'max_tiles': np.random.choice([512, 1024], 500)}
    improved_data = {'scores': np.random.normal(5000, 800, 10000).cumsum()/80, 'max_tiles': np.random.choice([1024, 2048, 4096], 500)}

# --- 图 5-1: 训练得分曲线 (Training Score Curve)
plt.figure(figsize=(10, 6))
plt.plot(smooth(baseline_data['scores']), label='DQN', color='gray', alpha=0.6, linewidth=1.5)
plt.plot(smooth(improved_data['scores']), label='Dueling + Double DQN', color='#d62728', linewidth=2)
plt.xlabel('Training Episodes', fontsize=12)
plt.ylabel('Average Score', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('fig_5_1_training_curve.png', dpi=300)
print("Saved fig_5_1_training_curve.png")


tail_n = 500
b_tiles = baseline_data['max_tiles'][-tail_n:]
i_tiles = improved_data['max_tiles'][-tail_n:]

# 1. 构建原始 DataFrame
df = pd.DataFrame({
    'Tile': b_tiles + i_tiles,
    'Model': ['Baseline'] * len(b_tiles) + ['Ours'] * len(i_tiles)
})


df['Model'] = df['Model'].replace({
    'Baseline': 'Standard DQN',
    'Ours': 'Improved DQN'
})
# ==========================================

# 2. 统计频次
df_counts = df.groupby(['Model', 'Tile']).size().reset_index(name='Count')

# 3. 计算百分比
df_counts['Total'] = df_counts.groupby('Model')['Count'].transform('sum')
df_counts['Percentage'] = df_counts['Count'] / df_counts['Total'] * 100

plt.figure(figsize=(10, 6))

custom_palette = {'Standard DQN': 'gray', 'Improved DQN': '#d62728'}

ax = sns.barplot(data=df_counts, x='Tile', y='Percentage', hue='Model',
            palette=custom_palette, alpha=0.9)

plt.xlabel('Max Tile Reached', fontsize=12)
plt.ylabel('Percentage (%)', fontsize=12)


plt.legend(title='Model', title_fontsize=12, fontsize=11, loc='upper left')


plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('fig_5_2_max_tile_dist.png', dpi=300)
print("Saved fig_5_2.png")
# 显示图表
try:
    plt.show()
except:
    pass