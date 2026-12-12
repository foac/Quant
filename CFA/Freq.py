import pandas as pd
import numpy as np

# 假设有 310 个收益率数据
np.random.seed(42)
returns = np.random.normal(3, 4, 310)  # 均值 3%，标准差 4%

# 定义区间
bins = [-10, -5, 0, 5, 10, 15]
labels = ['-10 ~ -5', '-5 ~ 0', '0 ~ 5', '5 ~ 10', '10 ~ 15']

# 频率分布
freq_dist = pd.cut(returns, bins=bins, labels=labels, right=False).value_counts().sort_index()
relative_freq = freq_dist / len(returns)
cumulative_abs = freq_dist.cumsum()
cumulative_rel = relative_freq.cumsum()

# 汇总成表
df = pd.DataFrame({
    'Absolute Frequency': freq_dist,
    'Relative Frequency': relative_freq.apply(lambda x: f'{x:.2%}'),
    'Cumulative Absolute Frequency': cumulative_abs,
    'Cumulative Frequency': cumulative_rel.apply(lambda x: f'{x:.2%}')
})

print(df)
print(f"\nTotal: {freq_dist.sum()}, {relative_freq.sum():.2%}")