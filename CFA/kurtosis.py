import numpy as np
from scipy import stats

# 正态分布数据
normal_data = np.random.normal(0, 1, 1000)
print(f"正态分布峰度: {stats.kurtosis(normal_data, fisher=False):.4f}")  # 约 3

# 尖峰厚尾数据（t分布）
fat_tail_data = np.random.standard_t(df=3, size=1000)
print(f"厚尾分布峰度: {stats.kurtosis(fat_tail_data, fisher=False):.4f}")  # > 3

# 超额峰度（fisher=True 自动减 3）
print(f"超额峰度: {stats.kurtosis(normal_data):.4f}")  # 约 0