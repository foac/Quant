import numpy as np
from scipy import stats

# 数据
X_bar = 0.001      # 样本均值
mu_0 = 0           # 假设值
s = 0.0025         # 样本标准差
n = 250            # 样本量

# 计算 t 统计量
t_stat = (X_bar - mu_0) / (s / np.sqrt(n))

# 双尾 p 值
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n-1))
print(f"t 统计量: {t_stat:.4f}")
print(f"p 值: {p_value:.6f}")

# 决策
alpha = 0.05
if p_value < alpha:
    print("拒绝 H0：统计显著")
else:
    print("不拒绝 H0：不显著")