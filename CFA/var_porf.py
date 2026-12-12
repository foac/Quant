import numpy as np

# 假设 3 个资产的权重
w = np.array([0.5, 0.3, 0.2])

# 协方差矩阵
cov_matrix = np.array([
    [0.04, 0.01, 0.005],
    [0.01, 0.09, 0.02],
    [0.005, 0.02, 0.16]
])

# 组合方差
port_var = w.T @ cov_matrix @ w
port_std = np.sqrt(port_var)

# print(f"组合方差: {port_var:.6f}")
# print(f"组合标准差: {port_std:.6f}")
# print(f"协方差矩阵: {cov_matrix:.6f}")
print("协方差矩阵:\n", cov_matrix)