import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 1. 数据加载 ==========
data_raw = pd.read_csv("data/510300.csv")
data_raw['date'] = pd.to_datetime(data_raw['date'])
data_raw = data_raw.set_index('date').sort_index()
data_raw = data_raw.loc['2018-01-01':'2024-01-01']

print(f"数据行数: {len(data_raw)}")


# ========== 2. 回测函数 ==========
def run_backtest(data_raw, short, long, cost=0.001):
    """
    对给定参数组合跑回测，返回绩效指标。
    """
    data = data_raw.copy()
    
    # 因子
    data['MA_short'] = data['close'].rolling(short).mean()
    data['MA_long'] = data['close'].rolling(long).mean()
    
    # 信号
    data['signal'] = np.where(data['MA_short'] > data['MA_long'], 1, 0)
    data['position'] = data['signal'].shift(1)
    
    # 收益
    data['daily_return'] = data['close'].pct_change().fillna(0)
    data['trade'] = data['position'].diff().abs().fillna(0) 
    # 1 with trade; 0 wo trade; used for cost calculaiton
    # abs():交易成本不分买卖方向，所以取绝对值。
    # fillna(0):第一行没有交易，所以填 0。
    data['strategy_return'] = data['position'] * data['daily_return'] - data['trade'] * cost
    
    # 净值
    data['cum_strategy'] = (1 + data['strategy_return']).cumprod()
    data = data.dropna(subset=['cum_strategy'])
    
    if len(data) < 100:
        return None
    
    # 绩效
    n_days = len(data)
    annual = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1
    vol = data['strategy_return'].std() * np.sqrt(252)
    sharpe = annual / vol if vol > 0 else 0
    running_max = data['cum_strategy'].cummax()
    mdd = ((data['cum_strategy'] - running_max) / running_max).min()
    trades = int(data['trade'].sum())
    
    return {
        'short': short,
        'long': long,
        'annual': annual,
        'vol': vol,
        'sharpe': sharpe,
        'mdd': mdd,
        'trades': trades,
    }


# ========== 3. 遍历参数 ==========
short_list = [5, 10, 20, 30, 50]
long_list = [20, 40, 60, 100, 200]

results = []
for short in short_list:
    for long in long_list:
        if short >= long:
            continue
        r = run_backtest(data_raw, short, long, cost=0.001)
        if r:
            results.append(r)

df_results = pd.DataFrame(results)

# run_backtest 返回一个字典：{'short': 20, 'long': 40, 'annual': 0.0189, ...}。
# 循环遍历所有参数组合，把字典追加到 results 列表。
# pd.DataFrame(results) 把列表转成 DataFrame。
# 每一行是一个参数组合，每一列是一个指标。


# ========== 4. 输出排序表 ==========
print("\n按夏普比率排序（前 10）:")
print(df_results.sort_values('sharpe', ascending=False).head(10).to_string(index=False))

print("\n按年化收益排序（前 10）:")
print(df_results.sort_values('annual', ascending=False).head(10).to_string(index=False))

print("\n所有参数组合:")
print(df_results.sort_values('sharpe', ascending=False).to_string(index=False))


# ========== 5. 热力图：夏普比率 ==========
pivot_sharpe = df_results.pivot(index='short', columns='long', values='sharpe')
# 把长表（每行一个参数组合）转成矩阵。
# 行 = short，列 = long，值 = sharpe。

plt.figure(figsize=(10, 6))
sns.heatmap(pivot_sharpe, annot=True, fmt='.2f', cmap='RdYlGn', center=0)
# sns.heatmap 是 seaborn 的函数，但底层还是 matplotlib。
# plt.figure() 创建画布，sns.heatmap() 在画布上画图。
# 两者可以混用。
plt.title('Sharpe Ratio by MA Parameters (Cost=0.1%)')
plt.xlabel('Long MA')
plt.ylabel('Short MA')
plt.tight_layout()
plt.show()

# ========== 6. 热力图：年化收益 ==========
pivot_annual = df_results.pivot(index='short', columns='long', values='annual')

plt.figure(figsize=(10, 6))
sns.heatmap(pivot_annual, annot=True, fmt='.2%', cmap='RdYlGn', center=0)
plt.title('Annual Return by MA Parameters (Cost=0.1%)')
plt.xlabel('Long MA')
plt.ylabel('Short MA')
plt.tight_layout()
plt.show()