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


# ========== 2. 计算 RSI ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ========== 3. 回测函数 ==========
def run_rsi_backtest(data_raw, period, oversold, overbought, cost=0.001):
    """
    对给定 RSI 参数跑回测，返回绩效指标。
    """
    data = data_raw.copy()
    
    # RSI
    data['RSI'] = compute_rsi(data['close'], period=period)
    
    # 信号
    data['signal'] = np.nan
    data.loc[data['RSI'] < oversold, 'signal'] = 1    # 超卖，买入
    data.loc[data['RSI'] > overbought, 'signal'] = 0  # 超买，卖出
    data['signal'] = data['signal'].ffill().fillna(0)
    data['position'] = data['signal'].shift(1)
    
    # 收益
    data['daily_return'] = data['close'].pct_change().fillna(0)
    data['trade'] = data['position'].diff().abs().fillna(0)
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
        'period': period,
        'oversold': oversold,
        'overbought': overbought,
        'annual': annual,
        'vol': vol,
        'sharpe': sharpe,
        'mdd': mdd,
        'trades': trades,
    }


# ========== 4. 遍历参数 ==========
results = []
for period in [7, 14, 21]:
    for oversold in [20, 25, 30]:
        for overbought in [70, 75, 80]:
            r = run_rsi_backtest(data_raw, period, oversold, overbought, cost=0.001)
            if r:
                results.append(r)

df_results = pd.DataFrame(results)

# ========== 5. 输出排序表 ==========
print("\n按夏普比率排序（前 15）:")
print(df_results.sort_values('sharpe', ascending=False).head(15).to_string(index=False))

print("\n所有参数组合:")
print(df_results.sort_values('sharpe', ascending=False).to_string(index=False))

# ========== 6. 统计汇总 ==========
print("\n" + "=" * 50)
print("统计汇总:")
print("=" * 50)
print(f"总参数组合数: {len(df_results)}")
print(f"夏普 > 0 的组合数: {(df_results['sharpe'] > 0).sum()}")
print(f"夏普 > 0.1 的组合数: {(df_results['sharpe'] > 0.1).sum()}")
print(f"夏普均值: {df_results['sharpe'].mean():.4f}")
print(f"夏普中位数: {df_results['sharpe'].median():.4f}")
print(f"夏普标准差: {df_results['sharpe'].std():.4f}")
print(f"年化收益均值: {df_results['annual'].mean():.4f}")
print(f"年化收益中位数: {df_results['annual'].median():.4f}")

# ========== 7. 热力图：周期 vs 超卖阈值（超买固定 70） ==========
df_sub = df_results[df_results['overbought'] == 70]
pivot = df_sub.pivot(index='period', columns='oversold', values='sharpe')

plt.figure(figsize=(8, 5))
sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', center=0)
plt.title('Sharpe Ratio: RSI Period vs Oversold (Overbought=70)')
plt.xlabel('Oversold Threshold')
plt.ylabel('RSI Period')
plt.tight_layout()
plt.show()

# ========== 8. 热力图：超卖 vs 超买（周期固定 14） ==========
df_sub = df_results[df_results['period'] == 14]
pivot = df_sub.pivot(index='oversold', columns='overbought', values='sharpe')

plt.figure(figsize=(8, 5))
sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', center=0)
plt.title('Sharpe Ratio: Oversold vs Overbought (Period=14)')
plt.xlabel('Overbought Threshold')
plt.ylabel('Oversold Threshold')
plt.tight_layout()
plt.show()