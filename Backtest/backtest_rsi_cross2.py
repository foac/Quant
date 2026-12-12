import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ========== 1. 数据加载 ==========
data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()

print(f"数据行数: {len(data)}")


# ========== 2. RSI 计算 ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ========== 3. 回测函数 ==========
def run_rsi_backtest(data, period=14, oversold=20, overbought=70, cost=0.001):
    data = data.copy()
    data['RSI'] = compute_rsi(data['close'], period=period)
    data['signal'] = np.nan
    data.loc[data['RSI'] < oversold, 'signal'] = 1
    data.loc[data['RSI'] > overbought, 'signal'] = 0
    data['signal'] = data['signal'].ffill().fillna(0)
    data['position'] = data['signal'].shift(1)
    data['daily_return'] = data['close'].pct_change().fillna(0)
    data['trade'] = data['position'].diff().abs().fillna(0)
    data['strategy_return'] = data['position'] * data['daily_return'] - data['trade'] * cost
    data['cum_strategy'] = (1 + data['strategy_return']).cumprod()
    data['cum_market'] = (1 + data['daily_return']).cumprod()
    data = data.dropna(subset=['cum_strategy'])
    
    if len(data) < 50:
        return None
    
    n_days = len(data)
    annual = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1
    annual_market = data['cum_market'].iloc[-1] ** (252 / n_days) - 1
    vol = data['strategy_return'].std() * np.sqrt(252)
    vol_market = data['daily_return'].std() * np.sqrt(252)
    sharpe = annual / vol if vol > 0 else 0
    sharpe_market = annual_market / vol_market if vol_market > 0 else 0
    running_max = data['cum_strategy'].cummax()
    mdd = ((data['cum_strategy'] - running_max) / running_max).min()
    running_max_market = data['cum_market'].cummax()
    mdd_market = ((data['cum_market'] - running_max_market) / running_max_market).min()
    trades = int(data['trade'].sum())
    
    return {
        'annual': annual, 'annual_market': annual_market,
        'vol': vol, 'vol_market': vol_market,
        'sharpe': sharpe, 'sharpe_market': sharpe_market,
        'mdd': mdd, 'mdd_market': mdd_market,
        'trades': trades,
    }


# ========== 4. 多区间测试 ==========
intervals = [
    ('2018-2021', '2018-01-01', '2021-12-31'),
    ('2022-2024', '2022-01-01', '2024-12-31'),
    ('2018-2024', '2018-01-01', '2024-12-31'),
]

print("=" * 80)
print(f"{'区间':<15} {'策略年化':<12} {'策略夏普':<12} {'策略回撤':<12} "
      f"{'市场年化':<12} {'市场夏普':<12} {'市场回撤':<12} {'交易次数':<10}")
print("-" * 80)

for name, start, end in intervals:
    data_sub = data.loc[start:end]
    r = run_rsi_backtest(data_sub, period=14, oversold=20, overbought=70)
    if r:
        print(f"{name:<15} {r['annual']:<12.2%} {r['sharpe']:<12.2f} "
              f"{r['mdd']:<12.2%} {r['annual_market']:<12.2%} "
              f"{r['sharpe_market']:<12.2f} {r['mdd_market']:<12.2%} "
              f"{r['trades']:<10}")


# ========== 5. 画净值曲线 ==========
fig, ax = plt.subplots(figsize=(12, 6))

for name, start, end in intervals:
    data_sub = data.loc[start:end].copy()
    data_sub['RSI'] = compute_rsi(data_sub['close'], period=14)
    data_sub['signal'] = np.nan
    data_sub.loc[data_sub['RSI'] < 20, 'signal'] = 1
    data_sub.loc[data_sub['RSI'] > 70, 'signal'] = 0
    data_sub['signal'] = data_sub['signal'].ffill().fillna(0)
    data_sub['position'] = data_sub['signal'].shift(1)
    data_sub['daily_return'] = data_sub['close'].pct_change().fillna(0)
    data_sub['trade'] = data_sub['position'].diff().abs().fillna(0)
    data_sub['strategy_return'] = data_sub['position'] * data_sub['daily_return'] - data_sub['trade'] * 0.001
    data_sub['cum_strategy'] = (1 + data_sub['strategy_return']).cumprod()
    data_sub['cum_market'] = (1 + data_sub['daily_return']).cumprod()
    data_sub = data_sub.dropna(subset=['cum_strategy'])
    
    # 归一化到 1.0
    data_sub['cum_strategy'] = data_sub['cum_strategy'] / data_sub['cum_strategy'].iloc[0]
    data_sub['cum_market'] = data_sub['cum_market'] / data_sub['cum_market'].iloc[0]
    
    ax.plot(data_sub.index, data_sub['cum_strategy'], 
            label=f'RSI Strategy ({name})', linewidth=1.5)
    ax.plot(data_sub.index, data_sub['cum_market'], 
            label=f'Buy & Hold ({name})', linewidth=1.0, linestyle='--', alpha=0.7)

ax.set_title('RSI (14/20/70) vs Buy & Hold - Multi-Period')
ax.set_xlabel('Date')
ax.set_ylabel('Cumulative Return')
ax.legend(loc='best', fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()