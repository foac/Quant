import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def run_volatility_backtest(data, lookback=20, threshold=0.02, cost=0.001):
    """
    波动率策略：
    - 波动率 < threshold → 买入（低波动）
    - 波动率 > threshold → 卖出（高波动）
    """
    data = data.copy()
    data['daily_return'] = data['close'].pct_change().fillna(0)
    data['volatility'] = data['daily_return'].rolling(lookback).std()
    
    data['signal'] = np.nan
    data.loc[data['volatility'] < threshold, 'signal'] = 1
    data.loc[data['volatility'] > threshold, 'signal'] = 0
    data['signal'] = data['signal'].ffill().fillna(0)
    data['position'] = data['signal'].shift(1)
    
    data['trade'] = data['position'].diff().abs().fillna(0)
    data['strategy_return'] = data['position'] * data['daily_return'] - data['trade'] * cost
    data['cum_strategy'] = (1 + data['strategy_return']).cumprod()
    data['cum_market'] = (1 + data['daily_return']).cumprod()
    data = data.dropna(subset=['cum_strategy'])
    return data


def evaluate(data):
    n_days = len(data)
    annual = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1
    annual_market = data['cum_market'].iloc[-1] ** (252 / n_days) - 1
    vol = data['strategy_return'].std() * np.sqrt(252)
    vol_market = data['daily_return'].std() * np.sqrt(252)
    sharpe = annual / vol if vol > 0 else 0
    sharpe_market = annual_market / vol_market if vol_market > 0 else 0
    running_max = data['cum_strategy'].cummax()
    mdd = ((data['cum_strategy'] - running_max) / running_max).min()
    trades = int(data['trade'].sum())
    return {
        'annual': annual, 'annual_market': annual_market,
        'sharpe': sharpe, 'sharpe_market': sharpe_market,
        'mdd': mdd, 'trades': trades,
    }


# ========== 数据加载 ==========
data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-12-31']


# ========== 波动率参数遍历 ==========
print("=" * 100)
print("波动率因子参数遍历（沪深300）")
print("=" * 100)
print(f"{'回看期':<10} {'阈值':<12} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
print("-" * 100)

results = []
for lookback in [10, 20, 40, 60]:
    for threshold in [0.005, 0.01, 0.015, 0.02, 0.025, 0.03]:
        df_bt = run_volatility_backtest(data, lookback=lookback, threshold=threshold)
        if len(df_bt) < 50:
            continue
        r = evaluate(df_bt)
        results.append({
            'lookback': lookback, 'threshold': threshold,
            'annual': r['annual'], 'sharpe': r['sharpe'],
            'mdd': r['mdd'], 'trades': r['trades'],
        })
        print(f"{lookback:<10} {threshold:<12.4f} {r['annual']:<12.2%} "
              f"{r['sharpe']:<12.2f} {r['mdd']:<12.2%} {r['trades']:<10}")


# ========== 最优参数 ==========
df_results = pd.DataFrame(results)
best = df_results.sort_values('sharpe', ascending=False).iloc[0]
print(f"\n最优参数：回看期={int(best['lookback'])}, 阈值={best['threshold']:.4f}, "
      f"夏普={best['sharpe']:.4f}")


# ========== 对比 RSI ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

data_rsi = data.copy()
data_rsi['RSI'] = compute_rsi(data_rsi['close'], period=14)
data_rsi['signal'] = np.nan
data_rsi.loc[data_rsi['RSI'] < 20, 'signal'] = 1
data_rsi.loc[data_rsi['RSI'] > 70, 'signal'] = 0
data_rsi['signal'] = data_rsi['signal'].ffill().fillna(0)
data_rsi['position'] = data_rsi['signal'].shift(1)
data_rsi['daily_return'] = data_rsi['close'].pct_change().fillna(0)
data_rsi['trade'] = data_rsi['position'].diff().abs().fillna(0)
data_rsi['strategy_return'] = data_rsi['position'] * data_rsi['daily_return'] - data_rsi['trade'] * 0.001
data_rsi['cum_strategy'] = (1 + data_rsi['strategy_return']).cumprod()
data_rsi['cum_market'] = (1 + data_rsi['daily_return']).cumprod()
data_rsi = data_rsi.dropna(subset=['cum_strategy'])
r_rsi = evaluate(data_rsi)

print("\n" + "=" * 100)
print("对比：RSI 20/70 vs 波动率最优")
print("=" * 100)
print(f"{'策略':<25} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
print("-" * 60)
print(f"{'RSI 20/70':<25} {r_rsi['annual']:<12.2%} {r_rsi['sharpe']:<12.2f} "
      f"{r_rsi['mdd']:<12.2%} {r_rsi['trades']:<10}")
print(f"{'波动率最优':<25} {best['annual']:<12.2%} {best['sharpe']:<12.2f} "
      f"{best['mdd']:<12.2%} {int(best['trades']):<10}")