import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def compute_bollinger(series, period=20, num_std=2):
    mid = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return mid, upper, lower


def run_bollinger_backtest(data, period=20, num_std=2, cost=0.001):
    """返回带净值曲线的 DataFrame。"""
    data = data.copy()
    data['mid'], data['upper'], data['lower'] = compute_bollinger(
        data['close'], period=period, num_std=num_std
    )
    data['signal'] = np.nan
    data.loc[data['close'] <= data['lower'], 'signal'] = 1
    data.loc[data['close'] >= data['upper'], 'signal'] = 0
    data['signal'] = data['signal'].ffill().fillna(0)
    data['position'] = data['signal'].shift(1)
    data['daily_return'] = data['close'].pct_change().fillna(0)
    data['trade'] = data['position'].diff().abs().fillna(0)
    data['strategy_return'] = data['position'] * data['daily_return'] - data['trade'] * cost
    data['cum_strategy'] = (1 + data['strategy_return']).cumprod()
    data['cum_market'] = (1 + data['daily_return']).cumprod()
    data = data.dropna(subset=['cum_strategy'])
    return data


def evaluate(data):
    """从 DataFrame 计算绩效。"""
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
        'sharpe': sharpe, 'sharpe_market': sharpe_market,
        'mdd': mdd, 'mdd_market': mdd_market, 'trades': trades,
    }


# ========== 数据加载 ==========
data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-12-31']


# ========== 参数遍历 ==========
print("=" * 100)
print("布林带参数遍历（沪深300）")
print("=" * 100)
print(f"{'周期':<8} {'标准差':<10} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
print("-" * 100)

results = []
for period in [10, 15, 20, 25, 30]:
    for num_std in [1.5, 2.0, 2.5]:
        df_bt = run_bollinger_backtest(data, period=period, num_std=num_std)
        if len(df_bt) < 50:
            continue
        r = evaluate(df_bt)
        results.append({
            'period': period, 'num_std': num_std,
            'annual': r['annual'], 'sharpe': r['sharpe'],
            'mdd': r['mdd'], 'trades': r['trades'],
        })
        print(f"{period:<8} {num_std:<10} {r['annual']:<12.2%} "
              f"{r['sharpe']:<12.2f} {r['mdd']:<12.2%} {r['trades']:<10}")


# ========== 最优参数 ==========
df_results = pd.DataFrame(results)
best = df_results.sort_values('sharpe', ascending=False).iloc[0]
period_best = int(best['period'])
std_best = best['num_std']
print(f"\n最优参数：周期={period_best}, 标准差={std_best}, 夏普={best['sharpe']:.4f}")


# ========== 与 RSI 对比 ==========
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
print("对比：RSI 20/70 vs 布林带最优参数")
print("=" * 100)
print(f"{'策略':<25} {'年化':<12} {'夏普':<12}")
print("-" * 50)
print(f"{'RSI 20/70':<25} {r_rsi['annual']:<12.2%} {r_rsi['sharpe']:<12.2f}")
print(f"{'布林带最优':<25} {best['annual']:<12.2%} {best['sharpe']:<12.2f}")


# ========== 画图 ==========
data_plot = run_bollinger_backtest(data, period=period_best, num_std=std_best)
data_plot['cum_market'] = data_plot['cum_market'] / data_plot['cum_market'].iloc[0]
data_plot['cum_strategy'] = data_plot['cum_strategy'] / data_plot['cum_strategy'].iloc[0]

fig, axes = plt.subplots(2, 1, figsize=(12, 10))

axes[0].plot(data_plot.index, data_plot['close'], label='Close', alpha=0.7)
axes[0].plot(data_plot.index, data_plot['mid'], label='Mid', linewidth=1.0)
axes[0].plot(data_plot.index, data_plot['upper'], label='Upper', linestyle='--', alpha=0.7)
axes[0].plot(data_plot.index, data_plot['lower'], label='Lower', linestyle='--', alpha=0.7)
axes[0].fill_between(data_plot.index, data_plot['upper'], data_plot['lower'], alpha=0.1)
axes[0].set_title(f'Bollinger Bands (period={period_best}, std={std_best})')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(data_plot.index, data_plot['cum_market'], label='Buy & Hold', linewidth=1.5)
axes[1].plot(data_plot.index, data_plot['cum_strategy'], label='Bollinger Strategy', linewidth=1.5)
axes[1].set_title('Cumulative Return')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()