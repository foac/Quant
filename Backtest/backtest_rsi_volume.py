import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def run_rsi_volume_backtest(data, rsi_period=14, oversold=20, overbought=70,
                              vol_period=20, vol_mult=1.5, cost=0.001):
    """
    RSI + 成交量策略：
    - RSI < oversold 且 成交量 > vol_mult × 均值 → 买入
    - RSI > overbought → 卖出
    """
    data = data.copy()
    data['RSI'] = compute_rsi(data['close'], period=rsi_period)
    data['vol_ma'] = data['volume'].rolling(vol_period).mean()
    data['vol_ratio'] = data['volume'] / data['vol_ma']
    
    data['signal'] = np.nan
    buy_condition = (data['RSI'] < oversold) & (data['vol_ratio'] > vol_mult)
    data.loc[buy_condition, 'signal'] = 1
    data.loc[data['RSI'] > overbought, 'signal'] = 0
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
data = pd.read_csv("data/510300_full.csv")
data['day'] = pd.to_datetime(data['day'])
data = data.set_index('day').sort_index()
data = data.loc['2018-07-06':'2024-12-31']

print(f"数据行数: {len(data)}")
print(f"日期范围: {data.index[0].date()} 至 {data.index[-1].date()}")


# ========== 参数遍历 ==========
print("=" * 100)
print("RSI + 成交量 参数遍历（沪深300）")
print("=" * 100)
print(f"{'成交量倍数':<12} {'成交量周期':<12} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
print("-" * 100)

results = []
for vol_mult in [1.0, 1.2, 1.5, 2.0, 2.5]:
    for vol_period in [10, 20, 40]:
        df_bt = run_rsi_volume_backtest(data, rsi_period=14, oversold=20,
                                          overbought=70, vol_period=vol_period,
                                          vol_mult=vol_mult)
        if len(df_bt) < 50:
            continue
        r = evaluate(df_bt)
        results.append({
            'vol_mult': vol_mult, 'vol_period': vol_period,
            'annual': r['annual'], 'sharpe': r['sharpe'],
            'mdd': r['mdd'], 'trades': r['trades'],
        })
        print(f"{vol_mult:<12.1f} {vol_period:<12} {r['annual']:<12.2%} "
              f"{r['sharpe']:<12.2f} {r['mdd']:<12.2%} {r['trades']:<10}")


# ========== 对比纯 RSI ==========
print("\n" + "=" * 100)
print("对比：纯 RSI vs RSI + 成交量")
print("=" * 100)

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

df_results = pd.DataFrame(results)
best = df_results.sort_values('sharpe', ascending=False).iloc[0]

print(f"{'Strategy':<25} {'Annual':<12} {'Sharpe':<12} {'MDD':<12} {'Trades':<10}")
print("-" * 70)
print(f"{'Pure RSI':<25} {r_rsi['annual']:<12.2%} {r_rsi['sharpe']:<12.2f} "
      f"{r_rsi['mdd']:<12.2%} {r_rsi['trades']:<10}")
print(f"{'RSI + Volume (best)':<25} {best['annual']:<12.2%} {best['sharpe']:<12.2f} "
      f"{best['mdd']:<12.2%} {int(best['trades']):<10}")
print(f"\n最优参数：vol_mult={best['vol_mult']}, vol_period={int(best['vol_period'])}")