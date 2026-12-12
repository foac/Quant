import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========== 1. 数据加载 ==========
data_raw = pd.read_csv("data/510300.csv")
data_raw['date'] = pd.to_datetime(data_raw['date'])
data_raw = data_raw.set_index('date').sort_index()

# 样本内：2018-2021
data_in = data_raw.loc['2018-01-01':'2021-12-31'].copy()

# 样本外：2022-2024
data_out = data_raw.loc['2022-01-01':'2024-12-31'].copy()

print(f"样本内数据: {len(data_in)} 行")
print(f"样本外数据: {len(data_out)} 行")


# ========== 2. RSI 计算 ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ========== 3. 回测函数 ==========
def run_rsi_backtest(data, period, oversold, overbought, cost=0.001):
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
    data = data.dropna(subset=['cum_strategy'])
    
    if len(data) < 50:
        return None
    
    n_days = len(data)
    annual = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1
    vol = data['strategy_return'].std() * np.sqrt(252)
    sharpe = annual / vol if vol > 0 else 0
    running_max = data['cum_strategy'].cummax()
    mdd = ((data['cum_strategy'] - running_max) / running_max).min()
    trades = int(data['trade'].sum())
    
    return {
        'annual': annual, 'vol': vol, 'sharpe': sharpe,
        'mdd': mdd, 'trades': trades,
    }


# ========== 4. 样本内遍历参数 ==========
results_in = []
for period in [7, 14, 21]:
    for oversold in [20, 25, 30]:
        for overbought in [70, 75, 80]:
            r = run_rsi_backtest(data_in, period, oversold, overbought)
            if r:
                r['period'] = period
                r['oversold'] = oversold
                r['overbought'] = overbought
                results_in.append(r)

df_in = pd.DataFrame(results_in).sort_values('sharpe', ascending=False)
print("\n样本内（2018-2021）最优参数:")
print(df_in.head(5).to_string(index=False))


# ========== 5. 样本外验证 ==========
best = df_in.iloc[0]
print(f"\n样本内最优参数: period={int(best['period'])}, "
      f"oversold={int(best['oversold'])}, overbought={int(best['overbought'])}")
print(f"样本内夏普: {best['sharpe']:.4f}")

r_out = run_rsi_backtest(
    data_out,
    period=int(best['period']),
    oversold=int(best['oversold']),
    overbought=int(best['overbought']),
)

print("\n样本外（2022-2024）表现:")
if r_out:
    print(f"年化收益: {r_out['annual']:.2%}")
    print(f"年化波动: {r_out['vol']:.2%}")
    print(f"夏普比率: {r_out['sharpe']:.4f}")
    print(f"最大回撤: {r_out['mdd']:.2%}")
    print(f"交易次数: {r_out['trades']}")
else:
    print("样本外数据不足，无法回测")


# ========== 6. 对比：样本外 vs 样本内 ==========
# 同时跑几个候选参数，看样本外表现
print("\n候选参数在样本外的表现:")
print(f"{'参数':<20} {'样本内夏普':<12} {'样本外夏普':<12} {'样本外年化':<12}")
print("-" * 60)

for _, row in df_in.head(5).iterrows():
    p, o, ob = int(row['period']), int(row['oversold']), int(row['overbought'])
    r = run_rsi_backtest(data_out, period=p, oversold=o, overbought=ob)
    if r:
        print(f"{p}/{o}/{ob:<12} {row['sharpe']:<12.4f} {r['sharpe']:<12.4f} {r['annual']:<12.2%}")