import pandas as pd
import numpy as np

# ========== 数据加载 ==========
data_raw = pd.read_csv("510300.csv")
data_raw['date'] = pd.to_datetime(data_raw['date'])
data_raw = data_raw.set_index('date').sort_index()
data_raw = data_raw.loc['2018-01-01':'2024-01-01']

# ========== 因子和信号 ==========
def run_backtest(data_raw, cost):
    data = data_raw.copy()
    data['MA_short'] = data['close'].rolling(20).mean()
    data['MA_long'] = data['close'].rolling(60).mean()
    data['signal'] = np.where(data['MA_short'] > data['MA_long'], 1, 0)
    data['position'] = data['signal'].shift(1)
    data['daily_return'] = data['close'].pct_change().fillna(0)
    data['trade'] = data['position'].diff().abs().fillna(0)
    data['strategy_return'] = data['position'] * data['daily_return'] - data['trade'] * cost
    data['cum_market'] = (1 + data['daily_return']).cumprod()
    data['cum_strategy'] = (1 + data['strategy_return']).cumprod()
    data = data.dropna(subset=['cum_market', 'cum_strategy'])
    
    n_days = len(data)
    annual = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1
    vol = data['strategy_return'].std() * np.sqrt(252)
    sharpe = annual / vol if vol > 0 else 0
    running_max = data['cum_strategy'].cummax()
    mdd = ((data['cum_strategy'] - running_max) / running_max).min()
    
    return annual, vol, sharpe, mdd, int(data['trade'].sum())

# ========== 跑四种成本 ==========
print(f"{'成本':<8} {'年化收益':<12} {'年化波动':<12} {'夏普':<8} {'最大回撤':<12} {'交易次数':<8}")
print("-" * 70)
for cost in [0.0, 0.001, 0.002, 0.005]:
    annual, vol, sharpe, mdd, trades = run_backtest(data_raw, cost)
    print(f"{cost:<8.1%} {annual:<12.2%} {vol:<12.2%} {sharpe:<8.2f} {mdd:<12.2%} {trades:<8}")