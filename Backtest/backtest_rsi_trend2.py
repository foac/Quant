import pandas as pd
import numpy as np

# ========== RSI 计算 ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70,
                            ma_period=0, cost=0.001):
    data = data.copy()
    data['RSI'] = compute_rsi(data['close'], period=period)
    
    if ma_period > 0:
        data['MA'] = data['close'].rolling(ma_period).mean()
        data['above_ma'] = data['close'] > data['MA']
    else:
        data['above_ma'] = True
    
    data['signal'] = np.nan
    data.loc[(data['above_ma']) & (data['RSI'] < oversold), 'signal'] = 1
    data.loc[(data['above_ma']) & (data['RSI'] > overbought), 'signal'] = 0
    data.loc[~data['above_ma'], 'signal'] = 0
    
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
    trades = int(data['trade'].sum())
    
    return {
        'annual': annual, 'annual_market': annual_market,
        'sharpe': sharpe, 'sharpe_market': sharpe_market,
        'mdd': mdd, 'trades': trades,
    }


# ========== 测试 ==========
data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-12-31']

print("=" * 100)
print(f"{'RSI阈值':<10} {'MA周期':<10} {'策略年化':<12} {'策略夏普':<12} "
      f"{'策略回撤':<12} {'交易次数':<10}")
print("-" * 100)

for oversold in [20, 25, 30, 35, 40]:
    for ma in [0, 60, 120, 200]:
        r = run_rsi_trend_backtest(data, period=14, oversold=oversold,
                                    overbought=70, ma_period=ma)
        if r:
            ma_label = '无过滤' if ma == 0 else f'MA{ma}'
            print(f"{oversold:<10} {ma_label:<10} {r['annual']:<12.2%} "
                  f"{r['sharpe']:<12.2f} {r['mdd']:<12.2%} {r['trades']:<10}")