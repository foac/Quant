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


def run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70,
                            ma_period=200, cost=0.001):
    data = data.copy()
    data['RSI'] = compute_rsi(data['close'], period=period)
    data['MA'] = data['close'].rolling(ma_period).mean()
    data['above_ma'] = data['close'] > data['MA']
    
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
    running_max_market = data['cum_market'].cummax()
    mdd_market = ((data['cum_market'] - running_max_market) / running_max_market).min()
    trades = int(data['trade'].sum())
    
    return {
        'annual': annual, 'annual_market': annual_market,
        'sharpe': sharpe, 'sharpe_market': sharpe_market,
        'mdd': mdd, 'mdd_market': mdd_market, 'trades': trades,
    }


# ========== 用不同 MA 周期测试（沪深300） ==========
data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-12-31']

print("=" * 90)
print("沪深300：不同 MA 周期趋势过滤对比")
print("=" * 90)
print(f"{'MA周期':<12} {'策略年化':<12} {'策略夏普':<12} {'策略回撤':<12} {'交易次数':<10}")
print("-" * 90)

# 原版 RSI（无趋势过滤）
r_orig = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=1)
print(f"{'无过滤':<12} {r_orig['annual']:<12.2%} {r_orig['sharpe']:<12.2f} "
      f"{r_orig['mdd']:<12.2%} {r_orig['trades']:<10}")

for ma in [30, 60, 90, 120, 150, 200]:
    r = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=ma)
    if r:
        print(f"MA{ma:<10} {r['annual']:<12.2%} {r['sharpe']:<12.2f} "
              f"{r['mdd']:<12.2%} {r['trades']:<10}")


# ========== 多标的测试（用最优 MA 周期） ==========
# 先找出最优 MA 周期
print("\n" + "=" * 90)
print("多标的测试（MA60 趋势过滤）")
print("=" * 90)

tickers = {
    "510300": "沪深300",
    "510500": "中证500",
    "159915": "创业板",
    "512880": "证券",
}

print(f"{'标的':<10} {'策略年化':<12} {'策略夏普':<12} {'策略回撤':<12} "
      f"{'市场年化':<12} {'市场夏普':<12} {'市场回撤':<12} {'交易次数':<10}")
print("-" * 100)

results = []
for code, name in tickers.items():
    try:
        data = pd.read_csv(f"data/{code}.csv")
        data['date'] = pd.to_datetime(data['date'])
        data = data.set_index('date').sort_index()
        data = data.loc['2018-01-01':'2024-12-31']
        
        if len(data) < 60:
            continue
        
        r = run_rsi_trend_backtest(data, period=14, oversold=20,
                                    overbought=70, ma_period=60)
        if r:
            results.append({
                'code': code, 'name': name,
                'annual': r['annual'], 'sharpe': r['sharpe'], 'mdd': r['mdd'],
                'annual_market': r['annual_market'], 'sharpe_market': r['sharpe_market'],
                'mdd_market': r['mdd_market'], 'trades': r['trades'],
            })
            print(f"{name:<10} {r['annual']:<12.2%} {r['sharpe']:<12.2f} "
                  f"{r['mdd']:<12.2%} {r['annual_market']:<12.2%} "
                  f"{r['sharpe_market']:<12.2f} {r['mdd_market']:<12.2%} "
                  f"{r['trades']:<10}")
    except FileNotFoundError:
        print(f"{name:<10} 文件不存在")


# ========== 对比：原版 RSI vs MA60 过滤 vs MA200 过滤 ==========
print("\n" + "=" * 90)
print("对比：原版 RSI vs MA60 过滤 vs MA200 过滤（沪深300）")
print("=" * 90)
print(f"{'策略':<20} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
print("-" * 70)

data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-12-31']

for label, ma in [('原版 RSI', 1), ('MA60 过滤', 60), ('MA200 过滤', 200)]:
    r = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=ma)
    if r:
        print(f"{label:<20} {r['annual']:<12.2%} {r['sharpe']:<12.2f} "
              f"{r['mdd']:<12.2%} {r['trades']:<10}")


# ========== 画图 ==========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：不同 MA 周期的夏普
ma_list = [1, 30, 60, 90, 120, 150, 200]
sharpe_list = []
for ma in ma_list:
    r = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=ma)
    sharpe_list.append(r['sharpe'] if r else 0)

axes[0].plot([str(m) for m in ma_list], sharpe_list, 'o-', linewidth=2, markersize=8)
axes[0].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
axes[0].set_xlabel('MA Period')
axes[0].set_ylabel('Sharpe Ratio')
axes[0].set_title('Sharpe vs MA Period (CSI 300)')
axes[0].grid(True, alpha=0.3)

# 右图：不同 MA 周期的交易次数
trades_list = []
for ma in ma_list:
    r = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=ma)
    trades_list.append(r['trades'] if r else 0)

axes[1].plot([str(m) for m in ma_list], trades_list, 's-', color='orange', linewidth=2, markersize=8)
axes[1].set_xlabel('MA Period')
axes[1].set_ylabel('Number of Trades')
axes[1].set_title('Trades vs MA Period (CSI 300)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()