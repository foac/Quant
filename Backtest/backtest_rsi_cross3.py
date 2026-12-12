import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 用 SimHei
plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示问题

# ========== 1. RSI 计算 ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ========== 2. 回测函数 ==========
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
        'vol': vol, 'sharpe': sharpe, 'sharpe_market': sharpe_market,
        'mdd': mdd, 'mdd_market': mdd_market, 'trades': trades,
    }


# ========== 3. 多标的测试 ==========
tickers = {
    "510300": "沪深300",
    "510500": "中证500",
    "159915": "创业板",
    "512880": "证券",
    "518880": "黄金",
    "513100": "纳指",
}

results = []

print("=" * 100)
print(f"{'标的':<10} {'策略年化':<12} {'策略夏普':<12} {'策略回撤':<12} "
      f"{'市场年化':<12} {'市场夏普':<12} {'市场回撤':<12} {'交易次数':<10}")
print("-" * 100)

for code, name in tickers.items():
    try:
        data = pd.read_csv(f"data/{code}.csv")
        data['date'] = pd.to_datetime(data['date'])
        data = data.set_index('date').sort_index()
        data = data.loc['2018-01-01':'2024-12-31']
        
        if len(data) < 100:
            print(f"{name:<10} 数据不足")
            continue
        
        r = run_rsi_backtest(data, period=14, oversold=20, overbought=70)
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
        print(f"{name:<10} 文件不存在: data/{code}.csv")


# ========== 4. 汇总 ==========
df = pd.DataFrame(results)
print("\n" + "=" * 100)
print("汇总统计:")
print("=" * 100)
print(f"测试标的数: {len(df)}")
print(f"策略夏普 > 0 的标的数: {(df['sharpe'] > 0).sum()}")
print(f"策略夏普 > 0.5 的标的数: {(df['sharpe'] > 0.5).sum()}")
print(f"策略夏普均值: {df['sharpe'].mean():.4f}")
print(f"策略夏普中位数: {df['sharpe'].median():.4f}")
print(f"策略跑赢市场的标的数: {(df['annual'] > df['annual_market']).sum()}")


# ========== 5. 画图 ==========
if len(df) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：策略 vs 市场夏普
    x = np.arange(len(df))
    width = 0.35
    axes[0].bar(x - width/2, df['sharpe'], width, label='Strategy', color='green', alpha=0.7)
    axes[0].bar(x + width/2, df['sharpe_market'], width, label='Buy & Hold', color='gray', alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df['name'], rotation=45)
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[0].set_ylabel('Sharpe Ratio')
    axes[0].set_title('Sharpe: Strategy vs Market')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 右图：策略 vs 市场年化
    axes[1].bar(x - width/2, df['annual'], width, label='Strategy', color='green', alpha=0.7)
    axes[1].bar(x + width/2, df['annual_market'], width, label='Buy & Hold', color='gray', alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df['name'], rotation=45)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_ylabel('Annual Return')
    axes[1].set_title('Annual Return: Strategy vs Market')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()