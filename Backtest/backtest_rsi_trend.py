import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========== 中文字体 ==========
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# ========== RSI 计算 ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ========== 回测函数 ==========
def run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70,
                            ma_period=200, cost=0.001):
    """
    趋势过滤 + RSI 策略：
    - 价格 > MA200 且 RSI < oversold → 买入
    - 价格 > MA200 且 RSI > overbought → 卖出
    - 价格 < MA200 → 强制空仓
    """
    data = data.copy()
    data['RSI'] = compute_rsi(data['close'], period=period)
    data['MA'] = data['close'].rolling(ma_period).mean()
    data['above_ma'] = data['close'] > data['MA']
    
    # 生成信号
    data['signal'] = np.nan
    data.loc[(data['above_ma']) & (data['RSI'] < oversold), 'signal'] = 1
    data.loc[(data['above_ma']) & (data['RSI'] > overbought), 'signal'] = 0
    data.loc[~data['above_ma'], 'signal'] = 0  # 趋势向下，强制空仓
    
    data['signal'] = data['signal'].ffill().fillna(0)
    data['position'] = data['signal'].shift(1)
    
    # 收益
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


# ========== 多标的测试 ==========
tickers = {
    "510300": "沪深300",
    "510500": "中证500",
    "159915": "创业板",
    "512880": "证券",
}

print("=" * 100)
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
        
        if len(data) < 200:
            print(f"{name:<10} 数据不足")
            continue
        
        r = run_rsi_trend_backtest(data, period=14, oversold=20,
                                    overbought=70, ma_period=200)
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


# ========== 汇总 ==========
df = pd.DataFrame(results)
if len(df) > 0:
    print("\n" + "=" * 100)
    print("汇总统计:")
    print("=" * 100)
    print(f"测试标的数: {len(df)}")
    print(f"策略夏普 > 0 的标的数: {(df['sharpe'] > 0).sum()}")
    print(f"策略夏普 > 0.5 的标的数: {(df['sharpe'] > 0.5).sum()}")
    print(f"策略夏普均值: {df['sharpe'].mean():.4f}")
    print(f"策略夏普中位数: {df['sharpe'].median():.4f}")
    print(f"策略跑赢市场的标的数: {(df['annual'] > df['annual_market']).sum()}")


# ========== 画图：RSI vs RSI+趋势过滤 ==========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：策略夏普对比
if len(df) > 0:
    x = np.arange(len(df))
    width = 0.35
    
    axes[0].bar(x - width/2, df['sharpe'], width, label='RSI+Trend', color='green', alpha=0.7)
    axes[0].bar(x + width/2, df['sharpe_market'], width, label='Buy & Hold', color='gray', alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df['name'], rotation=45)
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[0].set_ylabel('Sharpe Ratio')
    axes[0].set_title('Sharpe: RSI+Trend vs Market')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 右图：年化收益对比
    axes[1].bar(x - width/2, df['annual'], width, label='RSI+Trend', color='green', alpha=0.7)
    axes[1].bar(x + width/2, df['annual_market'], width, label='Buy & Hold', color='gray', alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df['name'], rotation=45)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_ylabel('Annual Return')
    axes[1].set_title('Annual Return: RSI+Trend vs Market')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ========== 对比：原版 RSI vs RSI+趋势过滤 ==========
print("\n" + "=" * 100)
print("对比：原版 RSI vs RSI+趋势过滤（沪深300）")
print("=" * 100)

data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-12-31']

# 原版 RSI
r1 = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=1)
# 趋势过滤版
r2 = run_rsi_trend_backtest(data, period=14, oversold=20, overbought=70, ma_period=200)

if r1 and r2:
    print(f"{'策略':<20} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
    print("-" * 70)
    print(f"{'原版 RSI':<20} {r1['annual']:<12.2%} {r1['sharpe']:<12.2f} "
          f"{r1['mdd']:<12.2%} {r1['trades']:<10}")
    print(f"{'RSI+趋势过滤':<20} {r2['annual']:<12.2%} {r2['sharpe']:<12.2f} "
          f"{r2['mdd']:<12.2%} {r2['trades']:<10}")