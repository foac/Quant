import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========== 1. 数据加载 ==========
data = pd.read_csv("data/510300.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date').sort_index()
data = data.loc['2018-01-01':'2024-01-01']

print(f"数据行数: {len(data)}")


# ========== 2. 计算 RSI ==========
def compute_rsi(series, period=14):
    """
    计算 RSI 指标。
    RSI = 100 - 100 / (1 + RS)
    RS = 平均涨幅 / 平均跌幅
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


data['RSI'] = compute_rsi(data['close'], period=14)


# ========== 3. 生成信号 ==========
# 规则：RSI < 30 买入，RSI > 70 卖出
# 用 position 表示仓位
data['signal'] = 0
data.loc[data['RSI'] < 30, 'signal'] = 1    # 超卖，买入
data.loc[data['RSI'] > 70, 'signal'] = 0    # 超买，卖出

# 用前向填充，保持仓位
data['signal'] = data['signal'].replace(0, np.nan).ffill().fillna(0)
data['position'] = data['signal'].shift(1)


# ========== 4. 回测 ==========
cost = 0.001  # 单边 0.1%
data['daily_return'] = data['close'].pct_change().fillna(0)
data['trade'] = data['position'].diff().abs().fillna(0)
data['strategy_return'] = data['position'] * data['daily_return'] - data['trade'] * cost

data['cum_market'] = (1 + data['daily_return']).cumprod()
data['cum_strategy'] = (1 + data['strategy_return']).cumprod()

data = data.dropna(subset=['cum_market', 'cum_strategy'])


# ========== 5. 绩效评估 ==========
n_days = len(data)
annual_market = data['cum_market'].iloc[-1] ** (252 / n_days) - 1
annual_strategy = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1

vol_market = data['daily_return'].std() * np.sqrt(252)
vol_strategy = data['strategy_return'].std() * np.sqrt(252)

sharpe_market = annual_market / vol_market if vol_market > 0 else 0
sharpe_strategy = annual_strategy / vol_strategy if vol_strategy > 0 else 0

def max_drawdown(cum_series):
    running_max = cum_series.cummax()
    drawdown = (cum_series - running_max) / running_max
    return drawdown.min()

mdd_market = max_drawdown(data['cum_market'])
mdd_strategy = max_drawdown(data['cum_strategy'])

print("=" * 50)
print(f"RSI 策略（14 日，30/70）")
print("=" * 50)
print(f"{'指标':<12} {'买入持有':<15} {'RSI 策略':<15}")
print("-" * 50)
print(f"{'年化收益':<12} {annual_market:<15.2%} {annual_strategy:<15.2%}")
print(f"{'年化波动':<12} {vol_market:<15.2%} {vol_strategy:<15.2%}")
print(f"{'夏普比率':<12} {sharpe_market:<15.2f} {sharpe_strategy:<15.2f}")
print(f"{'最大回撤':<12} {mdd_market:<15.2%} {mdd_strategy:<15.2%}")
print(f"{'交易次数':<12} {'—':<15} {int(data['trade'].sum()):<15}")


# ========== 6. 画图 ==========
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# 上图：净值曲线
axes[0].plot(data.index, data['cum_market'], label='Buy & Hold', linewidth=1.5)
axes[0].plot(data.index, data['cum_strategy'], label='RSI Strategy', linewidth=1.5)
axes[0].set_title('510300 - Buy & Hold vs RSI Strategy')
axes[0].set_ylabel('Cumulative Return')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 下图：RSI 和价格
axes[1].plot(data.index, data['close'], label='Close', alpha=0.5)
axes[1].plot(data.index, data['RSI'], label='RSI', linewidth=1.5)
axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.5, label='Overbought (70)')
axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.5, label='Oversold (30)')
axes[1].set_title('Price + RSI')
axes[1].set_ylabel('Price / RSI')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()