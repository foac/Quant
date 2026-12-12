import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========== 1. 数据获取 ==========
ticker = "SPY"  # 标普500 ETF
data = yf.download(ticker, start="2018-01-01", end="2024-01-01")
data = data[['Close']].copy()
data.columns = ['close']

# ========== 2. 因子计算 ==========
data['MA_20'] = data['close'].rolling(window=20).mean()
data['MA_60'] = data['close'].rolling(window=60).mean()

# 信号：MA20 > MA60 时持有（1），否则空仓（0）
data['signal'] = np.where(data['MA_20'] > data['MA_60'], 1, 0)

# 信号滞后一期（避免前视偏差：今天收盘后才知道信号，明天才能交易）
data['position'] = data['signal'].shift(1)

# ========== 3. 计算收益 ==========
data['daily_return'] = data['close'].pct_change()          # 标的日收益
data['strategy_return'] = data['position'] * data['daily_return']  # 策略日收益

# ========== 4. 绩效评估 ==========
# 累计净值
data['cum_market'] = (1 + data['daily_return']).cumprod()
data['cum_strategy'] = (1 + data['strategy_return']).cumprod()

# 年化收益
n_days = len(data)
annual_market = data['cum_market'].iloc[-1] ** (252 / n_days) - 1
annual_strategy = data['cum_strategy'].iloc[-1] ** (252 / n_days) - 1

# 年化波动率
vol_market = data['daily_return'].std() * np.sqrt(252)
vol_strategy = data['strategy_return'].std() * np.sqrt(252)

# 夏普比率（假设无风险利率 = 0）
sharpe_market = annual_market / vol_market
sharpe_strategy = annual_strategy / vol_strategy

# 最大回撤
def max_drawdown(cum_series):
    running_max = cum_series.cummax()
    drawdown = (cum_series - running_max) / running_max
    return drawdown.min()

mdd_market = max_drawdown(data['cum_market'])
mdd_strategy = max_drawdown(data['cum_strategy'])

# ========== 5. 输出结果 ==========
print("=" * 50)
print(f"标的: {ticker}")
print(f"回测区间: {data.index[0].date()} 至 {data.index[-1].date()}")
print("=" * 50)
print(f"{'指标':<15} {'买入持有':<15} {'双均线策略':<15}")
print("-" * 50)
print(f"{'年化收益':<15} {annual_market:<15.2%} {annual_strategy:<15.2%}")
print(f"{'年化波动':<15} {vol_market:<15.2%} {vol_strategy:<15.2%}")
print(f"{'夏普比率':<15} {sharpe_market:<15.2f} {sharpe_strategy:<15.2f}")
print(f"{'最大回撤':<15} {mdd_market:<15.2%} {mdd_strategy:<15.2%}")

# ========== 6. 画图 ==========
plt.figure(figsize=(12, 6))
plt.plot(data.index, data['cum_market'], label='Buy & Hold', linewidth=1.5)
plt.plot(data.index, data['cum_strategy'], label='MA Cross Strategy', linewidth=1.5)
plt.title(f'{ticker} - Buy & Hold vs MA Cross Strategy')
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()