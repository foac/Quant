
# import akshare as ak
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ========== 1. 数据获取 ==========
# 沪深300 ETF


def load_data(symbol="510300", 
              csv_path="510300.csv",
              start="2018-01-01", 
              end="2024-01-01"):
    """
    优先读取本地 CSV，如果不存在则用 akshare 下载并保存。
    """
    if os.path.exists(csv_path):
        print(f"从本地读取: {csv_path}")
        data = pd.read_csv(csv_path)
        # print("列名：", data.columns.tolist())
        # print("前 5 行：")
        # print(data.head())
        data.columns = ['date', 'close']
        data['date'] = pd.to_datetime(data['date'])
        data = data.set_index('date').sort_index()
    else:
        print("本地无数据，尝试 akshare 下载...")
        import akshare as ak
        data = ak.fund_etf_hist_em(symbol=symbol, period="daily",
                                    start_date="20180101", 
                                    end_date="20240101")
        data = data[['日期', '收盘']].copy()
        data.columns = ['date', 'close']
        data['date'] = pd.to_datetime(data['date'])
        data = data.set_index('date').sort_index()
        # 保存到本地
        data.to_csv(csv_path)
        print(f"已保存到: {csv_path}")
    
    # 筛选时间区间
    data = data.loc[start:end]
    print(f"数据行数: {len(data)}")
    return data

# 使用
data = load_data("510300")
# data = ak.fund_etf_hist_em(symbol="510300", period="daily",start_date="20180101", end_date="20240101")
# data = data[['日期', '收盘']].copy()
# data.columns = ['date', 'close']
# data['date'] = pd.to_datetime(data['date'])
# data = data.set_index('date').sort_index()

# 检查数据
print(f"数据行数: {len(data)}")
print(data.head())
print(data.tail())

if len(data) == 0:
    raise ValueError("数据为空，请检查 akshare 接口")

# ========== 2. 因子计算 ==========
data['MA_20'] = data['close'].rolling(window=20).mean()
data['MA_60'] = data['close'].rolling(window=60).mean()

data['signal'] = np.where(data['MA_20'] > data['MA_60'], 1, 0)
data['position'] = data['signal'].shift(1)

# ========== 3. 计算收益 ==========
data['daily_return'] = data['close'].pct_change()
data['strategy_return'] = data['position'] * data['daily_return']

# ========== 4. 绩效评估 ==========
data['cum_market'] = (1 + data['daily_return']).cumprod()
data['cum_strategy'] = (1 + data['strategy_return']).cumprod()

# 去掉 NaN
data = data.dropna()

n_days = len(data)
if n_days == 0:
    raise ValueError("有效数据为空，无法回测")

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

# ========== 5. 输出结果 ==========
print("=" * 50)
print(f"标的: 沪深300 ETF (510300)")
print(f"回测区间: {data.index[0].date()} 至 {data.index[-1].date()}")
print("=" * 50)
print(f"{'指标':<12} {'买入持有':<15} {'双均线策略':<15}")
print("-" * 50)
print(f"{'年化收益':<12} {annual_market:<15.2%} {annual_strategy:<15.2%}")
print(f"{'年化波动':<12} {vol_market:<15.2%} {vol_strategy:<15.2%}")
print(f"{'夏普比率':<12} {sharpe_market:<15.2f} {sharpe_strategy:<15.2f}")
print(f"{'最大回撤':<12} {mdd_market:<15.2%} {mdd_strategy:<15.2%}")

# ========== 6. 画图 ==========
plt.figure(figsize=(12, 6))
plt.plot(data.index, data['cum_market'], label='Buy & Hold', linewidth=1.5)
plt.plot(data.index, data['cum_strategy'], label='MA Cross Strategy', linewidth=1.5)
plt.title('510300 - Buy & Hold vs MA Cross Strategy')
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 6))
plt.plot(data.index, data['close'], label='Close', alpha=0.5)
plt.plot(data.index, data['MA_20'], label='MA 20', linewidth=1.5)
plt.plot(data.index, data['MA_60'], label='MA 60', linewidth=1.5)

# 标记金叉
golden_cross = (data['MA_20'] > data['MA_60']) & (data['MA_20'].shift(1) <= data['MA_60'].shift(1))
plt.scatter(data.index[golden_cross], data['close'][golden_cross], 
            marker='^', color='green', s=100, label='Golden Cross')

# 标记死叉
death_cross = (data['MA_20'] < data['MA_60']) & (data['MA_20'].shift(1) >= data['MA_60'].shift(1))
plt.scatter(data.index[death_cross], data['close'][death_cross], 
            marker='v', color='red', s=100, label='Death Cross')

plt.legend()
plt.title('Price + MA + Golden/Death Cross')
plt.show()