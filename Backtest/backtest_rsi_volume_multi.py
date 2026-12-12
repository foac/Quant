import requests
import pandas as pd
import numpy as np
import json
import time
import os
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# ========== 下载数据 ==========
def download_sina_etf(symbol, save_path, datalen=2000):
    """从新浪财经下载 ETF 日线数据。"""
    if os.path.exists(save_path):
        print(f"✅ {save_path} 已存在")
        return True
    
    url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    params = {"symbol": symbol, "scale": 240, "ma": "no", "datalen": datalen}
    headers = {"User-Agent": "Mozilla/5.0"}
    
    try:
        r = requests.get(url, params=params, headers=headers, timeout=10)
        data = json.loads(r.text)
        df = pd.DataFrame(data)
        df['day'] = pd.to_datetime(df['day'])
        df = df.set_index('day').sort_index()
        df['close'] = pd.to_numeric(df['close'], errors='coerce')
        df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        df.to_csv(save_path)
        # print(f"数据范围 = {data.index[0].date()} 至 {data.index[-1].date()}, " f"行数 = {len(data)}")
        print(f"✅ {symbol}: {len(df)} 条 → {save_path}")
        return True
    except Exception as e:
        print(f"❌ {symbol}: {e}")
        return False


# ========== RSI 计算 ==========
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ========== RSI + 成交量 回测 ==========
def run_rsi_volume_backtest(data, rsi_period=14, oversold=20, overbought=70,
                              vol_period=20, vol_mult=2.0, cost=0.001):
    data = data.copy()
    data['RSI'] = compute_rsi(data['close'], period=rsi_period)
    data['vol_ma'] = data['volume'].rolling(vol_period).mean()
    data['vol_ratio'] = data['volume'] / data['vol_ma']
    
    data['signal'] = np.nan
    buy = (data['RSI'] < oversold) & (data['vol_ratio'] > vol_mult)
    data.loc[buy, 'signal'] = 1
    data.loc[data['RSI'] > overbought, 'signal'] = 0

    # ffill 之前
    # print(f"ffill 前: signal 非 NaN 数量 = {data['signal'].notna().sum()}, "
    #     f"signal=1 数量 = {(data['signal'] == 1).sum()}, "
    #     f"日期范围 = {data.index[0].date()} 至 {data.index[-1].date()}")

    data['signal'] = data['signal'].ffill().fillna(0)

    # ffill 之后
    # print(f"ffill 后: signal=1 数量 = {(data['signal'] == 1).sum()}, "f"最后 5 个 signal=1 的日期 = {data[data['signal'] == 1].index[-5:].tolist()}")

    # # ★ 在这里打印信号日期
    # print(f"信号数 = {(data['signal'] == 1).sum()}, " f"信号日期 = {data[data['signal'] == 1].index[:5].tolist()}")

    data['position'] = data['signal'].shift(1)
    # # ★ 在这里打印仓位日期
    # print(f"仓位日期 = {data[data['position'] == 1].index[:5].tolist()}")
    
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


# ========== 批量下载 ==========
tickers = {
    "sh510300": "沪深300",
    "sh510500": "中证500",
    "sz159915": "创业板",
    "sh512880": "证券",
    "sh518880": "黄金",
}

print("=" * 60)
print("下载数据")
print("=" * 60)

for symbol, name in tickers.items():
    download_sina_etf(symbol, f"data/{symbol}_full.csv")
    time.sleep(1)


# ========== 多标的测试 ==========
print("\n" + "=" * 100)
print("RSI + 成交量 多标的测试（vol_mult=2.0, vol_period=20）")
print("=" * 100)
print(f"{'标的':<12} {'年化':<12} {'夏普':<12} {'回撤':<12} {'交易次数':<10}")
print("-" * 100)

results = []
for symbol, name in tickers.items():
    try:
        data = pd.read_csv(f"data/{symbol}_full.csv")
        data['day'] = pd.to_datetime(data['day'])
        data = data.set_index('day').sort_index()
        data = data.loc['2018-07-06':'2024-12-31']  # ★ 必须限制范围; 和多文件项目对比
        
        if len(data) < 100:
            print(f"{name:<12} 数据不足")
            continue
        
        df_bt = run_rsi_volume_backtest(data, rsi_period=14, oversold=20,
                                          overbought=70, vol_period=20,
                                          vol_mult=2.0)
        if len(df_bt) < 50:
            continue
        
        r = evaluate(df_bt)
        results.append({
            'symbol': symbol, 'name': name,
            'annual': r['annual'], 'sharpe': r['sharpe'],
            'mdd': r['mdd'], 'trades': r['trades'],
        })
        print(f"{name:<12} {r['annual']:<12.2%} {r['sharpe']:<12.2f} "
              f"{r['mdd']:<12.2%} {r['trades']:<10}")
    except FileNotFoundError:
        print(f"{name:<12} 文件不存在")


# ========== 汇总 ==========
df = pd.DataFrame(results)
if len(df) > 0:
    print("\n" + "=" * 100)
    print("汇总统计:")
    print("=" * 100)
    print(f"测试标的数: {len(df)}")
    print(f"夏普 > 0 的标的数: {(df['sharpe'] > 0).sum()}")
    print(f"夏普 > 0.5 的标的数: {(df['sharpe'] > 0.5).sum()}")
    print(f"夏普均值: {df['sharpe'].mean():.4f}")
    print(f"夏普中位数: {df['sharpe'].median():.4f}")


# ========== 画图 ==========
if len(df) > 0:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['green' if s > 0.5 else 'orange' if s > 0 else 'red' for s in df['sharpe']]
    ax.barh(df['name'], df['sharpe'], color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.axvline(x=0.5, color='blue', linestyle='--', linewidth=0.5, label='Sharpe=0.5')
    ax.set_xlabel('Sharpe Ratio')
    ax.set_title('RSI + Volume Strategy: Sharpe Across Tickers')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()