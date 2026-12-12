import requests
import pandas as pd
import json

def download_sina_etf(symbol="sh510300", start="2018-01-01", end="2024-12-31"):
    """
    从新浪财经下载 ETF 日线数据（含成交量）。
    symbol: sh510300（上交所）或 sz159915（深交所）
    """
    url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    
    params = {
        "symbol": symbol,
        "scale": 240,      # 240 分钟 = 日线
        "ma": "no",
        "datalen": 2000,   # 最多 2000 条
    }
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    
    r = requests.get(url, params=params, headers=headers, timeout=10)
    data = json.loads(r.text)
    
    df = pd.DataFrame(data)
    df['day'] = pd.to_datetime(df['day'])
    df = df.set_index('day').sort_index()
    df = df.loc[start:end]
    
    df = df.rename(columns={
        'open': 'open', 'high': 'high', 'low': 'low',
        'close': 'close', 'volume': 'volume'
    })
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
    
    return df


# 下载沪深300 ETF
data = download_sina_etf("sh510300", "2018-01-01", "2024-12-31")
data.to_csv("data/510300_full.csv")
print(f"数据行数: {len(data)}")
print(f"列名: {data.columns.tolist()}")
print(data.head())