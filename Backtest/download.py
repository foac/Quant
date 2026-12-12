import requests
import pandas as pd
import time

def download_fund_nav(fund_code, start_date, end_date, save_path):
    """
    从天天基金网 API 下载历史净值（修正版）。
    """
    url = "http://api.fund.eastmoney.com/f10/lsjz"
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": f"http://fundf10.eastmoney.com/jjjz_{fund_code}.html",
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }
    
    all_data = []
    page = 1
    page_size = 50
    
    while True:
        params = {
            "fundCode": fund_code,
            "pageIndex": page,
            "pageSize": page_size,
            "startDate": start_date,
            "endDate": end_date,
            "_": int(time.time() * 1000),  # 时间戳，避免缓存
        }
        
        try:
            r = requests.get(url, params=params, headers=headers, timeout=10)
            data = r.json()
        except Exception as e:
            print(f"请求失败: {e}")
            break
        
        records = data.get("Data", {}).get("LSJZList", [])
        total_count = data.get("TotalCount", 0)
        
        if not records:
            break
        
        all_data.extend(records)
        print(f"第 {page} 页: 已下载 {len(all_data)} / {total_count} 条")
        
        if len(all_data) >= total_count:
            break
        
        page += 1
        time.sleep(0.5)
    
    if not all_data:
        print("没有数据")
        return None
    
    df = pd.DataFrame(all_data)
    df = df[['FSRQ', 'DWJZ']].copy()
    df.columns = ['date', 'close']
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    
    df.to_csv(save_path)
    print(f"已保存到: {save_path}")
    print(f"数据行数: {len(df)}")
    
    return df



# 使用
# data = download_fund_nav(
#     fund_code="510300",
#     start_date="2018-01-01",
#     end_date="2024-12-31",
#     save_path="data/510300.csv"
# )

# print(data.head())
# print(data.tail())

tickers = {
    # "510300": "沪深300",
    "510500": "中证500",
    "159915": "创业板",
    "512880": "证券",
    "518880": "黄金",
    "513100": "纳指",
}

for code, name in tickers.items():
    print(f"\n下载 {name} ({code})...")
    try:
        download_fund_nav(
            fund_code=code,
            start_date="2018-01-01",
            end_date="2024-12-31",
            save_path=f"data/{code}.csv"
        )
    except Exception as e:
        print(f"下载 {code} 失败: {e}")
    time.sleep(2)  # 避免限流