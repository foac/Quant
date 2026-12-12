import pandas as pd
import os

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
        print("列名：", data.columns.tolist())
        print("前 5 行：")
        print(data.head())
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