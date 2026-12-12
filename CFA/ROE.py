import pandas as pd
import akshare as ak
import inspect

def get_financial_example():
    # 1. 获取数据：以贵州茅台为例
    # stock_balance_sheet_by_report_em 接口可以获取资产负债表
    df_balance = ak.stock_balance_sheet_by_report_em(symbol="SH600519")
    
    # 2. 数据清洗：AkShare 返回的列名可能是中文，且数字以字符串形式存储
    # 我们选取最关键的总资产与总负债（这里字段名以接口实际返回为准，请先 print(df_balance.columns) 查看）
    # 假设接口返回 DataFrame 中有 'TOTAL_ASSETS' 和 'TOTAL_LIABILITIES' 
    # 实际操作中需根据真实列名调整，这里用 'TOTAL_ASSETS' 作为示例
    col_assets = 'TOTAL_ASSETS' # 总资产
    col_liab = 'TOTAL_LIABILITIES' # 总负债


    # print(df_balance)
    source_code = inspect.getsource(ak.stock_balance_sheet_by_report_em)
    print(source_code[:800])

    # 确保数据是数字类型，避免后续计算报错
    df_balance[col_assets] = pd.to_numeric(df_balance[col_assets], errors='coerce')
    df_balance[col_liab] = pd.to_numeric(df_balance[col_liab], errors='coerce')
    
    # 3. 财务报表分析实例：计算资产负债率
    # 公式：负债 / 资产
    df_balance['资产负债率'] = df_balance[col_liab] / df_balance[col_assets]
    
    # 4. 获取利润数据（如净利润），计算最基础的ROE
    df_income = ak.stock_profit_sheet_by_report_em(symbol="SH600519")
    # 假设获取净利润字段 'PARENT_NETPROFIT'，净资产估算为 资产 - 负债
    net_profit = pd.to_numeric(df_income['PARENT_NETPROFIT'].iloc[0], errors='coerce')
    equity = df_balance[col_assets].iloc[0] - df_balance[col_liab].iloc[0]
    
    roe = net_profit / equity * 100
    
    print(f"股票代码: 600519.SH")
    print(f"计算出的净资产收益率(ROE): {roe:.2f}%")

if __name__ == "__main__":
    get_financial_example()