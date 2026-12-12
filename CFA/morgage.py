import numpy_financial as npf
import pandas as pd

# 输入
pv = 10000        # 贷款总额
rate = 0.10       # 年利率
nper = 5          # 年数

# 计算每年还款额
pmt = -npf.pmt(rate, nper, pv)

# 初始化
balance = pv
schedule = []

for period in range(1, nper + 1):
    interest = balance * rate
    principal = pmt - interest
    ending_balance = balance - principal
    
    # 最后一期调整四舍五入误差
    if period == nper:
        principal = balance
        pmt_adjusted = principal + interest
        ending_balance = 0
    else:
        pmt_adjusted = pmt
    
    schedule.append({
        'Period': period,
        'Beginning Balance': round(balance, 2),
        'Payment': round(pmt_adjusted, 2),
        'Interest': round(interest, 2),
        'Principal': round(principal, 2),
        'Ending Balance': round(ending_balance, 2)
    })
    balance = ending_balance

df = pd.DataFrame(schedule)
print(df)