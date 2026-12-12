import numpy_financial as npf

# 场景：每月定投1000元，年化收益率6%，定投5年，求最终资产
rate = 0.06 / 12      # 每期利率（月利率）
nper = 5 * 12         # 期数（月数）
pmt = -1000           # 每期支付额（负号表示现金流出）
pv = 0                # 初始投入

fv = npf.fv(rate, nper, pmt, pv)
print(f"5年后总资产: {-fv:.2f} 元")  # 输出结果通常带负号，代表你最终拿到的钱（现金流入）

# 场景：贷款100万，年利率4.9%，还30年，求月供
rate = 0.049 / 12
nper = 30 * 12
pv = 1000000          # 贷款总额（现金流入）
fv = 0                # 还完时剩余为0

pmt = npf.pmt(rate, nper, pv, fv)
print(f"每月月供: {-pmt:.2f} 元")