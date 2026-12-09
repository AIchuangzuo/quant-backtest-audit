# -*- coding: utf-8 -*-
"""【样本文件】这是一个故意写坏的典型 A 股回测脚本，用于诊断样例。

里面的问题是真实世界里最常见的几种写法错误，不是编出来的。
诊断报告见 同目录 样例诊断报告.md
"""
import numpy as np
import pandas as pd

# ============ 1. 读数据 ============
panel = pd.read_csv("all_stocks.csv")          # 列：ds, code, open, close, prev_close, volume, amount
panel["ds"] = pd.to_datetime(panel["ds"])
panel = panel.sort_values(["code", "ds"]).reset_index(drop=True)

# ============ 2. 算因子 ============
panel["chg"] = panel["close"] / panel["prev_close"] - 1              # 当天涨幅
panel["vol_ma5"] = panel.groupby("code")["volume"].transform(
    lambda s: s.rolling(5).mean())
panel["vol_ratio"] = panel["volume"] / panel["vol_ma5"]              # 当天量比
panel["turnover"] = panel["amount"] / panel.groupby("code")["amount"].transform(
    lambda s: s.rolling(20).mean())
panel["ma20"] = panel.groupby("code")["close"].transform(
    lambda s: s.rolling(20).mean())
panel["above_ma"] = panel["close"] / panel["ma20"] - 1               # 当天偏离度

# 综合打分
panel["score"] = (panel["chg"] * 2
                  + panel["vol_ratio"] * 1.5
                  + panel["turnover"] * 1.0
                  + panel["above_ma"] * 0.5)

# ============ 3. 选股 ============
panel = panel.dropna(subset=["score"])
panel["rank"] = panel.groupby("ds")["score"].rank(ascending=False)
picks = panel[panel["rank"] <= 5].copy()                             # 每天选前5只

# ============ 4. 算收益 ============
panel["fwd_ret"] = panel.groupby("code")["close"].shift(-1) / panel["close"] - 1

picks = picks.merge(
    panel[["ds", "code", "fwd_ret", "open"]], on=["ds", "code"], how="left")
picks["ret"] = picks["fwd_ret"]

# ============ 5. 净值 ============
H = 5
daily = picks.groupby("ds")["ret"].mean().rolling(H).mean()          # 持有5天
nav = (1 + daily.fillna(0)).cumprod()

# ============ 6. 汇总 ============
total = nav.iloc[-1] - 1
years = (panel["ds"].max() - panel["ds"].min()).days / 365.25
annual = (1 + total) ** (1 / years) - 1

win = (picks["ret"] > 0).mean()
avg = picks["ret"].mean()
drawdown = (nav / nav.cummax() - 1).min()

print("每笔平均收益: %.4f%%" % (avg * 100))
print("胜率: %.2f%%" % (win * 100))
print("累计收益: %.2f%%" % (total * 100))
print("年化: %.2f%%" % (annual * 100))
print("最大回撤: %.2f%%" % (drawdown * 100))
