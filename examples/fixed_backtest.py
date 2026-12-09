# -*- coding: utf-8 -*-
"""【样本文件】同一个策略，按诊断清单修正后的版本。

对照 样例_客户代码_有病.py，改动点用 # FIX 标注。
"""
import numpy as np
import pandas as pd

COST = 0.0026          # 双边成本
H = 5                  # 持有天数

panel = pd.read_csv("all_stocks.csv", dtype={"code": str})
panel["code"] = panel["code"].str.zfill(6)
panel["ds"] = pd.to_datetime(panel["ds"])
panel = panel.sort_values(["code", "ds"]).reset_index(drop=True)

# ---------- 因子（FIX: 全部滞后一天，只用昨天及以前的信息）----------
panel["chg"] = panel["close"] / panel["prev_close"] - 1
panel["vol_ma5"] = panel.groupby("code")["volume"].transform(lambda s: s.rolling(5).mean())
panel["vol_ratio"] = panel["volume"] / panel["vol_ma5"]
panel["turnover"] = panel["amount"] / panel.groupby("code")["amount"].transform(
    lambda s: s.rolling(20).mean())
panel["ma20"] = panel.groupby("code")["close"].transform(lambda s: s.rolling(20).mean())
panel["above_ma"] = panel["close"] / panel["ma20"] - 1

# FIX(1) 未来函数：决策日早上只能看到昨天收盘，所以整体 shift(1)
for col in ["chg", "vol_ratio", "turnover", "above_ma"]:
    panel[col] = panel.groupby("code")[col].shift(1)

panel["score"] = (panel["chg"] * 2 + panel["vol_ratio"] * 1.5
                  + panel["turnover"] * 1.0 + panel["above_ma"] * 0.5)

# ---------- 收益：用交易日索引对齐，避免停牌跨期 ----------
all_days = pd.Series(sorted(panel["ds"].unique()))
day_pos = {d: i for i, d in enumerate(all_days)}
panel["d_idx"] = panel["ds"].map(day_pos)

# 同一天、下一交易日的收盘价（按 d_idx 取，不按记录顺序）
close_by = panel.set_index(["code", "d_idx"])["close"]
next_close = []
for code, didx in zip(panel["code"], panel["d_idx"]):
    next_close.append(close_by.get((code, didx + 1), np.nan))
panel["next_close"] = next_close
# FIX(4) 停牌：下一个交易日没有收盘价 → 收益为 NaN，后面直接剔除，不当 0
panel["fwd_ret"] = panel["next_close"] / panel["close"] - 1

# ---------- 选股 ----------
panel = panel.dropna(subset=["score"])
panel["rank"] = panel.groupby("ds")["score"].rank(method="first", ascending=False)
picks = panel[panel["rank"] <= 5].copy()

# FIX(3) 可成交性：剔除开盘就接近涨停的
picks = picks.dropna(subset=["fwd_ret", "open", "prev_close"])
picks["open_chg"] = picks["open"] / picks["prev_close"] - 1
limit = np.where(picks["code"].str.startswith(("30", "68")), 0.20, 0.10)
picks = picks[picks["open_chg"] < (limit - 0.002)]

# FIX(5) 成本
picks["ret"] = picks["fwd_ret"] - COST

# ---------- 净值（FIX(2) 复利口径）----------
per_day = picks.groupby("ds")["ret"].mean()
daily = per_day.shift(H) / H
nav = (1 + daily.fillna(0)).cumprod()

total = nav.iloc[-1] - 1
years = (panel["ds"].max() - panel["ds"].min()).days / 365.25
annual = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan

print("每笔平均收益: %.4f%%" % (picks["ret"].mean() * 100))
print("胜率: %.2f%%" % ((picks["ret"] > 0).mean() * 100))
print("累计收益: %.2f%%" % (total * 100))
print("年化: %.2f%%" % (annual * 100))
print("最大回撤: %.2f%%" % ((nav / nav.cummax() - 1).min() * 100))
print("样本数: %d 笔" % len(picks))
