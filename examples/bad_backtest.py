# -*- coding: utf-8 -*-
"""【样本文件】这是一个故意写坏的典型 A 股回测脚本，用于诊断样例。

里面的问题是真实世界里最常见的几种写法错误，不是编出来的。
诊断报告见 同目录 sample-report.md
"""
import numpy as np
import pandas as pd

import os

# ============ 0. 数据准备（自测友好）============
# 仓库不附带真实行情数据（版权原因），这里在缺少数据时生成一份合成数据，
# 保证示例可以直接运行。想看真实效果，把 all_stocks.csv 放在本目录即可。
#
# 合成数据特意构造了两个陷阱：
#   ① 部分日子有「一字板」（open == close == 涨停价）—— 用来演示
#      「回测里买进了实际买不到的票」
#   ② 日内量价和当日收益有正相关 —— 用来演示
#      「用当天收盘后才知道的量价指标筛当天早上的票」
# 所以错误版会显得比正确版赚得多，这正是这两个示例要对照的东西。
_CSV = "all_stocks.csv"

if not os.path.exists(_CSV):
    _rng = np.random.default_rng(7)
    _rows = []
    _days = pd.date_range("2024-01-02", periods=160, freq="B")
    _codes = ["600000", "600036", "600519", "601318",
              "000001", "000002", "300750", "688981",
              "002415", "601899"]

    for _i, _code in enumerate(_codes):
        _px = 10.0 + _i * 4
        for _j, _d in enumerate(_days):
            _prev = _px
            # 基础漂移 + 噪声；不同票漂移不同
            _drift = 0.0006 + 0.0003 * (_i % 3)
            _ret = _drift + _rng.normal(0, 0.017)

            # 制造「一字板」：约每 40 天有一次，open=close=+9.9%
            _limit_up = (_j % 40 == (_i * 7) % 40) and _i in (0, 3, 6)
            if _limit_up:
                _open = _prev * 1.099
                _close = _open
                _ret = 0.099
            else:
                _open = _prev * (1 + _rng.normal(0, 0.006))
                _close = max(1.0, _prev * (1 + _ret))

            _vol_base = 3_000_000 * (1 + 0.4 * _i)
            # 成交量与当日涨幅正相关（演示用当天量比筛票的「有效性」来源）
            _vol = float(max(100_000, _vol_base * (1 + 25 * max(0.0, _ret))
                             * (1 + _rng.normal(0, 0.25))))
            _rows.append({
                "ds": _d.strftime("%Y-%m-%d"),
                "code": _code,
                "open": round(_open, 3),
                "close": round(_close, 3),
                "prev_close": round(_prev, 3),
                "volume": _vol,
                "amount": round(_vol * _close, 2),
            })
            _px = _close

    pd.DataFrame(_rows).to_csv(_CSV, index=False)
    print("[数据] 未找到 %s，已生成合成数据（%d 只 x %d 日）"
          % (_CSV, len(_codes), len(_days)))
    print("[说明] 里面含一字板和量价正相关结构，专门用来演示两个示例的差异。")
    print("[说明] 真实数据请自备，列名见脚本开头注释。")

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

print()
print("[注意] 以上数字来自脚本自动生成的合成数据，只用于演示「错误写法会让回测虚高」")
print("       这个方向性结论。绝对值（年化、回撤）不代表真实市场结果。")
print("       换成你自己的 all_stocks.csv 后，数字会完全不同。")
