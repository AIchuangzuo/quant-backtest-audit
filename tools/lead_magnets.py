# -*- coding: utf-8 -*-
"""给咨询者的两个小工具。拿去测自己的数据，不需要我参与。

hits: 帖 02 承诺的「去掉前 10% 样本再看总收益」
lag : 帖 03 承诺的「把因子滞后一天再看多空差」

这两个函数只给方法，不碰你的数据文件——数据组装的活自己干。
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- 收益集中度
def return_concentration(per_trade, top_frac=0.10):
    """你的总收益里，有多少来自最好的那 top_frac 比例的样本？

    参数
        per_trade : 每笔收益率序列（0.01 = 1%），顺序无所谓
        top_frac  : 要看前百分之几，默认 0.10

    返回 dict：
        total        全部样本累计收益率（简单相加）
        top_sum      最好的 top_frac 样本合计
        share        它们贡献了总收益的多少
        rest_total   剩下所有样本合计
        flips_negative  去掉它们以后是不是翻负

    怎么读
        这个策略如果收益全靠少数几笔，那不是策略，是抽样偏差。
        share > 0.8 且 flips_negative 为 True —— 这个结论基本不可用。
    """
    s = pd.Series(per_trade).astype(float).dropna().reset_index(drop=True)
    if len(s) == 0:
        raise ValueError("没有有效样本")

    k = max(1, int(round(len(s) * top_frac)))
    ordered = s.sort_values(ascending=False).reset_index(drop=True)
    top = ordered.iloc[:k]
    rest = ordered.iloc[k:]

    total = float(s.sum())
    top_sum = float(top.sum())
    rest_total = float(rest.sum())

    return {
        "n": len(s),
        "top_k": k,
        "total": total,
        "top_sum": top_sum,
        "share": (top_sum / total) if total else float("nan"),
        "rest_total": rest_total,
        "rest_mean": float(rest.mean()) if len(rest) else float("nan"),
        "flips_negative": bool(total > 0 and rest_total <= 0),
    }


# ---------------------------------------------------------------- 滞后检验
def lag_test(df, ret_col, factor_col, date_col="ds", code_col="code",
             lag=1, n_quantiles=10):
    """把因子滞后 lag 天，看多空差还剩多少。

    参数
        df          : 已经拼好的表，每行是「某天、某只票、因子值、之后 H 天收益」
        ret_col     : 收益列名（你的持有期收益，已经算好的）
        factor_col  : 因子列名（分数越大越看好）
        lag         : 滞后几个交易日，默认 1
        其余        : 日期列、代码列

    为什么这么测
        如果你的因子用了「当天收盘后才知道」的信息，却拿去做「当天早上的决策」，
        那么把因子往后挪一天，预测力应该大幅衰减。
        衰减超过 80% —— 基本可以断定原结果是未来函数。

    返回 dict：
        spread_now   不滞后的多空差（最优分位均值 − 最差分位均值）
        spread_lag   滞后后的多空差
        decay        衰减比例
    """
    need = {date_col, code_col, ret_col, factor_col}
    missing = need - set(df.columns)
    if missing:
        raise ValueError("缺列：%s" % sorted(missing))

    d = df[[date_col, code_col, ret_col, factor_col]].copy()
    d = d.sort_values([code_col, date_col])
    d["_f_lag"] = d.groupby(code_col)[factor_col].shift(lag)
    d = d.dropna(subset=[ret_col])

    def spread(frame, fcol):
        f = frame.dropna(subset=[fcol, ret_col]).copy()
        if len(f) < n_quantiles * 10:
            return float("nan")
        f["_q"] = pd.qcut(f[fcol].rank(method="first"), n_quantiles,
                          labels=False, duplicates="drop")
        g = f.groupby("_q")[ret_col].mean()
        if len(g) < 2:
            return float("nan")
        return float(g.iloc[-1] - g.iloc[0])

    now = spread(d, factor_col)
    lagged = spread(d, "_f_lag")
    decay = float("nan")
    if now and not np.isnan(now) and now != 0:
        decay = 1.0 - (lagged / now)

    return {"spread_now": now, "spread_lag": lagged, "decay": decay}


if __name__ == "__main__":
    # ---- 自测：集中度 ----
    rng = np.random.default_rng(0)
    # 模拟「18% 的样本贡献全部收益」的情形
    base = rng.normal(-0.012, 0.04, 1000)
    base[:180] += 0.09
    r = return_concentration(base, top_frac=0.10)
    print("=== 收益集中度自测 ===")
    print("  样本 %d，最好 %d 笔贡献 %.1f%% 的总收益"
          % (r["n"], r["top_k"], r["share"] * 100))
    print("  去掉它们后合计 %.4f，翻负：%s" % (r["rest_total"], r["flips_negative"]))
    assert r["flips_negative"] is True, "构造数据应当翻负"

    # 反例：收益扎实、不靠尾部的，不应该翻负
    # 均值要明显大于标准差，否则最好那批天然就超过总收益的一半，翻负是正常的
    flat = rng.normal(0.012, 0.008, 1000)
    r2 = return_concentration(flat, top_frac=0.10)
    print("  对照（收益扎实）：翻负 %s，前10%%占比 %.2f"
          % (r2["flips_negative"], r2["share"]))
    assert r2["flips_negative"] is False, "收益扎实的样本不该翻负"

    # ---- 自测：滞后检验 ----
    print("\n=== 滞后检验自测 ===")
    n_days, n_codes = 120, 40
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B").strftime("%Y%m%d")
    truth = rng.normal(0, 1, n_codes)
    for i, d in enumerate(dates):
        ret = rng.normal(0, 0.03, n_codes) + truth * 0.02   # 收益真的跟 truth 有关
        for j in range(n_codes):
            rows.append({"ds": d, "code": "%06d" % j,
                         "ret": ret[j],
                         "f_clean": truth[j] + rng.normal(0, 0.3),      # 干净因子
                         "f_cheat": ret[j] * 5 + rng.normal(0, 0.1)})   # 偷看答案
    df = pd.DataFrame(rows)

    a = lag_test(df, "ret", "f_clean")
    b = lag_test(df, "ret", "f_cheat")
    print("  干净因子：不滞后 %.4f%% → 滞后后 %.4f%%  衰减 %s"
          % (a["spread_now"] * 100, a["spread_lag"] * 100,
             "%.1f%%" % (a["decay"] * 100) if a["decay"] == a["decay"] else "n/a"))
    print("  偷看答案：不滞后 %.4f%% → 滞后后 %.4f%%  衰减 %s"
          % (b["spread_now"] * 100, b["spread_lag"] * 100,
             "%.1f%%" % (b["decay"] * 100) if b["decay"] == b["decay"] else "n/a"))
    assert b["decay"] > a["decay"], "偷看答案的衰减应该更大"
    print("\n全部自测通过。")
