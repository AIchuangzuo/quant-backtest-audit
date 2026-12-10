# -*- coding: utf-8 -*-
"""复利口径修正：每日收益到底该除几。

这是免费给咨询者的最小实现。它只解决一个问题：
「多头寸重叠的策略，每日收益序列该怎么算」。

它不做因子检验、不做十分位、不碰你的数据——那些是付费服务。
但它能让你第一次看见自己的净值曲线是真的还是假的。

用法一（当成函数用）：
    from growth_check import daily_returns
    daily = daily_returns(entry_returns, H=20)
    nav = (1 + daily).cumprod()

用法二（直接跑自我验证）：
    python growth_check.py
"""
import pandas as pd


def daily_returns(entry_returns, H):
    """把「每笔收益」换成「每日收益」，口径正确。

    参数
        entry_returns : Series/array，每一笔开仓的收益率（0.01 表示 1%）
        H             : 持有天数

    为什么不能直接 rolling(H).mean() 再复利
    ----------------------------------------
    假设每天开一批仓、持有 H 天、到期就换。那么任意一天你手里有 H 批仓位，
    但今天平仓的只有 1 批。这一批赚的钱归全部资金，所以它贡献的是
    「1/H 资金的收益」，不是「全部资金的收益」。

    rolling(H).mean() 算的是「H 批的平均收益」，再拿去复利，
    等于把每一批都当成全部资金的收益 —— 多算了 H 倍。

    正确写法：每个开仓日的收益，先除以 H，再挪到它真正结算的那一天。
    """
    s = pd.Series(entry_returns).astype(float).reset_index(drop=True)
    # shift(H)：第 t 天开仓的这批，在第 t+H 天结算
    # /H      ：它只占 H 分之一资金
    return s.shift(H) / float(H)


def self_test():
    """用构造数据证明两种写法差多少。固定每笔 +1%。"""
    H = 5
    n = 250
    fixed = [0.01] * n

    naive = pd.Series(fixed).rolling(H).mean().fillna(0.0)
    correct = daily_returns(fixed, H).fillna(0.0)

    nav_naive = (1 + naive).cumprod().iloc[-1]
    nav_correct = (1 + correct).cumprod().iloc[-1]

    print("构造数据：每笔固定 +1%%，持有 %d 天，%d 个开仓日" % (H, n))
    print("  rolling(H).mean() 直接复利 → 期末净值 %.4f" % nav_naive)
    print("  shift(H)/H 正确口径    → 期末净值 %.4f" % nav_correct)
    print("  放大倍数：%.2f 倍" % (nav_naive / nav_correct))
    print()
    print("每笔 1%%、H=%d，一年约 %d 批。理论年化 ≈ %.2f%%"
          % (H, 250 // H, ((1.01 ** (250 // H)) - 1) * 100))
    print("正确口径的期末净值应该贴近这个数。差得远就是算错了。")
    return nav_naive, nav_correct


if __name__ == "__main__":
    self_test()
