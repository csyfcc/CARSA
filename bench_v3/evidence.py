# -*- coding: utf-8 -*-
"""跨文档证据模块。

动机。同一要求被多个文档独立表述，在工程上意味着它在规范与实践两头都成立，
这类簇应当比只出现一次的簇更可靠。同一簇能跨多个实体槽位格子成立，说明它
约束的是一类对象而不是个别对象，同样是可信度信号。

两个特征都只依赖词表与索引的静态属性，不依赖题目，因此可以离线预计算。

  support(cid) = log(1 + 文档数)
  breadth(cid) = log(1 + 跨格数)

在候选集内做 z 标准化后乘以权重相加，权重在 dev 上选定。
"""
import math


def support(canon, cid):
    c = canon.get(cid)
    if not c:
        return 0.0
    return math.log1p(float(c.get("n_docs") or 0))


def breadth(canon, cid):
    c = canon.get(cid)
    if not c:
        return 0.0
    cells = c.get("cells")
    n = len(cells) if cells else 1
    return math.log1p(float(n))


def _z(d):
    if not d:
        return {}
    v = list(d.values())
    mu = sum(v) / len(v)
    sd = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5
    if sd < 1e-9:
        return {k: 0.0 for k in d}
    return {k: (x - mu) / sd for k, x in d.items()}


def feature(canon, cands, hp):
    """返回候选集内的证据分，权重为 0 时整体为零，便于消融。"""
    w_d, w_b = float(hp.get("w_docs", 0.0)), float(hp.get("w_cells", 0.0))
    if not w_d and not w_b:
        return {}
    zs = _z({c: support(canon, c) for c in cands}) if w_d else {}
    zb = _z({c: breadth(canon, c) for c in cands}) if w_b else {}
    return {c: w_d * zs.get(c, 0.0) + w_b * zb.get(c, 0.0) for c in cands}


def summarize(canon):
    """全库层面的证据分布，供报告与论文的语料统计使用。"""
    nd = [float(c.get("n_docs") or 0) for c in canon.values()]
    nc = [len(c.get("cells") or []) or 1 for c in canon.values()]
    multi = sum(1 for x in nd if x >= 2)
    cross = sum(1 for x in nc if x >= 2)
    return {"clusters": len(nd),
            "multi_doc": multi, "multi_doc_rate": round(multi / max(1, len(nd)), 4),
            "cross_cell": cross, "cross_cell_rate": round(cross / max(1, len(nd)), 4),
            "mean_docs": round(sum(nd) / max(1, len(nd)), 3),
            "max_docs": int(max(nd)) if nd else 0}