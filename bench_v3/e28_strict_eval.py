# -*- coding: utf-8 -*-
"""E28 复核实验：按审稿意见重做评估。

覆盖
  M1  统一集合定界规则（top-gap 对全部方法一致），以独立测试集 + 自动定界为主结果
  M2  严格文档隔离（词表只取训练侧，证据只数检索池内文档），并报告每题可达上界
  M4  条件冲突门控与分层
  M5  定界误差分解（相对参考集合大小的绝对误差、过取、少取、空集、整集命中、分层 F1）
  M8  2x2 因子（硬/软候选 x 有/无跨文档证据）
  M9  证据项置换检验（打乱簇的支持度，看收益是否仍在）

所有数字只来自本脚本一次运行，随机过程固定种子。
"""
import collections
import csv
import json
import math
import os
import random

import carsa_lib as L

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e28")
os.makedirs(OUT, exist_ok=True)
CAP = 15


# ---------------------------------------------------------------- 证据
def support_map(canon, pool, restricted_docs=None):
    """log(1+文档数)。restricted_docs 不为空时只数该集合内的文档。"""
    out = {}
    for cid in pool:
        c = canon[cid]
        if restricted_docs is None:
            n = float(c.get("n_docs") or 1)
        else:
            n = len({d for d in c["doc_list"] if d in restricted_docs}) or 1
        out[cid] = math.log1p(n)
    return out


def breadth_map(canon, pool):
    out = {}
    for cid in pool:
        cells = canon[cid].get("cells") or []
        out[cid] = math.log1p(len(cells) or 1)
    return out


def z(d):
    if not d:
        return {}
    v = list(d.values())
    mu = sum(v) / len(v)
    sd = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5
    if sd < 1e-9:
        return {k: 0.0 for k in d}
    return {k: (x - mu) / sd for k, x in d.items()}


def zscores_scale(d):
    if not d:
        return {}
    m = max(d.values()) or 1.0
    return {k: v / m for k, v in d.items()}


# ---------------------------------------------------------------- 定界
def size_of(scored, mode, param=None, n_gold=1):
    """scored 为已按分数降序的 (cid, s) 列表。"""
    if not scored:
        return 0
    n = len(scored)
    if mode == "oracle":
        return min(n_gold, n)
    if mode == "gap":
        cap = max(1, min(CAP, n))
        best_i, best_g = 0, -1e18
        for i in range(cap):
            s0 = scored[i][1]
            s1 = scored[i + 1][1] if i + 1 < n else 0.0
            g = (s0 - s1) / (abs(s0) + abs(s1) + 1e-6)
            if g > best_g:
                best_g, best_i = g, i
        return max(1, min(best_i + 1, CAP)
                   )
    if mode == "rel":
        top = scored[0][1]
        if top <= 0:
            return 1
        k = sum(1 for _, s in scored if s >= param * top)
        return max(1, min(k, CAP))
    if mode == "fixed":
        return max(1, min(int(param), CAP, n))
    raise ValueError(mode)


# ---------------------------------------------------------------- 各检索器
class Runner:
    def __init__(self, canon, reqs, held, lexicon, alias, isa, scope="train"):
        self.canon = canon
        self.held = held
        self.lexicon, self.alias, self.isa = lexicon, alias, isa
        self.scope = scope
        self.corpus = L.Corpus(canon, held)
        self.pool = self.corpus.ids
        self.slot_tag = L.SlotTagger(L.load_slots())
        self.cond_bm = L.BM25([canon[c]["condition_raw"] for c in self.pool])
        self.linker = Linker(reqs, held, lexicon, alias, isa, scope=scope)
        self.is_strict = (scope == "train")
        self.sup = support_map(canon, self.pool,
                               held if self.is_strict else None)
        self.brd = breadth_map(canon, self.pool)
        self.hp = {"w_slot": 0.3, "w_cond": 0.4, "w_ent": 0.0,
                   "pen": 0.5, "w_docs": 0.075, "w_cells": 0.05}

    # --- 公共打分素材
    def prepare(self, q):
        p_slot, _ = self.slot_tag.tag(q["condition_text"])
        p_eid, _ = self.linker.link(q["question_zh"], slot=p_slot, corpus=self.corpus)
        base = self.corpus.bm25(q["question_zh"])
        cond = {}
        if self.hp["w_cond"]:
            s = self.cond_bm.score(q["condition_text"], [self.corpus.pos[x] for x in self.pool])
            cond = {self.pool[i]: v for i, v in s.items()}
        return p_slot, p_eid, base, cond

    def score(self, q, prune, evidence=True, gate=False, sup=None, permute=None):
        hp = self.hp
        p_slot, p_eid, base, cond = self.prepare(q)
        bz, cz = zscores_scale(base), zscores_scale(cond)
        if prune == "hard":
            cands = set(self.corpus.by_ent.get(p_eid, [])) if p_eid else set(self.pool)
        else:
            top = [c for c, _ in sorted(base.items(), key=lambda x: -x[1])[:200]]
            cands = set(top)
            if p_eid:
                cands |= set(self.corpus.by_es.get((p_eid, p_slot), []))
                cands |= set(self.corpus.by_ent.get(p_eid, []))
        if not cands:
            cands = set(self.pool)
        if gate and (q["condition_text"] or "").strip():
            kept = {c for c in cands
                    if not (self.canon[c]["condition_raw"] or "").strip() or cz.get(c, 0) > 0}
            cands = kept or cands
        ev = {}
        if evidence and (hp["w_docs"] or hp["w_cells"]):
            sm = sup if sup is not None else self.sup
            if permute is not None:
                vals = list(sm.values())
                random.Random(permute).shuffle(vals)
                sm2 = dict(zip(sorted(sm), vals))
            else:
                sm2 = sm
            zs = z({c: sm2.get(c, 0.0) for c in cands}) if hp["w_docs"] else {}
            zb = z({c: self.brd.get(c, 0.0) for c in cands}) if hp["w_cells"] else {}
            ev = {c: hp["w_docs"] * zs.get(c, 0.0) + hp["w_cells"] * zb.get(c, 0.0)
                  for c in cands}
        scored = []
        for cid in cands:
            c = self.canon[cid]
            s = bz.get(cid, 0.0)
            s += hp["w_cond"] * cz.get(cid, 0.0)
            s += hp["w_slot"] * (1.0 if c["slot"] == p_slot else 0.0)
            if prune == "soft":
                s += hp["w_ent"] * (1.0 if (p_eid and c["entity_id"] == p_eid) else 0.0)
            s += ev.get(cid, 0.0)
            if p_eid and (c["entity_id"] or "") != p_eid:
                s *= hp["pen"]
            scored.append((cid, s))
        scored.sort(key=lambda x: -x[1])
        return scored

    def bm25_only(self, q):
        s = self.corpus.bm25(q["question_zh"])
        return sorted(s.items(), key=lambda x: -x[1])


class Linker:
    """与 e5_carsa.Linker3 同构，scope 控制词表是否只取训练侧。"""

    def __init__(self, reqs, held, lexicon, alias, isa, scope="train"):
        self.alias = {s: c for s, c, rule in alias if c and c != "<drop>"}
        name2ids = collections.defaultdict(collections.Counter)
        for r in reqs.values():
            if not r["entity"]:
                continue
            if scope == "train" and r["doc"] in held:
                continue
            name2ids[r["entity"]][r["entity_id"]] += 1
        self.name2ids = {k: [e for e, _ in v.most_common()] for k, v in name2ids.items()}
        self.degree = {r["name"]: int(r["degree"] or 0) for r in lexicon}
        surfaces = set(self.name2ids) | set(self.alias)
        self.surfaces = {s for s in surfaces if len(s) >= 2}
        self.by_first = collections.defaultdict(list)
        for s in self.surfaces:
            self.by_first[s[0]].append(s)
        for k in self.by_first:
            self.by_first[k].sort(key=lambda x: (-len(x), -self.degree.get(x, 0)))
        self.parent_ids = collections.defaultdict(set)
        for c, p in isa:
            for ci in self.name2ids.get(c, [])[:1]:
                for pi in self.name2ids.get(p, [])[:1]:
                    self.parent_ids[ci].add(pi)
                    self.parent_ids[pi].add(pi)

    def _cands(self, text):
        t = text or ""
        out, i = [], 0
        while i < len(t):
            hit = None
            for s in self.by_first.get(t[i], []):
                if t.startswith(s, i):
                    hit = s
                    break
            if hit:
                key = self.alias.get(hit, hit)
                ids = self.name2ids.get(key) or self.name2ids.get(hit) or []
                out.append((hit, ids))
                i += max(1, len(hit))
            else:
                i += 1
        return out

    def link(self, text, slot=None, corpus=None):
        best = None
        for surf, ids in self._cands(text):
            for rank, eid in enumerate(ids[:3]):
                cell = len(corpus.by_es.get((eid, slot), [])) if (corpus and slot) else 0
                score = (cell, 1 if rank == 0 else 0, len(surf), self.degree.get(surf, 0))
                if best is None or score > best[0]:
                    best = (score, eid, surf)
        if best:
            eid = best[1]
            if corpus and slot and not corpus.by_es.get((eid, slot), []):
                for p in self.parent_ids.get(eid, set()):
                    if corpus.by_es.get((p, slot)):
                        return p, best[2]
            return eid, best[2]
        return None, None


# ---------------------------------------------------------------- 评估
def evaluate(run, qs, mode, param=None, **kw):
    rows = []
    for q in qs:
        gold = L.gold_of(q)
        scored = run(q)
        k = size_of(scored, mode, param, len(gold))
        pred = [c for c, _ in scored[:k]]
        p, r, f = L.prf(pred, gold)
        rows.append({"qid": q["qid"], "n_gold": len(gold), "n_pred": len(pred),
                     "p": p, "r": r, "f1": f,
                     "core": q["core"], "cond": bool((q["condition_text"] or "").strip()),
                     "gold": gold, "pred": pred})
    return rows


def agg(rows, key="f1"):
    n = len(rows)
    return {"n": n,
            "P": round(sum(x["p"] for x in rows) / n, 4),
            "R": round(sum(x["r"] for x in rows) / n, 4),
            "F1": round(sum(x[key] for x in rows) / n, 4)}


def boot(a, b, key="f1", B=2000, seed=7):
    d = [x[key] - y[key] for x, y in zip(a, b)]
    rnd = random.Random(seed)
    n = len(d)
    mus = []
    for _ in range(B):
        s = [d[rnd.randrange(n)] for _ in range(n)]
        mus.append(sum(s) / n)
    mus.sort()
    return round(sum(d) / n, 4), [round(mus[int(0.025 * B)], 4), round(mus[int(0.975 * B)], 4)]


def size_profile(rows):
    """M5：定界误差分解。"""
    n = len(rows)
    ae = [abs(x["n_pred"] - x["n_gold"]) for x in rows]
    over = sum(1 for x in rows if x["n_pred"] > x["n_gold"])
    under = sum(1 for x in rows if x["n_pred"] < x["n_gold"])
    eq = sum(1 for x in rows if x["n_pred"] == x["n_gold"])
    exact = sum(1 for x in rows if x["p"] == 1.0 and x["r"] == 1.0)
    empty = sum(1 for x in rows if x["n_pred"] == 0)
    bias = sum(x["n_pred"] - x["n_gold"] for x in rows) / n
    buckets = collections.defaultdict(list)
    for x in rows:
        g = x["n_gold"]
        b = "1" if g == 1 else "2" if g == 2 else "3-4" if g <= 4 else "5+"
        buckets[b].append(x["f1"])
    return {"MAE": round(sum(ae) / n, 3), "bias": round(bias, 3),
            "over_rate": round(over / n, 4), "under_rate": round(under / n, 4),
            "size_exact_rate": round(eq / n, 4),
            "set_exact_rate": round(exact / n, 4), "empty_rate": round(empty / n, 4),
            "f1_by_gold": {k: {"n": len(v), "F1": round(sum(v) / len(v), 4)}
                           for k, v in sorted(buckets.items())}}


def tuning(runner, qs, build, key):
    """在 dev 上为 rel / fixed 定参数。build 是 q -> scored 的函数。"""
    best = {}
    for name, grid in (("rel", [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]),
                       ("fixed", [2, 3, 4, 5, 6, 8])):
        cur = None
        for v in grid:
            rows = evaluate(build, qs, name, v)
            f = agg(rows)["F1"]
            if cur is None or f > cur[0]:
                cur = (f, v)
        best[name] = cur
    return best


def main():
    canon = L.load_canon()
    reqs = L.load_reqs()
    split = json.load(open(os.path.join(L.ROOT, "bench_v2", "split.json"), encoding="utf-8"))
    held = set(split["held_docs"])
    lex, alias, isa = L.load_lexicon(), L.load_alias(), L.load_isa()
    qs = [json.loads(l) for l in open(os.path.join(L.E0, "test_questions_v3.jsonl"), encoding="utf-8")]
    qs = [q for q in qs if q["n_answer"] >= 1]

    rnd = random.Random(20261208)
    docs = sorted({d for q in qs for a in q["answers"] for d in a["docs"]})
    rnd.shuffle(docs)
    dev_docs = set(docs[:int(len(docs) * 0.36)])
    dev = [q for q in qs if {d for a in q["answers"] for d in a["docs"]} & dev_docs]
    test = [q for q in qs if not ({d for a in q["answers"] for d in a["docs"]} & dev_docs)]

    strict = Runner(canon, reqs, held, lex, alias, isa, scope="train")
    perm = Runner(canon, reqs, held, lex, alias, isa, scope="corpus")
    pool = set(strict.pool)

    # 可达上界：测试题的金标簇里有多少落在检索池
    ceiling = []
    for q in test:
        g = L.gold_of(q)
        ceiling.append(len([c for c in g if c in pool]) / len(g))
    reach = {"mean": round(sum(ceiling) / len(ceiling), 4),
             "full": round(sum(1 for x in ceiling if x == 1.0) / len(ceiling), 4)}

    print("dev", len(dev), "test", len(test), "pool", len(pool), "ceiling", reach)

    systems = {}
    for label, runner in (("strict", strict), ("perm", perm)):
        systems[label] = {
            "bm25": lambda r=runner: r.bm25_only,
            "hard": None, "soft": None,
        }

    def build(runner, prune, ev, gate=False):
        return lambda q: runner.score(q, prune, evidence=ev, gate=gate)

    res = {}

    # ---- 定界参数在 dev 上选（仅 strict 运行器）
    dev_builds = {
        "bm25": strict.bm25_only,
        "hard+ev": build(strict, "hard", True),
        "soft+ev": build(strict, "soft", True),
    }
    tune = {}
    for k, b in dev_builds.items():
        tune[k] = tuning(strict, dev, b, k)
    print("tuned", json.dumps(tune, ensure_ascii=False))

    # ---- 主表：统一 gap 定界 + 参考集合大小（oracle）两栏
    for label, runner in (("strict", strict), ("perm", perm)):
        combos = {"bm25": runner.bm25_only,
                  "hard_noev": build(runner, "hard", False),
                  "hard_ev": build(runner, "hard", True),
                  "soft_noev": build(runner, "soft", False),
                  "soft_ev": build(runner, "soft", True)}
        for name, fn in combos.items():
            for mode in ("gap", "oracle"):
                rows = evaluate(fn if name != "bm25" else (lambda q: runner.bm25_only(q)), test, mode)
                res["%s|%s|%s" % (label, name, mode)] = {"agg": agg(rows), "rows": rows}
            if name == "soft_ev":
                rows = evaluate(fn, test, "gap")
                res["%s|soft_ev|gap|profile" % label] = size_profile(rows)

    # ---- M5：定界规则对照（strict，统一在各自 dev 参数下）
    for name, fn, tkey in (("bm25", strict.bm25_only, "bm25"),
                           ("hard_ev", build(strict, "hard", True), "hard+ev"),
                           ("soft_ev", build(strict, "soft", True), "soft+ev")):
        rows = evaluate(fn, test, "rel", tune[tkey]["rel"][1])
        res["sizing|%s|rel" % name] = {"param": tune[tkey]["rel"][1], "agg": agg(rows)}
        rows = evaluate(fn, test, "fixed", tune[tkey]["fixed"][1])
        res["sizing|%s|fixed" % name] = {"param": tune[tkey]["fixed"][1], "agg": agg(rows)}

    # ---- M4：条件门控与分层
    soft_gate = build(strict, "soft", True, gate=True)
    res["gate|soft_ev|gap"] = {"agg": agg(evaluate(soft_gate, test, "gap"))}
    cond_rows = res["strict|soft_ev|gap"]["rows"]
    for flag in (True, False):
        sub = [x for x in cond_rows if x["cond"] == flag]
        res["cond|%s" % ("with" if flag else "without")] = agg(sub) if sub else {"n": 0}
    # 误纳入：返回行里条件非空且与问句条件零重叠
    bad = tot = 0
    for q in test:
        if not (q["condition_text"] or "").strip():
            continue
        p_slot, p_eid, base, cond = strict.prepare(q)
        cz = zscores_scale(cond)
        scored = strict.score(q, "soft", evidence=True)
        k = size_of(scored, "gap", None, len(L.gold_of(q)))
        for c, _ in scored[:k]:
            if (strict.canon[c]["condition_raw"] or "").strip():
                tot += 1
                if cz.get(c, 0) <= 0:
                    bad += 1
    res["cond_conflict_rows"] = {"rows_with_condition": tot, "zero_overlap": bad,
                                 "rate": round(bad / max(1, tot), 4)}

    # ---- M9：证据项置换检验
    perms = []
    for seed in range(10):
        rows = evaluate(lambda q, s=seed: strict.score(q, "soft", evidence=True, permute=s),
                        test, "gap")
        perms.append(agg(rows)["F1"])
    res["perm_test"] = {"F1": perms, "mean": round(sum(perms) / len(perms), 4),
                        "min": min(perms), "max": max(perms)}

    # ---- 成对区间
    pairs = [("strict|soft_ev|gap", "strict|bm25|gap", "CARSA vs BM25, test, gap"),
             ("strict|soft_ev|gap", "strict|hard_ev|gap", "CARSA vs hard+ev, test, gap"),
             ("strict|soft_ev|gap", "perm|soft_ev|gap", "strict vs permissive isolation")]
    res["pairs"] = {}
    for a, b, lab in pairs:
        res["pairs"][lab] = boot(res[a]["rows"], res[b]["rows"])

    # 因子效应（M8）
    res["factorial"] = {}
    for a, b, lab in (("strict|soft_ev|gap", "strict|soft_noev|gap", "evidence, soft"),
                      ("strict|hard_ev|gap", "strict|hard_noev|gap", "evidence, hard"),
                      ("strict|soft_noev|gap", "strict|hard_noev|gap", "pruning, no evidence"),
                      ("strict|soft_ev|gap", "strict|hard_ev|gap", "pruning, with evidence")):
        res["factorial"][lab] = boot(res[a]["rows"], res[b]["rows"])

    for k, v in res.items():
        if isinstance(v, dict) and "agg" in v:
            print("%-28s %s" % (k, json.dumps(v["agg"], ensure_ascii=False)))
        elif isinstance(v, dict) and k != "pairs":
            print("%-28s %s" % (k, json.dumps(v, ensure_ascii=False))[:220])
    print("reach", reach)
    print("pairs", json.dumps(res["pairs"], ensure_ascii=False))
    print("factorial", json.dumps(res["factorial"], ensure_ascii=False))

    slim = {k: v for k, v in res.items() if not (isinstance(v, dict) and "rows" in v)}
    slim["reachable_ceiling"] = reach
    slim["n_dev"], slim["n_test"], slim["n_pool"] = len(dev), len(test), len(pool)
    slim["tuning"] = tune
    json.dump(slim, open(os.path.join(OUT, "e28_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "e28_rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = None
        for k, v in res.items():
            if isinstance(v, dict) and "rows" in v:
                for r in v["rows"]:
                    r2 = dict(r, config=k)
                    r2.pop("gold"), r2.pop("pred")
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(r2))
                        w.writeheader()
                    w.writerow(r2)
    print("saved", OUT)


if __name__ == "__main__":
    main()