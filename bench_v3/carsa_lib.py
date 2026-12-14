# -*- coding: utf-8 -*-
"""CARSA 公共库：实体链接、工况槽判定、候选检索、簇聚合。

所有资源只从训练侧构建（词典、别名、IS_A、槽位规则），留出文档只作为检索池，
避免金标泄漏。
"""
import collections
import csv
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "graph_rebuild_v4")
E0 = os.path.join(HERE, "e0")

PUNC = re.compile(r"[\s，。、；：？！“”‘’（）《》〈〉【】,.;:?!\"'()\[\]<>/\\|~`\-—_+=*&^%$#@…·]+")


def bigrams(s):
    s = PUNC.sub("", s or "")
    if not s:
        return []
    return [s[i:i + 2] for i in range(len(s) - 1)] + ([s] if len(s) == 1 else [])


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf, self.dl = [], []
        df = collections.Counter()
        for d in docs:
            c = collections.Counter(bigrams(d))
            self.tf.append(c)
            self.dl.append(sum(c.values()))
            for w in c:
                df[w] += 1
        self.N = len(docs) or 1
        self.avgdl = sum(self.dl) / self.N or 1.0
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.inv = collections.defaultdict(list)
        for i, c in enumerate(self.tf):
            for w in c:
                self.inv[w].append(i)

    def score(self, q, idxs=None):
        q = [w for w in bigrams(q) if w in self.idf]
        cand = None if idxs is None else set(idxs)
        out = collections.defaultdict(float)
        for w in q:
            idf = self.idf[w]
            for i in self.inv[w]:
                if cand is not None and i not in cand:
                    continue
                f = self.tf[i][w]
                out[i] += idf * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return out


def prf(pred, gold):
    pred, gold = set(pred), set(gold)
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p, r = tp / len(pred), tp / len(gold)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def load_canon():
    canon = {}
    with open(os.path.join(E0, "canonical_reqs.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r["member_list"] = r["members"].split("|")
            r["doc_list"] = r["docs"].split("|")
            canon[r["canon_id"]] = r
    # 同一句话可能被抽到不同实体或不同槽位下，因此一个簇可以同时属于多个格子
    reqs = load_reqs()
    for cid, c in canon.items():
        cells = {}
        for m in c["member_list"]:
            r = reqs.get(m)
            if not r:
                continue
            eid = (r.get("entity_id") or "").strip()
            if eid:
                cells[(eid, (r.get("slot") or "").strip())] = None
        if not cells and (c.get("entity_id") or "").strip():
            cells[((c["entity_id"]).strip(), (c.get("slot") or "").strip())] = None
        c["cells"] = list(cells)
    return canon


def load_reqs():
    reqs = {}
    with open(os.path.join(SRC, "req_slots.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            reqs[r["req_id"]] = r
    p = os.path.join(E0, "entity_alias.csv")
    if os.path.exists(p):
        amap = {}
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                amap[(r["name"] or "").strip()] = ((r["rep_name"] or "").strip(), (r["rep_id"] or "").strip())
        for r in reqs.values():
            e = (r.get("entity") or "").strip()
            if e in amap:
                r["entity"], r["entity_id"] = amap[e]
    return reqs


def load_slots():
    d = json.load(open(os.path.join(SRC, "condition_slots.json"), encoding="utf-8"))
    return d["slots"]


class SlotTagger:
    def __init__(self, slots):
        self.slots = slots

    def tag(self, text):
        t = text or ""
        for s in self.slots:
            for trig in s["triggers"]:
                if trig in t:
                    return s["id"], s["name"]
        return "S00", "无条件"


class EntityLinker:
    """最长匹配 + 度数优先。词典与别名只来自训练侧要求。"""

    def __init__(self, reqs, held, lexicon, alias, isa):
        self.alias = {}
        for s, c, rule in alias:
            if c and c != "<drop>":
                self.alias.setdefault(s, c)
        name2id = collections.defaultdict(collections.Counter)
        for r in reqs.values():
            if r["doc"] in held or not r["entity"]:
                continue
            name2id[r["entity"]][r["entity_id"]] += 1
        self.name2id = {k: v.most_common(1)[0][0] for k, v in name2id.items()}
        self.degree = {}
        for r in lexicon:
            self.degree[r["name"]] = int(r["degree"] or 0)
        self.surfaces = set(self.name2id) | set(self.alias)
        self.surfaces = {s for s in self.surfaces if len(s) >= 2}
        self.by_first = collections.defaultdict(list)
        for s in self.surfaces:
            self.by_first[s[0]].append(s)
        for k in self.by_first:
            self.by_first[k].sort(key=lambda x: (-len(x), -self.degree.get(x, 0)))
        self.isa = collections.defaultdict(set)
        self.isa_inv = collections.defaultdict(set)
        for c, p in isa:
            self.isa[c].add(p)
            self.isa_inv[p].add(c)

    def link(self, text):
        t = text or ""
        best = None
        i = 0
        while i < len(t):
            cands = self.by_first.get(t[i], [])
            hit = None
            for s in cands:
                if t.startswith(s, i):
                    hit = s
                    break
            if hit:
                key = self.alias.get(hit, hit)
                eid = self.name2id.get(key) or self.name2id.get(hit)
                if eid and (best is None or len(hit) > best[2]):
                    best = (eid, key, len(hit))
                i += max(1, len(hit))
            else:
                i += 1
        return (best[0], best[1]) if best else (None, None)

    def neighbors(self, eid):
        return set(self.isa.get(eid, set())) | set(self.isa_inv.get(eid, set()))


def load_alias():
    rows = []
    with open(os.path.join(SRC, "entity_alias_log.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((r["surface"], r["canonical"], r["rule"]))
    p = os.path.join(E0, "entity_alias.csv")
    if os.path.exists(p):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["name"] and r["rep_name"] and r["name"] != r["rep_name"]:
                    rows.append((r["name"], r["rep_name"], "e0_mergername"))
    return rows


def load_isa():
    rows = []
    with open(os.path.join(SRC, "entity_isa.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((r["child"], r["parent"]))
    return rows


def load_lexicon():
    rows = []
    with open(os.path.join(SRC, "entity_lexicon.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


class Corpus:
    """检索池：留出文档里的规范簇。"""

    def __init__(self, canon, held, split_entities=True):
        self.canon = canon
        self.ids = [cid for cid, c in canon.items() if any(d in held for d in c["doc_list"])]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.texts = [" ".join([canon[c]["quote"], canon[c]["entity"], canon[c]["predicate"],
                                canon[c]["condition_raw"]]) for c in self.ids]
        self.bm = BM25(self.texts)
        self.by_ent = collections.defaultdict(list)
        self.by_es = collections.defaultdict(list)
        for cid in self.ids:
            c = canon[cid]
            for eid, slot in c.get("cells") or []:
                self.by_ent[eid].append(cid)
                self.by_es[(eid, slot)].append(cid)

    def bm25(self, q, subset=None):
        s = self.bm.score(q, None if subset is None else [self.pos[x] for x in subset])
        return {self.ids[i]: v for i, v in s.items()}


def gold_of(q):
    return [a["canon_id"] for a in q["answers"]]


def eval_rows(rows, tag=None):
    def agg(sel):
        if not sel:
            return {}
        n = len(sel)
        return {"n": n, "P": round(sum(x["p"] for x in sel) / n, 4),
                "R": round(sum(x["r"] for x in sel) / n, 4),
                "F1": round(sum(x["f1"] for x in sel) / n, 4)}
    out = {"all": agg(rows), "core": agg([x for x in rows if x["core"] == "1"]),
           "ge3": agg([x for x in rows if x["n_gold"] >= 3]),
           "ge2": agg([x for x in rows if x["n_gold"] >= 2])}
    if tag:
        out["_tag"] = tag
    return out
