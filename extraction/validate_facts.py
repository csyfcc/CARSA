# -*- coding: utf-8 -*-
"""Validate language-model extraction output against claim packets.

Usage:
  python validate_facts.py --claims sample_claims.jsonl --facts sample_facts.jsonl
"""
import argparse
import json
import re
import sys

PREDICATES = {
    "要求操作", "禁止操作", "处理方法", "检验方法", "符合标准", "要求材料",
    "要求设备", "安装位置", "间距要求", "数量要求", "温度要求", "湿度要求",
    "持续时间", "存放地点", "尺寸要求", "允许偏差", "数值上限", "数值下限",
    "数值范围", "适用对象", "适用工艺", "约束对象", "要求交错距离",
    "要求人员", "允许对象", "定义说明", "数量上限",
}
POLARITIES = {"required", "forbidden", "permitted", "descriptive"}
OBJECT_TYPES = {"entity", "action", "quantity"}
REQUIRED_FIELDS = (
    "claim_id", "fact_id", "subject", "predicate", "object", "object_type",
    "polarity", "evidence_quote", "locator", "doc", "tier",
)


def norm(text):
    return re.sub(r"\s+", "", text or "")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def validate(claims, facts, empties=None):
    claim_ids = {row["claim_id"] for row in claims}
    source_text = {
        row["claim_id"]: norm(
            (row.get("before") or "") + (row.get("quote") or "") + (row.get("after") or "")
        )
        for row in claims
    }
    errors = []
    covered = set(empties or [])

    for index, fact in enumerate(facts, 1):
        tag = f"fact #{index}"
        for field in REQUIRED_FIELDS:
            if not str(fact.get(field, "")).strip():
                errors.append(f"{tag}: missing {field}")
        claim_id = fact.get("claim_id")
        if claim_id not in claim_ids:
            errors.append(f"{tag}: unknown claim_id {claim_id}")
            continue
        if fact.get("predicate") not in PREDICATES:
            errors.append(f"{tag}: invalid predicate {fact.get('predicate')}")
        if fact.get("polarity") not in POLARITIES:
            errors.append(f"{tag}: invalid polarity {fact.get('polarity')}")
        if fact.get("object_type") not in OBJECT_TYPES:
            errors.append(f"{tag}: invalid object_type {fact.get('object_type')}")
        evidence = norm(fact.get("evidence_quote"))
        if evidence and evidence not in source_text.get(claim_id, ""):
            errors.append(f"{tag}: evidence quote is not grounded in the claim context")
        covered.add(claim_id)

    missing = sorted(claim_ids - covered)
    if missing:
        errors.append(f"{len(missing)} claim(s) have no fact or empty decision, first: {missing[:3]}")
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", required=True)
    parser.add_argument("--facts", required=True)
    parser.add_argument("--empties", help="Optional JSON file listing claim IDs with no normative fact")
    args = parser.parse_args()

    claims = read_jsonl(args.claims)
    facts = read_jsonl(args.facts)
    empties = json.load(open(args.empties, encoding="utf-8")) if args.empties else None
    errors = validate(claims, facts, empties)

    print(f"claims={len(claims)} facts={len(facts)} errors={len(errors)}")
    for error in errors[:30]:
        print("ERROR", error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
