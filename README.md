# CARSA

CARSA is a condition-aware requirement set assembly method for engineering specification corpora. It reads extracted requirement instances, merges restatements into canonical clusters, retrieves a soft candidate pool, ranks clusters with lexical, condition, slot, entity and attestation signals, and estimates the boundary of the returned set.

This repository provides a runnable public software sample with synthetic Chinese specification text. The shipyard corpus, template-instantiated question bank, derived reference labels and production indexes are not included because they contain confidential industrial documents.

## Quick start

The sample uses only the Python standard library. Python 3.9 or newer is sufficient.

```bash
python examples/run_sample.py
```

The command loads four synthetic questions and writes the predicted sets to `examples/sample_output.json`. The reported score is only a software smoke-test result and is not a paper result.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

Validate a language-model extraction file with:

```bash
python extraction/validate_facts.py \
  --claims extraction/sample_claims.jsonl \
  --facts extraction/sample_facts.jsonl
```

## Repository layout

```text
bench_v3/
  carsa_lib.py                  BM25, corpus indexing, entity linking and metrics
  e28_strict_eval.py            Soft cascade, top-gap sizing and bootstrap utilities
  evidence.py                   Cross-document and cross-cell attestation features
  e0/                           Synthetic canonical clusters and questions
graph_rebuild_v4/
  condition_slots.json          Condition slot triggers
  entity_lexicon.csv            Synthetic entity vocabulary
  entity_alias_log.csv          Synthetic aliases
  entity_isa.csv                Synthetic entity hierarchy
  req_slots.csv                 Synthetic requirement instances
examples/
  run_sample.py                 End-to-end sample entry point
  sample_output.json            Generated sample output
extraction/
  extraction_spec.md            Extraction schema and annotation instructions
  validate_facts.py             Grounding and schema validator
  sample_claims.jsonl           Example input claims
  sample_facts.jsonl            Example extracted facts
tests/
  test_sample_pipeline.py      Smoke test
```

## Method summary

The public sample follows the division of labour used in the study and includes the deterministic scoring, sizing and evaluation code. The production canonicalisation code, baseline implementations and full per-question records are not included. A language model reads specification clauses and writes structured requirement instances. Deterministic code then performs canonicalization, entity and condition tagging, candidate pooling, scoring, attestation counting and set boundary selection. The language model does not choose the final set cutoff.

The main scoring signals are:

1. Chinese character-bigram BM25 over requirement cluster text.
2. Condition text similarity and condition slot agreement.
3. Entity and entity-cell recall channels.
4. Cross-document and cross-cell attestation.
5. A relative score-drop rule that estimates the number of returned clusters.

## Full research data layout

The published sample preserves the file interface used by the research code. A full run expects the following derived files:

```text
graph_rebuild_v4/
  req_slots.csv
  condition_slots.json
  entity_lexicon.csv
  entity_alias_log.csv
  entity_isa.csv
bench_v2/
  split.json
bench_v3/e0/
  canonical_reqs.csv
  test_questions_v3.jsonl
```

The raw PDF specifications, page-level audits, extraction packets, model outputs, dense indexes and experiment result directories are not redistributed.

## Data availability

The synthetic data in this repository are fictional examples created to exercise the code. They do not describe a real vessel, shipyard or construction project.

The studied corpus contained Chinese shipbuilding process specifications and template-instantiated questions with derived reference labels. Those documents and annotations remain subject to industrial confidentiality. Researchers who need to audit the evaluation protocol should use the released schema, synthetic example and experiment source code. Any controlled access to anonymized real examples requires permission from the data owner and a data use agreement.

## License

The source code is released under the MIT License. See `LICENSE`. The synthetic data and extraction instructions are provided for testing and documentation only.
