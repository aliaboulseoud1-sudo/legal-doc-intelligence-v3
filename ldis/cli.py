"""Command line interface:  python -m ldis <command> ...

  analyze FILE [--json]        full analysis report
  ask FILE "question"          grounded Q&A with citations
  compare A B                  clause-level comparison
  serve [--host H --port P]    web UI + REST API
  train                        retrain the English and Arabic clause classifiers
  capabilities                 show which optional (Transformer / LLM) backends are available
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap

from . import backends
from .clause_classifier import ClauseClassifier, read_training_csv, training_paths
from .ingestion import load_document
from .pipeline import LegalAnalyzer

SEV_ICON = {"high": "[HIGH]", "medium": "[MED] ", "low": "[LOW] ", "none": ""}


def _wrap(s: str, indent: str = "    ") -> str:
    return textwrap.fill(s, width=100, initial_indent=indent, subsequent_indent=indent)


def cmd_analyze(args: argparse.Namespace) -> int:
    an = LegalAnalyzer()
    doc = an.analyze(load_document(args.file))
    if args.json:
        print(json.dumps(doc.to_dict(), indent=2, default=str))
        return 0
    print(f"=== {doc.name} [{doc.language}] ===")
    for w in doc.warnings:
        print("  warning:", w)
    print(_wrap(doc.summary["overview"], ""))
    print(f"\nRISK: {doc.risk.score:g}/100 ({doc.risk.level})  "
          f"high={doc.risk.counts['high']} medium={doc.risk.counts['medium']} low={doc.risk.counts['low']}")
    for m in doc.risk.missing_clauses:
        print(f"  ! {m['message']} ({m['severity']})")
    print("\nHIGHLIGHTS")
    for h in doc.summary["highlights"]:
        print(_wrap("- " + h, "  "))
    flagged = [c for c in doc.clauses if c.findings]
    print(f"\nFLAGGED CLAUSES ({len(flagged)})")
    for c in sorted(flagged, key=lambda c: -c.risk_score):
        print(f"\n  {c.clause.label} {c.clause.heading}  [{c.clause_type.label}]  risk={c.risk_score:.2f}")
        for f in c.findings:
            print(f"    {SEV_ICON[f.severity]} {f.name}: \"{f.evidence}\"")
            print(_wrap("why: " + f.explanation, "        "))
            print(_wrap("consider: " + f.recommendation, "        "))
            if f.legal_reference:
                print(_wrap("legal basis (verify with counsel): " + f.legal_reference, "        "))
    print("\nBACKEND:", doc.backend)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    an = LegalAnalyzer()
    doc = an.analyze(load_document(args.file))
    ans = an.ask(doc, args.question, k=args.top_k, mode=args.mode)
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2))
        return 0
    print(f"Q: {ans.question}\nA: {ans.answer}\n   (mode={ans.mode}, confidence={ans.confidence:.0%})")
    if ans.note:
        print("   note:", ans.note)
    for h in ans.supporting:
        print(f"   - clause {h.label} {h.heading} [{h.clause_type}] relevance={h.score}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    an = LegalAnalyzer()
    a, b = an.analyze(load_document(args.a)), an.analyze(load_document(args.b))
    res = an.compare(a, b)
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return 0
    print(_wrap(res["summary"], ""))
    print("\nNOTABLE CHANGES")
    for n in res["notable_changes"]:
        print(_wrap("- " + n, "  "))
    if res["key_info_diff"]:
        print("\nKEY TERMS THAT DIFFER")
        for k, v in res["key_info_diff"].items():
            print(f"  {k}: {v['a']}  ->  {v['b']}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .api import create_app

    create_app().run(host=args.host, port=args.port, debug=args.debug)
    return 0


def cmd_train(_args: argparse.Namespace) -> int:
    for lang in ("en", "ar"):
        csv_path, model_path = training_paths(lang)
        texts, labels = read_training_csv(csv_path)
        ClauseClassifier(lang).fit(texts, labels).save(model_path)
        print(f"[{lang}] trained on {len(texts)} examples, {len(set(labels))} classes -> {model_path}")
    return 0


def cmd_caps(_args: argparse.Namespace) -> int:
    print(json.dumps(backends.capabilities(), indent=2))
    an = LegalAnalyzer()
    print("active backend:", json.dumps(an.describe_backend(), indent=2))
    for n in an.notes:
        print("note:", n)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ldis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze"); p.add_argument("file"); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("ask"); p.add_argument("file"); p.add_argument("question")
    p.add_argument("--mode", choices=["auto", "extractive", "generative"], default="auto")
    p.add_argument("--top-k", type=int, default=3); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b"); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p.add_argument("--debug", action="store_true"); p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("train"); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("capabilities"); p.set_defaults(fn=cmd_caps)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
