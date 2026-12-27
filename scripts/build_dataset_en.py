"""Build the English clause dataset from CUAD v1 (The Atticus Project, CC BY 4.0).

    git clone https://github.com/TheAtticusProject/cuad && unzip cuad/data.zip -d cuad
    python scripts/build_dataset_en.py --cuad cuad/CUADv1.json

Two label sources (column ``source``):
  expert  - spans annotated by CUAD's legal reviewers, mapped to our clause types
  heading - clauses of the same 510 contracts labelled by their section heading
            (weak labels; the heading is NOT part of the text the model sees)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ldis.segmentation import segment  # noqa: E402

HEADINGS = {
    "termination": r"terminat|^term$|^term of (this )?agreement$|^duration$",
    "confidentiality": r"confidential|non-?disclosure",
    "indemnification": r"indemni",
    "limitation_of_liability": r"limitations? (of|on) liabilit|limitation of damages",
    "governing_law": r"governing law|applicable law|choice of law",
    "payment": r"^(payments?|fees?|compensation|invoic|pricing|price|billing|royalt|fees and payments?|payment terms|terms of payment|consideration)\b",
    "intellectual_property": r"intellectual property|proprietary rights|ownership of|^ownership$|grant of (license|rights)|^licen[sc]e( grant)?$|trademarks",
    "non_compete": r"non-?compet|non-?solicit|exclusivity|restrictive covenant",
    "renewal": r"^renewals?\b|renewal term",
    "warranty": r"warrant|disclaimer",
    "force_majeure": r"force majeure",
    "dispute_resolution": r"dispute|arbitration|jurisdiction|venue",
    "assignment": r"assignment|successors and assigns",
    "scope_of_services": r"^(services|scope( of (work|services|agreement))?|deliverables|statement of work|provision of services|the services|supply of (services|products))$",
    "other": r"^(notices?|entire agreement|severability|counterparts|waivers?|no waiver|headings|further assurances|definitions?|interpretation|construction|amendments?|independent contractors?|relationship of the parties|no third.party beneficiaries|publicity|insurance|audit|recitals|survival|taxes)$",
}

EXPERT = {
    "Governing Law": "governing_law",
    "Non-Compete": "non_compete", "Exclusivity": "non_compete",
    "No-Solicit Of Employees": "non_compete", "No-Solicit Of Customers": "non_compete",
    "Anti-Assignment": "assignment", "Change Of Control": "assignment",
    "Cap On Liability": "limitation_of_liability", "Uncapped Liability": "limitation_of_liability",
    "License Grant": "intellectual_property", "Non-Transferable License": "intellectual_property",
    "Ip Ownership Assignment": "intellectual_property", "Joint Ip Ownership": "intellectual_property",
    "Irrevocable Or Perpetual License": "intellectual_property",
    "Affiliate License-Licensee": "intellectual_property", "Affiliate License-Licensor": "intellectual_property",
    "Unlimited/All-You-Can-Eat-License": "intellectual_property", "Source Code Escrow": "intellectual_property",
    "Renewal Term": "renewal", "Notice Period To Terminate Renewal": "renewal",
    "Termination For Convenience": "termination", "Warranty Duration": "warranty",
    "Revenue/Profit Sharing": "payment", "Price Restrictions": "payment",
    "Audit Rights": "other", "Insurance": "other",
}


def key(text: str) -> str:
    return re.sub(r"[^a-z]+", " ", text.lower()).strip()


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:(?:section|article)\s+)?[\divxIVX]{1,5}(?:\.\d+)*[.)]?\s+", "", text, flags=re.I)
    text = re.sub(r'^[A-Z][A-Za-z ,&\-]{2,50}[.:]\s+(?=[A-Z("])', "", text)  # leading run-in heading
    return " ".join(text.split()[:220])


def build(cuad_json: str) -> list[tuple[str, str, int, str]]:
    data = json.load(open(cuad_json, encoding="utf-8"))["data"]
    rows: dict[str, tuple[str, str, int, str]] = {}
    conflicts: set[str] = set()

    def add(text: str, label: str, doc: int, source: str) -> None:
        t = clean(text)
        k = key(t)
        if len(k.split()) < 8:
            return
        if k in rows:  # duplicate text: keep one; expert beats heading; drop real conflicts
            if rows[k][1] != label:
                if source == "expert" and rows[k][3] == "heading":
                    rows[k] = (t, label, doc, source)
                elif not (source == "heading" and rows[k][3] == "expert"):
                    conflicts.add(k)
            return
        rows[k] = (t, label, doc, source)

    for i, doc in enumerate(data):
        para = doc["paragraphs"][0]
        spans: dict[str, set[str]] = collections.defaultdict(set)
        for qa in para["qas"]:
            category = qa["id"].split("__")[-1]
            if category in EXPERT:
                for ans in qa["answers"]:
                    spans[ans["text"]].add(EXPERT[category])
        for text, labels in spans.items():
            if len(labels) == 1:
                add(text, labels.pop(), i, "expert")
        for c in segment(para["context"]):
            head = re.sub(r"\s+", " ", c.heading.lower()).strip(" .:;-")
            head = re.sub(r"^[\divx]+(\.\d+)*[.)]?\s+|\s+\d+$", "", head)
            if not head or len(head.split()) > 7:
                continue
            match = [lab for lab, rx in HEADINGS.items() if re.search(rx, head)]
            if len(match) == 1 and len(c.text.split()) >= 12:
                add(c.text, match[0], i, "heading")
    return [v for k, v in rows.items() if k not in conflicts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuad", required=True, help="path to CUADv1.json")
    ap.add_argument("--out", default="data/cuad_clauses_en.csv")
    args = ap.parse_args()
    rows = build(args.cuad)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "doc", "source"])
        w.writerows(rows)
    print(f"{len(rows)} clauses -> {args.out}")
    print(collections.Counter(r[1] for r in rows).most_common())


if __name__ == "__main__":
    main()
