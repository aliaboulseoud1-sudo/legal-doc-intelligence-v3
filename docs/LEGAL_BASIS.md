# Legal basis and verification status

**Read this before relying on any Egyptian-law reference shown by LDIS.**

LDIS attaches a *pointer* to Egyptian law to some Arabic risk findings (field `legal_reference`, shown in the UI as "السند القانوني (يُراجع مع محامٍ مرخص)"). A pointer means: *a lawyer should look at this provision in connection with this clause*. It does **not** mean the clause is void, unlawful or unenforceable, and the summaries below are short paraphrases, not quotations of the statutes.

The author of this module is not a lawyer. References were assembled in December 2026 from general knowledge plus a handful of web sources. Each reference in `ldis/egypt_law.py` carries a `status`:

* **source-checked** — the specific point was confirmed in a web source during development (listed below). A web article is not an official gazette; still confirm against the current official text.
* **background** — written from general knowledge of the Civil Code and **not re-verified**. Treat as unconfirmed.

Laws change. For example the Labour Law was replaced by **Law No. 14 of 2025**. Always check the *current* text and case law.

## Register of references

| Key | Reference (as shown) | Point relied on | Status |
|---|---|---|---|
| `civil_226_227` | Civil Code Arts. 226–227 (interest) | agreed delay interest may not exceed **7%**; a higher rate is reduced; legal interest 4% civil / 5% commercial; banking operations excluded | **source-checked** |
| `penal_340_341` | Penal Code Arts. 340–341 | misappropriating items entrusted under a trust contract = breach of trust (Art. 341); misuse of a blank-signed paper (Art. 340) | **source-checked** |
| `civil_217` | Civil Code Art. 217 | the last paragraph voids clauses exempting from liability for **unlawful acts (tort)**; the page consulted also states that exemption from *contractual* liability is generally permitted | **source-checked** for the tort point; the **fraud / gross-fault carve-out for contractual exemption is background** |
| `labour_14_2025` | Labour Law No. 14 of 2025 | the current labour law; non-competes are judged on proportionality (time, place, activity, legitimate interest) | **source-checked** for existence and general non-compete approach; article-level details **not verified** |
| `civil_147_1` | Civil Code Art. 147(1) | the contract binds the parties; changed only by agreement or as the law provides | background |
| `civil_147_2` | Civil Code Art. 147(2) | exceptional-circumstances (hardship) doctrine; contrary agreement void | background |
| `civil_149` | Civil Code Art. 149 | adhesion contracts: judge may modify or relieve arbitrary terms | background |
| `civil_157_158` | Civil Code Arts. 157–158 | rescission; formal notice and court order, express rescission clause | background |
| `civil_223_224` | Civil Code Arts. 223–224 | penalty clause; reduction when no harm or exaggerated | background |
| `civil_interest_compound` | Civil Code interest rules | restrictions on interest on interest | background |
| `arbitration_27_1994` | Arbitration Law No. 27 of 1994 | arbitration framework; CRCICA | background |

**Deliberately not cited:** the article on employee non-competes. The source consulted (Clyde & Co, *Non-competes in Egypt*, 2026) described the principle but gave no article number, so none is asserted.

## How references are used in the code

* `ldis/egypt_law.py` — `REFS`, `ref_label(key)`.
* `ldis/risk_ar.py` — each rule's `legal_ref` key.
* The finding's `legal_reference` string is `"<Arabic label> — <English label>"`; the *status* is in the registry and in this document, not in the string, because the UI line already tells the user to verify with a licensed lawyer.

### Relevance caveats per rule

| Rule | Caveat |
|---|---|
| `ar_one_sided_termination`, `ar_sole_burden` → Art. 149 | applies only if the contract is an adhesion contract (عقد إذعان); a negotiated B2B contract may not qualify |
| `ar_exemption_gross_fault` → Art. 217 | the rule is high-severity because contractual exemption for fraud / gross fault is widely treated as ineffective in Egyptian law (**background, unverified**) |
| `ar_excessive_interest` → Arts. 226–227 | cap applies to agreed *delay* interest; banking operations are excluded, so a bank loan at a higher rate would be a false positive |
| `ar_trust_receipt` → Arts. 340–341 | criminal exposure depends on how the paper is used; the rule flags the practice, not a violation |
| `ar_advance_resignation` → Law 14/2025 | the flag reflects the general principle that employee protections cannot be waived; verify the specific article in the current law |
| `ar_waiver_of_recourse` | no reference given: whether a waiver of court access is effective is for counsel |

## Process to verify or update a reference

1. Open the current official text (e.g. the Official Gazette / Ministry of Justice portal, or a reputable legal database) and read the article **and** recent Court of Cassation (محكمة النقض) rulings.
2. Check the article number, wording and effective date.
3. Edit `LegalRef.summary_en`/`ar`/`en` if needed and set `status="source-checked (<where, date>)"`.
4. Add the source below and a test if behaviour changes.

## Sources consulted (December 2026)

* Andersen Egypt — *Interest exceeding 7%* (7% cap on agreed delay interest; legal rates): https://eg.andersen.com/interest-exceeding-7-percentage/
* Mohamah.net — Penal Code Art. 341 (breach of trust) and Art. 340 (altering a signed blank document): https://www.mohamah.net/law/?p=160086
* Mohamah.net — Civil Code Art. 217 (exemption clauses; tort exemption void, contractual exemption permitted): https://www.mohamah.net/law/?p=116925
* Manshurat — the new Labour Law (Law 14 of 2025): https://manshurat.org/node/76602
* Clyde & Co — *Non-competes in Egypt* (2026): https://www.clydeco.com/en/insights/2026/09/non-competes-in-egypt

Two further pages (lawyeregypt.net, tamimi.com) could not be retrieved and nothing in LDIS relies on them.
