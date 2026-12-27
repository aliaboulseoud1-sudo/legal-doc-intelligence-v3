"""Egyptian-law reference data used to ground Arabic risk findings.

IMPORTANT
---------
* This is *decision-support metadata*, not a legal database. Summaries are short paraphrases.
* ``status`` records how each reference was checked while building the project:
    - "source-checked" : confirmed against a web source during development (see docs/LEGAL_BASIS.md)
    - "background"     : written from general knowledge of the Egyptian Civil Code and NOT re-verified;
                         have a licensed Egyptian lawyer confirm the article and its current wording.
* Laws change (e.g. the Labour Law was replaced by Law 14 of 2025). Always check the current text.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LegalRef:
    key: str
    ar: str
    en: str
    summary_en: str
    status: str  # "source-checked" | "background"

    def label(self) -> str:
        return f"{self.ar} — {self.en}"


REFS: dict[str, LegalRef] = {r.key: r for r in [
    LegalRef("civil_147_1", "المادة 147/1 من القانون المدني", "Civil Code Art. 147(1)",
             "The contract is the law of the parties: it may not be cancelled or modified except by agreement "
             "or on grounds set by law.", "background"),
    LegalRef("civil_147_2", "المادة 147/2 من القانون المدني (الظروف الطارئة)", "Civil Code Art. 147(2) - exceptional circumstances",
             "If an exceptional, unforeseeable public event makes performance excessively onerous (not impossible), "
             "the judge may reduce the obligation to a reasonable level; a contrary agreement is void.", "background"),
    LegalRef("civil_149", "المادة 149 من القانون المدني (عقود الإذعان)", "Civil Code Art. 149 - adhesion contracts",
             "In an adhesion contract containing arbitrary terms the judge may modify them or relieve the "
             "adhering party from them.", "background"),
    LegalRef("civil_157_158", "المادتان 157 و158 من القانون المدني (الفسخ)", "Civil Code Arts. 157-158 - rescission",
             "Rescission normally requires a formal notice (اعذار) and a court order; parties may agree an express "
             "rescission clause (الشرط الفاسخ الصريح) that operates without a court order.", "background"),
    LegalRef("civil_217", "المادة 217 من القانون المدني (الإعفاء من المسؤولية)", "Civil Code Art. 217 - exemption clauses",
             "Parties may agree to exempt the debtor from contractual liability except for fraud or gross fault; "
             "clauses exempting from liability for unlawful acts (tort) are void.", "source-checked (last paragraph); rest background"),
    LegalRef("civil_223_224", "المادتان 223 و224 من القانون المدني (الشرط الجزائي)", "Civil Code Arts. 223-224 - penalty clause",
             "Parties may fix compensation in advance; the judge may reduce it if the debtor proves the creditor "
             "suffered no harm or the amount is exaggerated, and a contrary agreement is void.", "background"),
    LegalRef("civil_226_227", "المادتان 226 و227 من القانون المدني (الفوائد)", "Civil Code Arts. 226-227 - interest",
             "Legal interest is 4% (civil) / 5% (commercial); agreed delay interest may not exceed 7% - "
             "a higher agreed rate is reduced to the cap (banking operations are excluded).", "source-checked"),
    LegalRef("civil_interest_compound", "أحكام الفوائد في القانون المدني (الفوائد المركبة)", "Civil Code interest rules - compound interest",
             "Interest on accrued interest is generally restricted, with exceptions for certain commercial accounts.",
             "background"),
    LegalRef("penal_340_341", "المادتان 340 و341 من قانون العقوبات (خيانة الأمانة)", "Penal Code Arts. 340-341 - breach of trust",
             "Misappropriating items handed over under a trust contract, or misusing a blank-signed paper, can be a "
             "criminal offence (breach of trust) in addition to civil liability.", "source-checked"),
    LegalRef("arbitration_27_1994", "قانون التحكيم في المواد المدنية والتجارية رقم 27 لسنة 1994", "Arbitration Law No. 27 of 1994",
             "Governs arbitration seated in Egypt (and international commercial arbitration agreed to be under it); "
             "CRCICA is the principal Cairo arbitration centre.", "background"),
    LegalRef("labour_14_2025", "قانون العمل رقم 14 لسنة 2025", "Labour Law No. 14 of 2025",
             "The current Egyptian labour law; employee protections in it generally cannot be waived by contract. "
             "Non-compete restrictions are assessed for proportionality (time, place, type of work, legitimate interest).",
             "source-checked (existence); details background"),
]}


def ref_label(key: str) -> str:
    return REFS[key].label() if key in REFS else ""


# Arabic -> English legal glossary (documentation / UI help)
GLOSSARY: dict[str, str] = {
    "الطرف الأول / الطرف الثاني": "First party / second party",
    "عقد": "contract", "بند / مادة": "clause / article", "تمهيد (ديباجة)": "recitals / preamble",
    "الفسخ": "rescission (judicial or express)", "الإنهاء": "termination", "الشرط الفاسخ الصريح": "express rescission clause",
    "إنذار على يد محضر": "formal notice served by a bailiff", "الإعذار": "formal notice to perform (default notice)",
    "الشرط الجزائي": "penalty / liquidated damages clause", "التعويض": "compensation / indemnity",
    "الفائدة التأخيرية": "delay (moratory) interest", "القوة القاهرة": "force majeure",
    "الظروف الطارئة": "exceptional circumstances (hardship)", "السرية": "confidentiality",
    "عدم المنافسة": "non-competition", "الملكية الفكرية": "intellectual property", "الضمان": "warranty / guarantee",
    "التنازل عن العقد": "assignment of the contract", "حوالة الحق": "assignment of a right",
    "القانون الواجب التطبيق": "governing law", "الاختصاص القضائي": "jurisdiction", "التحكيم": "arbitration",
    "محكمة القاهرة الاقتصادية": "Cairo Economic Court", "إيصال أمانة": "trust receipt (blank-signed receipt)",
    "شيك ضمان": "guarantee cheque", "استمارة 6": "social-insurance employment-termination form (Form 6)",
    "عقد إذعان": "adhesion contract", "الإرادة المنفردة": "unilateral will", "الخطأ الجسيم": "gross fault",
    "الغش": "fraud", "الأتعاب": "fees", "المستخلص": "payment certificate / invoice (construction)",
    "ضريبة القيمة المضافة": "value-added tax", "ش.م.م": "limited liability company (S.A.E. / LLC)",
    "السجل التجاري": "commercial register",
}
