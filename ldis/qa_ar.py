"""Arabic language pack for the Q&A engine: question routing, synonyms, presence tests, messages."""
from __future__ import annotations

import re
from typing import Any

from .lang import ar_tokens, normalize_ar, normalize_ar_pattern

NOT_FOUND = "لم أجد في هذا المستند نصاً يجيب عن هذا السؤال."


def _p(p: str) -> str:
    return normalize_ar_pattern(p)


TYPE_HINTS = [(_p(p), t) for p, t in [
    (r"فسخ|انهاء|إنهاء|ينهي|الغاء|إلغاء|ينتهي|انسحاب", "termination"),
    (r"تجديد|يتجدد|تمديد|يمتد", "renewal"),
    (r"سري|سرية|أسرار|افشاء|إفشاء", "confidentiality"),
    (r"تعويض|يعوض|الاعفاء|إعفاء|حماية من", "indemnification"),
    (r"مسؤول|مسئول|ضرر|اضرار|أضرار|سقف", "limitation_of_liability"),
    (r"القانون الواجب|اي قانون|أي قانون|يخضع|قانون", "governing_law"),
    (r"سداد|يدفع|دفع|اتعاب|أتعاب|فاتورة|فواتير|مقابل|فائدة|فوائد|غرامة|استرداد|تكلفة|سعر", "payment"),
    (r"ملكية|حقوق فكرية|ترخيص|براءة", "intellectual_property"),
    (r"منافسة|تنافس|عدم منافسة", "non_compete"),
    (r"ضمان|يضمن|ضمانات", "warranty"),
    (r"قوة قاهرة|ظروف طارئة|ظروف قاهرة|حادث استثنائي|كوارث", "force_majeure"),
    (r"نزاع|منازعات|خلاف|تحكيم|محكمة|قضاء|اختصاص|يقاضي", "dispute_resolution"),
    (r"تنازل عن العقد|حوالة|نقل العقد|الباطن|التنازل", "assignment"),
]]

SYNONYMS = {
    "الغاء": "فسخ انهاء", "انهاء": "فسخ", "فسخ": "انهاء", "ينسحب": "فسخ انهاء", "اسحب": "فسخ انهاء",
    "يدفع": "سداد اتعاب فاتوره", "دفع": "سداد اتعاب", "تكلفه": "اتعاب سداد", "سعر": "اتعاب", "ثمن": "اتعاب",
    "رسوم": "اتعاب", "تاخير": "فايده غرامه", "متاخر": "فايده غرامه", "استرداد": "غير قابله للاسترداد",
    "قانون": "القانون الواجب يخضع", "نزاع": "منازعه منازعات خلاف تحكيم محكمه", "نزاعات": "منازعه منازعات تحكيم محكمه", "تحل": "تسويه تحال تحكيم", "خلافات": "منازعه تحكيم", "محكمه": "اختصاص نزاع", "ارفع": "دعوي نزاع محكمه", "يقاضي": "نزاع محكمه تحكيم",
    "سر": "سريه", "اسرار": "سريه", "مسوول": "مسووليه تعويض", "مسئول": "مسووليه تعويض", "ملكيه": "حقوق ترخيص",
    "تعديل": "يعدل تغيير", "تغيير": "تعديل", "زياده": "تعديل اتعاب", "تجديد": "يتجدد تلقايي", "منافسه": "عدم منافسه",
    "تنازل": "حواله نقل",
}
EXPANSION_WEIGHT = 0.4

PRESENCE = {k: _p(v) for k, v in {
    "termination": r"فسخ|انهاء|ينتهي", "renewal": r"تجديد|يتجدد", "confidentiality": r"سري|افشاء",
    "indemnification": r"يعوض|تعويض|يلتزم بتعويض", "limitation_of_liability": r"مسؤولي|مسئولي|لا يسال",
    "governing_law": r"القانون الواجب|يخضع|قانون", "payment": r"سداد|اتعاب|فاتور|مقابل",
    "intellectual_property": r"ملكيه فكريه|حقوق الملكيه|ترخيص", "non_compete": r"منافس",
    "warranty": r"ضمان|يضمن", "force_majeure": r"قوه قاهره|ظروف قاهره|ظروف طارئه",
    "dispute_resolution": r"تحكيم|محكمه|محاكم|منازعات|نزاع", "assignment": r"التنازل عن|حواله|من الباطن",
}.items()}

TYPE_NAMES = {
    "termination": "الفسخ والإنهاء", "renewal": "التجديد", "confidentiality": "السرية", "indemnification": "التعويض",
    "limitation_of_liability": "حدود المسؤولية", "governing_law": "القانون الواجب التطبيق", "payment": "الأتعاب والسداد",
    "intellectual_property": "الملكية الفكرية", "non_compete": "عدم المنافسة", "warranty": "الضمان",
    "force_majeure": "القوة القاهرة", "dispute_resolution": "فض المنازعات", "assignment": "التنازل عن العقد",
}

_MODIFY = re.compile(_p(r"يعدل|تعديل|يغير|تغيير|يزيد|زياده|يزود|تحديث|يراجع"))


def expansion_terms(question: str) -> str:
    q = normalize_ar(question)
    extra = []
    for w in re.findall(r"[ء-ي]+", q):
        for cand in {w, w[2:] if w.startswith("ال") else w}:
            if cand in SYNONYMS:
                extra.append(SYNONYMS[cand])
    return " ".join(extra)


def hint_types(question: str) -> list[str]:
    q = normalize_ar(question)
    types = [t for pat, t in TYPE_HINTS if re.search(pat, q)]
    if "renewal" in types and "termination" in types and not re.search(_p(r"فسخ|انهاء"), q):
        types.remove("termination")
    if "assignment" in types and "termination" in types and not re.search(_p(r"فسخ|انهاء"), q):
        types.remove("termination")
    if _MODIFY.search(q):
        return []
    return types


def content_words(text: str) -> set[str]:
    return {w[:4] for w in ar_tokens(text) if len(w) >= 3}


def wants_number(q: str) -> bool:
    return bool(re.search(_p(r"كم|مده|مهله|اخطار|مبلغ|نسبه|اتعاب|فايده|يوم"), normalize_ar(q)))


def fact_answer(question: str, ki: dict[str, Any]) -> tuple[str, str] | None:
    q = normalize_ar(question)
    if re.search(_p(r"القانون الواجب|اي قانون|يخضع|يحكم العقد"), q) and ki.get("governing_law"):
        return f"القانون الواجب التطبيق: {ki['governing_law']}.", "governing_law"
    if re.search(_p(r"اطراف|من هم|الطرف الاول|الطرف الثاني|من يتعاقد"), q) and ki.get("parties"):
        ps = "؛ ".join(f"{p['name']} ({p['role']})" for p in ki["parties"])
        return f"أطراف العقد: {ps}.", "parties"
    if re.search(_p(r"تاريخ (?:العقد|التحرير|التوقيع|البدء|السريان)|متي (?:تحرر|ابرم|بدا)"), q) and ki.get("effective_date"):
        return f"تاريخ العقد: {ki['effective_date']}.", "effective_date"
    if (re.search(_p(r"كم (?:مده|تبلغ|تستمر)|مده العقد|مده التعاقد"), q)
            and not re.search(_p(r"اخطار|فسخ|انهاء|تجديد|سداد"), q) and ki.get("term")):
        return f"مدة العقد: {ki['term']}.", "term"
    return None


def per_clause(label: str, text: str) -> str:
    return f"وفقاً للمادة {label}: {text}"


def absent(t: str) -> str:
    return f"لا يبدو أن هذا المستند يتضمن نصاً بشأن «{TYPE_NAMES[t]}»."


ABSENT_NOTE = "الاستنتاج مبني على تصنيف البنود والبحث بالكلمات المفتاحية؛ يُرجى مراجعة النص الكامل للتأكد."
