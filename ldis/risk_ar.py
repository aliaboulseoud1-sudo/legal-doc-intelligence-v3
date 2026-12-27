"""Arabic (Egyptian-law-aware) risk rules.

Patterns are written in natural Arabic spelling and normalised at import time with the same
normaliser used on the text (أ/إ/آ->ا, ى->ي, ة->ه, ؤ->و, ئ->ي, no tashkeel), so spelling variants
match. In patterns a literal space means "one or more whitespace characters".

Each rule carries Arabic text for the UI plus an English translation and, where relevant, a key into
``egypt_law.REFS``. Rules flag language that is *commonly* unfavourable to the party it binds, or
that may conflict with mandatory Egyptian rules; they are decision support, not legal advice, and
the legal references must be confirmed by a licensed Egyptian lawyer (see docs/LEGAL_BASIS.md).
"""
from __future__ import annotations

import re

from .lang import normalize_ar_pattern
from .risk import Rule
from .textutils import iter_durations_ar, to_days

_MAS = r"مس(?:ؤ|ئو|ؤو|وو)لي"  # مسؤولية / مسئولية / مسووليه ...
_MASADJ = r"مس(?:ؤ|ئو|ؤو|وو)لا?"  # مسؤولاً / مسئولاً


def _p(pattern: str) -> re.Pattern:
    pattern = pattern.replace("<MAS>", _MAS).replace("<MASADJ>", _MASADJ)
    return re.compile(normalize_ar_pattern(pattern.replace(" ", r"\s+")))


# --------------------------------------------------------------------------- #
# Predicates
# --------------------------------------------------------------------------- #
def _interest_over(limit: float):
    def pred(m: re.Match, _text: str) -> bool:
        per = m.group("p")
        mult = 365 if "يوم" in per else 52 if "اسبوع" in per else 12 if "شهر" in per else 1
        return float(m.group("n")) * mult > limit
    return pred


_NOTICE = _p(r"(?:يخطر|اخطار|انذار|اشعار|اعلان)\S*(?: \S+){0,14}? (?:قبل|بمده)")


def _long_notice(_m: re.Match, text: str) -> bool:
    for nm in _NOTICE.finditer(text):
        window = text[nm.start(): nm.end() + 70]
        if any(to_days(n, u) >= 60 for n, u in iter_durations_ar(window)):
            return True
    return False


_GEO_WIDE = _p(r"علي مستوي (?:العالم|الجمهوريه|جميع)|في (?:اي مكان|جميع انحاء|كافه انحاء|العالم)|حول العالم|"
               r"داخل (?:مصر|الجمهوريه|جمهوريه مصر العربيه) وخارجها|داخل وخارج (?:مصر|الجمهوريه)|دون تحديد (?:المنطقه|نطاق)")


def _broad_non_compete(_m: re.Match, text: str) -> bool:
    return bool(_GEO_WIDE.search(text)) or any(to_days(n, u) >= 730 for n, u in iter_durations_ar(text))


_TRIG = (r"(?:في اي وقت|دون سبب|بدون سبب|بلا سبب|دون ابداء|بدون ابداء|بمحض ارادته|بارادته المنفرده|بارادتها المنفرده|"
         r"وفق تقديره|حسب تقديره|بمطلق ارادته|دون اخطار|بدون اخطار)")
_MUTUAL = _p(r"لكل من الطرفين|لاي من الطرفين|لكلا الطرفين|لكل طرف|لاي طرف|كل من الطرفين")
_NC = (r"عدم المنافسه|نشاط (?:منافس|مماثل|مشابه)|بعدم (?:العمل|التعامل|التعاقد)(?: \S+){0,8}? (?:جهه )?(?:منافس\S*|مماثل\S*|مشابه\S*)|"
       r"الجهه المنافسه")
_PERIOD = (r"(?P<p>شهريا|في الشهر|عن كل شهر|كل شهر|سنويا|في السنه|عن كل سنه|كل سنه|يوميا|في اليوم|عن كل يوم|"
           r"اسبوعيا|عن كل اسبوع)")

AR_RULES: list[Rule] = [
    Rule(
        "ar_unlimited_liability", "مسؤولية غير محدودة", "high",
        _p(r"<MAS>\S*(?: \S+){0,8}? (?:غير محدوده|غير محدده|بلا حدود|بدون حدود|مطلقه)|(?:دون|بدون|بلا) (?:اي )?(?:حد اقصي|سقف)"),
        "لا يوجد سقف لمسؤولية أحد الطرفين، فقد تتجاوز المطالبة الواحدة قيمة العقد بكثير.",
        "التفاوض على حد أقصى متبادل للمسؤولية (مثل الأتعاب المدفوعة خلال 12 شهراً) مع استثناء الغش والخطأ الجسيم فقط.",
        name_en="Unlimited liability",
        explanation_en="One party's liability is uncapped, so a single claim could far exceed the value of the contract.",
        recommendation_en="Negotiate a mutual cap (e.g. fees paid in the previous 12 months) with carve-outs only for fraud and gross fault.",
        legal_ref="civil_217",
    ),
    Rule(
        "ar_sole_burden", "تحميل طرف واحد بكافة الأضرار والخسائر", "medium",
        _p(r"(?:يتحمل|تتحمل|يلتزم بتحمل)(?: \S+){0,4}? (?:كافه|جميع) (?:الاضرار|الخسائر|التعويضات|المطالبات|الاعباء)"),
        "يتحمل أحد الطرفين وحده جميع الأضرار والخسائر دون تحديد أو مقابلة بمسؤولية الطرف الآخر.",
        "حصر المسؤولية في الأضرار المباشرة الناشئة عن خطأ الطرف المسؤول، وجعل الالتزام متبادلاً.",
        name_en="One party bears all losses",
        explanation_en="One party alone bears all damages and losses, with no limit and no corresponding responsibility on the other side.",
        recommendation_en="Limit liability to direct damages caused by the responsible party's own fault and make it mutual.",
        legal_ref="civil_149",
    ),
    Rule(
        "ar_exemption_gross_fault", "إعفاء من المسؤولية يشمل الغش أو الخطأ الجسيم", "high",
        _p(r"(?:يعفي|اعفاء|لا يسال|لا يكون <MASADJ>|لا يتحمل)(?: \S+){0,14}? (?:حتي|ولو|بما في ذلك)(?: \S+){0,4}? "
           r"(?:الخطا الجسيم|الغش|التدليس|الخطا العمدي|الاهمال الجسيم)"),
        "يعفي النص أحد الطرفين من المسؤولية حتى في حالة الغش أو الخطأ الجسيم، وهو ما لا يجيزه القانون في المسؤولية العقدية؛ "
        "فقد يُقضى ببطلان النص في هذا الشق.",
        "حذف الاستثناء أو قصر الإعفاء على الأضرار غير المباشرة مع بقاء المسؤولية عن الغش والخطأ الجسيم.",
        name_en="Liability exemption covering fraud or gross fault",
        explanation_en="The clause exempts a party even for fraud or gross fault. Egyptian law does not allow a party to contract out of "
                       "its own fraud or gross fault, so the clause is likely unenforceable to that extent (verify).",
        recommendation_en="Delete the carve-in, or limit the exemption to indirect damages while keeping liability for fraud and gross fault.",
        legal_ref="civil_217",
    ),
    Rule(
        "ar_penalty_clause", "شرط جزائي أو غرامة تأخير بلا حد أقصى", "medium",
        _p(r"الشرط الجزايي|غرامه(?: \S+)? تاخير\S*|غرامات(?: \S+)? تاخير\S*|التعويض (?:الاتفاقي|الجزافي)"),
        "غرامات أو تعويض اتفاقي دون سقف قد تكون مبالغاً فيها. وللقاضي تخفيض التعويض الاتفاقي إذا ثبت أن الدائن لم يصبه ضرر "
        "أو أن التقدير مبالغ فيه، لكن لا يُنصح بالاعتماد على ذلك.",
        "وضع حد أقصى للغرامة (نسبة من قيمة العقد) وربطها بضرر متوقع فعلاً، وجعلها متبادلة.",
        unless=_p(r"بحد اقصي|لا يزيد|لا تزيد|لا يجاوز|لا تجاوز|لا يتجاوز|لا تتجاوز|بما لا يجاوز|بما لا يتجاوز|حتي نسبه"),
        context=250,
        name_en="Uncapped penalty / delay-fine clause",
        explanation_en="Agreed penalties without a cap may be exaggerated. A court may reduce agreed compensation if the creditor "
                       "suffered no harm or the amount is exaggerated, but you should not rely on that.",
        recommendation_en="Cap the penalty (e.g. a percentage of the contract value), tie it to foreseeable loss and make it mutual.",
        legal_ref="civil_223_224",
    ),
    Rule(
        "ar_excessive_interest", "فائدة تأخيرية تتجاوز الحد القانوني (7%)", "high",
        _p(r"(?P<n>\d+(?:\.\d+)?)\s*(?:%|بالمايه|في المايه)(?: \S+){0,4}? " + _PERIOD),
        "الفائدة الاتفاقية عن التأخير في السداد لا يجوز أن تزيد على 7% سنوياً، وأي اتفاق على نسبة أعلى يُخفَّض إلى الحد الأقصى "
        "(مع استثناء العمليات المصرفية).",
        "النزول بالنسبة إلى 7% سنوياً أو أقل، أو اعتماد الفائدة القانونية (4% مدني / 5% تجاري).",
        requires=_p(r"فائد|فوائد"),
        predicate=_interest_over(7),
        context=200,
        name_en="Delay interest above the legal 7% cap",
        explanation_en="Agreed delay interest may not exceed 7% per year; a higher agreed rate is reduced to the cap "
                       "(banking operations are excluded).",
        recommendation_en="Reduce the rate to 7% p.a. or less, or use the legal rate (4% civil / 5% commercial).",
        legal_ref="civil_226_227",
    ),
    Rule(
        "ar_compound_interest", "فوائد مركبة", "medium",
        _p(r"فوائد مركبه|فايده مركبه|فوائد علي (?:ال)?فوائد|فايده علي (?:ال)?فايده|رسمله (?:ال)?فوائد|متجمد (?:ال)?فوائد"),
        "احتساب فائدة على الفوائد المتجمدة مقيَّد في القانون المدني ولا يجوز إلا في حالات تجارية محددة.",
        "حذف النص أو قصره على ما يجيزه القانون صراحة.",
        name_en="Compound interest",
        explanation_en="Charging interest on accrued interest is restricted by the Civil Code, with limited commercial exceptions.",
        recommendation_en="Delete the term or limit it to what the law expressly permits.",
        legal_ref="civil_interest_compound",
    ),
    Rule(
        "ar_one_sided_termination", "حق منفرد لأحد الطرفين في إنهاء العقد", "high",
        _p(r"(?:يحق|يجوز|من حق) (?:\S+ ){1,5}?(?:انهاء|فسخ|الغاء)\S*(?: \S+){0,14}? " + _TRIG +
           r"|(?:لل?طرف|للشركه|للمؤجر|لصاحب العمل|للمقاول)(?: \S+){0,2}? (?:وحده )?(?:الحق|الخيار) في (?:انهاء|فسخ|الغاء)\S*(?: \S+){0,14}? " + _TRIG),
        "يملك طرف واحد إنهاء العقد في أي وقت أو دون سبب بينما يُقيَّد الطرف الآخر، مما يخلّ بتوازن العقد ويهدد استقراره.",
        "جعل الحق متبادلاً، أو اشتراط مهلة إخطار مناسبة وتعويض عن نفقات الإنهاء.",
        unless=_MUTUAL, context=60,
        name_en="One-sided right to terminate",
        explanation_en="One party can end the contract at any time or without reason while the other is restricted, "
                       "unbalancing the deal and creating lock-in and uncertainty.",
        recommendation_en="Make the right mutual, or require reasonable notice and compensation for wind-down costs.",
        legal_ref="civil_149",
    ),
    Rule(
        "ar_rescission_without_notice", "فسخ تلقائي دون إنذار أو حكم قضائي", "medium",
        _p(r"(?:دون|بدون) (?:حاجه|الحاجه) (?:الي|لي) (?:انذار|اخطار|تنبيه|حكم|اللجوء)|(?:دون|بدون) (?:سبق )?(?:انذار|اخطار|تنبيه)|"
           r"من تلقاء نفسه|بقوه القانون"),
        "ينفسخ العقد دون إنذار أو لجوء للقضاء. ويُعد ذلك شرطاً فاسخاً صريحاً قد يسلب القاضي سلطته في تقدير الإخلال، "
        "فيصبح أي إخلال سبباً للفسخ حتى لو كان يسيراً.",
        "اشتراط إنذار كتابي (على يد محضر) ومهلة لتصحيح الإخلال، وحصر الفسخ في الإخلال الجوهري.",
        requires=_p(r"فسخ|مفسوخ|منفسخ|ينفسخ|انهاء|ينتهي"),
        name_en="Automatic rescission without notice or court order",
        explanation_en="The contract is rescinded without a formal notice or court ruling. An express rescission clause can remove the "
                       "judge's discretion, so even a minor breach may become grounds for rescission.",
        recommendation_en="Require a written notice (served by bailiff) and a cure period, and limit rescission to material breach.",
        legal_ref="civil_157_158",
    ),
    Rule(
        "ar_auto_renewal", "تجديد تلقائي للعقد", "medium",
        _p(r"(?:يتجدد|يجدد|تجدد|يمتد|تمتد|تجديده|تجديدها)(?: \S+){0,6}? (?:تلقائي\S*|ضمني\S*|من تلقاء نفسه)"),
        "يتجدد العقد من تلقاء نفسه، وقد يلتزم الطرف بمدة إضافية إذا فاته موعد الإخطار.",
        "تسجيل موعد الإخطار بعدم التجديد، أو جعل التجديد باتفاق كتابي جديد.",
        name_en="Automatic renewal",
        explanation_en="The contract renews by itself and a party may be locked in for another term if it misses the notice deadline.",
        recommendation_en="Diarise the non-renewal deadline or make renewal subject to a new written agreement.",
    ),
    Rule(
        "ar_long_renewal_notice", "مهلة طويلة للإخطار بعدم التجديد", "high",
        _p(r"(?:يتجدد|يجدد|تجدد|يمتد|تمتد|تجديده|تجديدها)(?: \S+){0,6}? (?:تلقائي\S*|ضمني\S*|من تلقاء نفسه)"),
        "يتطلب إلغاء التجديد التلقائي إخطاراً قبل 60 يوماً أو أكثر، مما يسهّل فوات الموعد.",
        "تقصير المهلة إلى 30 يوماً أو أقل، أو إلزام الطرف الآخر بإرسال تذكير قبل الموعد.",
        predicate=_long_notice,
        name_en="Long non-renewal notice window",
        explanation_en="Cancelling auto-renewal requires 60+ days' notice, which makes it easy to miss the window.",
        recommendation_en="Shorten the notice period to 30 days or less, or require the other side to send a renewal reminder.",
    ),
    Rule(
        "ar_one_sided_modification", "حق منفرد في تعديل العقد", "high",
        _p(r"(?:يحق|يجوز|من حق) (?:\S+ ){1,5}?(?:تعديل|تغيير|زياده|تحديث|مراجعه)(?: \S+){0,10}? "
           r"(?:بارادته المنفرده|دون موافقه|بدون موافقه|دون الرجوع|دون اخطار|بدون اخطار|في اي وقت|وفق تقديره|بمطلق ارادته|بمحض ارادته|بمجرد اخطار|بمجرد اعلان)"
           r"|(?:يحتفظ|تحتفظ) (?:\S+ ){1,4}?بالحق في (?:تعديل|تغيير|زياده)(?: \S+){0,10}? (?:في اي وقت|دون|بارادته|بمحض)"),
        "يستطيع طرف واحد تغيير شروط العقد أو الأتعاب دون موافقة الطرف الآخر، بينما الأصل أن العقد لا يُعدَّل إلا باتفاق الطرفين.",
        "اشتراط أن يتم أي تعديل بملحق مكتوب موقع من الطرفين، مع حق الطرف الآخر في الإنهاء إذا لم يقبل التعديل.",
        unless=_MUTUAL, context=60,
        name_en="Unilateral right to modify the contract",
        explanation_en="One party can change the terms or the fees without the other's consent, whereas a contract is normally "
                       "modifiable only by agreement of both parties.",
        recommendation_en="Require any amendment to be a written addendum signed by both parties, with a right to terminate if a change is not accepted.",
        legal_ref="civil_147_1",
    ),
    Rule(
        "ar_non_compete", "التزام بعدم المنافسة", "medium",
        _p(_NC),
        "يقيّد حرية الطرف في التعامل مع الغير؛ ويُنظر في مشروعية القيد بحسب مدته ونطاقه الجغرافي ونوع النشاط والمصلحة المشروعة التي يحميها.",
        "التأكد من أن القيد محدد المدة والنطاق ومتناسب مع المصلحة المشروعة، وأنه مكتوب بوضوح.",
        name_en="Non-compete restriction",
        explanation_en="Restricts the party's freedom to deal with others; enforceability depends on duration, geography, type of "
                       "activity and the legitimate interest protected. For employment contracts also check Labour Law No. 14 of 2025.",
        recommendation_en="Confirm the restriction is limited in time and scope, proportionate to a legitimate interest, and clearly drafted.",
    ),
    Rule(
        "ar_broad_non_compete", "عدم منافسة طويل المدة أو واسع النطاق", "high",
        _p(_NC),
        "القيد تزيد مدته على سنتين و/أو يمتد إلى نطاق واسع (داخل مصر وخارجها أو العالم)، وقد تراه المحاكم مبالغاً فيه قياساً بالمصلحة المشروعة.",
        "تقصير المدة (6–12 شهراً) وحصر النطاق الجغرافي والنشاط في ما يمارسه الطرف فعلاً.",
        predicate=_broad_non_compete,
        name_en="Long or wide-scope non-compete",
        explanation_en="The restriction lasts two years or more and/or covers a wide area (in and outside Egypt, or worldwide), "
                       "which courts may consider disproportionate to the legitimate interest.",
        recommendation_en="Shorten the period (6-12 months) and limit geography and activity to what the party actually does.",
    ),
    Rule(
        "ar_advance_resignation", "توقيع استقالة أو استمارة 6 مقدماً", "high",
        _p(r"(?:استقاله|استماره 6|استماره رقم 6)(?: \S+){0,3}? (?:مقدما|مسبقا|مسبقه|مقدمه|علي بياض|بدون تاريخ|دون تاريخ)|"
           r"(?:توقيع|يوقع|التوقيع|بالتوقيع)(?: \S+){0,6}? (?:استقاله|استماره 6)(?: \S+){0,6}? "
           r"(?:مقدما|مسبقا|مسبقه|علي بياض|عند التعيين|قبل (?:بدء|مباشره))"),
        "توقيع العامل مقدماً على استقالة أو على استمارة إنهاء الخدمة (استمارة 6) يتيح لصاحب العمل إنهاء العلاقة متى شاء، "
        "ويلتف على الحماية المقررة للعامل، وقد لا يُعتد به قضاءً.",
        "حذف الشرط وعدم توقيع أي أوراق على بياض أو مسبقة التاريخ.",
        name_en="Resignation / Form 6 signed in advance",
        explanation_en="Having the employee sign a resignation or the social-insurance termination form (Form 6) in advance lets the "
                       "employer end employment at will and circumvents statutory protection; courts may not uphold it (verify).",
        recommendation_en="Delete the clause and never sign blank or pre-dated papers.",
        legal_ref="labour_14_2025",
    ),
    Rule(
        "ar_trust_receipt", "إيصال أمانة أو شيك/سند ضمان", "high",
        _p(r"(?:ايصال|ايصالات|وصل|وصولات) امانه|(?:شيك|شيكات|سند|سندات|كمبياله|كمبيالات|ايصال)(?: \S+){0,4}? "
           r"(?:ضمان|علي بياض|بدون تاريخ|دون تاريخ|بدون مبلغ)|(?:ضمانا|كضمان|علي سبيل الضمان)(?: \S+){0,6}? "
           r"(?:شيك|شيكات|سند اذني|ايصال امانه|كمبياله)"),
        "تسليم إيصال أمانة أو شيك أو سند إذني على سبيل الضمان – خصوصاً إذا كان على بياض – يعرّض الموقّع لمخاطر جنائية "
        "(خيانة الأمانة) إضافة إلى المسؤولية المدنية، وقد يُستعمل في غير الغرض المتفق عليه.",
        "عدم تسليم أوراق على بياض؛ وإن لزم الضمان فيكون بسند محدد القيمة والسبب كتابةً مع رده فور انتهاء الالتزام.",
        name_en="Trust receipt or guarantee cheque / promissory note",
        explanation_en="Handing over a trust receipt, cheque or promissory note as security - especially blank - exposes the signatory "
                       "to criminal risk (breach of trust) in addition to civil liability, and the paper can be used beyond the agreed purpose.",
        recommendation_en="Do not hand over blank papers; if security is needed use a note with a written amount and purpose, returned as soon as the obligation ends.",
        legal_ref="penal_340_341",
    ),
    Rule(
        "ar_foreign_law_forum", "قانون أو جهة تقاضي أجنبية", "medium",
        _p(r"قانون\S* (?:دوله |ولايه )?(?:ال)?(?:انجلي\S*|بريطان\S*|امريك\S*|اماراتي\S*|سعودي\S*|فرنسي\S*|سويسر\S*|كويت\S*|قطر\S*|اردن\S*|الماني\S*|انجلترا|نيويورك|دبي|لندن)|"
           r"قوانين (?:دوله )?(?:ال)?(?:انجلترا|كويت|الامارات|السعوديه|فرنسا|سويسرا|قطر|الاردن|المانيا|بريطانيا|ولايه \S+)|"
           r"(?:محاكم|محكمه|التحكيم|تحكيم|مقر التحكيم)(?: \S+){0,8}? (?:بمدينه |في مدينه |في |ب)?(?:لندن|دبي|ابوظبي|باريس|جنيف|نيويورك|الرياض|الدوحه|سنغافوره|زيورخ|فيينا)"),
        "اختيار قانون أو محكمة أو تحكيم خارج مصر قد يرفع تكلفة النزاع وصعوبة التنفيذ، وقد يصطدم بقواعد النظام العام المصرية الآمرة.",
        "النص على القانون المصري ومقر التحكيم أو المحكمة في مصر ما لم توجد مصلحة تجارية واضحة في غير ذلك.",
        name_en="Foreign governing law or forum",
        explanation_en="Choosing a foreign law, court or arbitration seat can raise the cost and difficulty of a dispute and may "
                       "conflict with mandatory Egyptian public-policy rules.",
        recommendation_en="Provide for Egyptian law and an Egyptian court or arbitration seat unless there is a clear commercial reason otherwise.",
    ),
    Rule(
        "ar_arbitration", "شرط تحكيم", "low",
        _p(r"التحكيم|تحكيم|المحكمين|هييه تحكيم"),
        "إحالة المنازعات إلى التحكيم تحرم الأطراف من التقاضي أمام المحاكم وتقيّد الطعن على الحكم، وقد تكون تكلفتها مرتفعة.",
        "التحقق من مقر التحكيم ولغته وعدد المحكمين والمؤسسة (مثل مركز القاهرة الإقليمي للتحكيم التجاري الدولي) وتوزيع التكاليف.",
        name_en="Arbitration clause",
        explanation_en="Referring disputes to arbitration removes access to the courts, limits challenge of the award and can be costly.",
        recommendation_en="Check the seat, language, number of arbitrators, institution (e.g. CRCICA) and cost allocation.",
        legal_ref="arbitration_27_1994",
    ),
    Rule(
        "ar_waiver_of_recourse", "تنازل عن حق الطعن أو اللجوء للقضاء", "medium",
        _p(r"\b[وف]?(?:يتنازل|تنازل|تتنازل|نزولا)(?: \S+){0,6}? عن (?:اي )?(?:حق|حقوق|الحق)\S*(?: \S+){0,4}? "
           r"(?:اللجوء|الطعن|الرجوع|المطالبه|الاعتراض|التقاضي)"),
        "التنازل المسبق عن حق التقاضي أو الطعن قد لا يُعتد به لأن حق التقاضي مكفول، لكنه يدل على اختلال في توازن العقد.",
        "حذف التنازل أو قصره على إجراءات محددة ومتبادلة.",
        name_en="Waiver of the right to appeal or go to court",
        explanation_en="An advance waiver of the right to litigate or challenge may be unenforceable (access to courts is constitutionally "
                       "protected) but signals an imbalanced deal (verify).",
        recommendation_en="Delete the waiver or limit it to specific, mutual procedures.",
    ),
    Rule(
        "ar_exceptional_circumstances_waiver", "التنازل عن نظرية الظروف الطارئة", "medium",
        _p(r"\b[وف]?(?:يتنازل|تنازل)(?: \S+){0,8}? (?:نظريه الظروف الطارئه|الظروف الطارئه|الحوادث الاستثنائيه|الماده 147)|"
           r"لا يجوز(?: \S+){0,6}? التمسك (?:ب)?(?:الظروف الطارئه|الحوادث الاستثنائيه|نظريه الظروف الطارئه)|"
           r"(?:يسقط|اسقاط|يستبعد)(?: \S+){0,5}? الظروف الطارئه"),
        "يمنع النص أحد الطرفين من التمسك بالظروف الطارئة. والمادة 147/2 من القانون المدني تجيز للقاضي رد الالتزام المرهق إلى الحد "
        "المعقول إذا طرأت حوادث استثنائية عامة غير متوقعة، ويقع باطلاً الاتفاق على خلاف ذلك (يُرجى التحقق).",
        "حذف هذا الشرط أو الاكتفاء بإعادة التفاوض بحسن نية عند وقوع الظروف.",
        name_en="Waiver of the exceptional-circumstances doctrine",
        explanation_en="The clause bars a party from invoking exceptional circumstances. Art. 147(2) lets a judge reduce an excessively onerous "
                       "obligation after exceptional unforeseeable public events and a contrary agreement is void (verify).",
        recommendation_en="Delete the clause or replace it with a good-faith renegotiation mechanism.",
        legal_ref="civil_147_2",
    ),
    Rule(
        "ar_non_refundable", "أتعاب أو مبالغ غير قابلة للاسترداد", "medium",
        _p(r"غير (?:قابله|قابل|قابلين) للاسترداد|لا (?:ترد|يرد|تسترد|يسترد)\b|غير (?:مسترده|مسترد)|لا يجوز استرداد"),
        "تُدفع المبالغ حتى لو لم تُقدَّم الخدمة أو انتهى العقد مبكراً بسبب المورّد.",
        "السماح بالاسترداد عن الخدمات غير المنفذة أو عند الفسخ بسبب إخلال مقدم الخدمة.",
        name_en="Non-refundable fees",
        explanation_en="Fees are payable even if the service is not delivered or the contract ends early because of the provider.",
        recommendation_en="Allow refunds for undelivered services or when the contract is terminated for the provider's breach.",
    ),
    Rule(
        "ar_remaining_term_payment", "سداد الأتعاب عن باقي مدة العقد عند الإنهاء", "medium",
        _p(r"(?:سداد|دفع|اداء)(?: \S+){0,10}? (?:باقي|بقيه|كامل) مده العقد|(?:باقي|بقيه) (?:المده|مده التعاقد)"),
        "ينتهي العقد مبكراً لكن يلتزم الطرف بسداد الأتعاب كاملة عن المدة المتبقية، وهو أشبه بتعويض اتفاقي قد يكون مبالغاً فيه.",
        "قصر المستحق على ما تم أداؤه مع مبلغ معقول لتغطية نفقات الإنهاء.",
        name_en="Fees for the remainder of the term on termination",
        explanation_en="The contract ends early but the party must still pay all fees for the remaining term - in effect agreed compensation that may be exaggerated.",
        recommendation_en="Limit what is due to work performed plus a reasonable wind-down amount.",
        legal_ref="civil_223_224",
    ),
    Rule(
        "ar_perpetual_confidentiality", "التزام بالسرية غير محدد المدة", "medium",
        _p(r"الي الابد|(?:دون|بدون) (?:تحديد )?مده|بصفه دائمه|لمده غير محدده|غير محدد المده|بلا مده|مدي الحياه|الي اجل غير مسمي"),
        "التزامات السرية لا تنتهي أبداً، وهو عبء كبير بالنسبة للمعلومات غير الجوهرية.",
        "تحديد مدة (من سنتين إلى خمس سنوات) مع حماية الأسرار التجارية ما دامت سرية.",
        requires=_p(r"سري|سريه|افشاء|افصاح|المعلومات"),
        context=200,
        name_en="Indefinite confidentiality obligation",
        explanation_en="Confidentiality duties never expire, which is burdensome for non-trade-secret information.",
        recommendation_en="Limit to a fixed period (2-5 years), with trade secrets protected for as long as they remain secret.",
    ),
    Rule(
        "ar_perpetual_irrevocable_license", "ترخيص دائم غير قابل للإلغاء", "medium",
        _p(r"(?:دائم\S*|مؤبد\S*|الي الابد)(?: \S+){0,3}? غير قابل\S* للالغاء|غير قابل\S* للالغاء(?: \S+){0,3}? (?:دائم\S*|مؤبد\S*)|لا رجعه فيه"),
        "تُمنح الحقوق بصفة دائمة ولا يمكن سحبها حتى عند إساءة الاستخدام.",
        "قصر الترخيص على غرض ومدة محددين مع حق الإنهاء عند الإخلال.",
        name_en="Perpetual, irrevocable licence",
        explanation_en="Rights are granted permanently with no way to withdraw them, even for misuse.",
        recommendation_en="Limit the licence to a defined purpose and term, with termination for breach.",
    ),
    Rule(
        "ar_broad_ip_assignment", "تنازل واسع عن حقوق الملكية الفكرية", "medium",
        _p(r"\b[وف]?(?:يتنازل|تنازل|تؤول|يؤول|ينقل)(?: \S+){0,8}? (?:كافه|جميع|كل) (?:حقوق|الحقوق)(?: \S+){0,6}? (?:الملكيه|ملكيه|الفكريه)"),
        "ينقل النص كامل حقوق الملكية الفكرية على بيانات أو أعمال مشتقة إلى الطرف الآخر بدلاً من ترخيص محدود.",
        "الاقتصار على ترخيص محدود، واستثناء الحقوق السابقة على العقد.",
        unless=_p(r"السابقه|قبل هذا العقد|فيما عدا|باستثناء|عدا"),
        name_en="Broad IP assignment",
        explanation_en="Transfers ownership of all IP rights in data or derivative works rather than granting a limited licence.",
        recommendation_en="Limit to a licence and carve out pre-existing / background IP.",
    ),
    Rule(
        "ar_as_is_disclaimer", "إخلاء الضمان (كما هي)", "medium",
        _p(r"كما هي|كما هو|بحالتها الراهنه|يخلي(?: \S+){0,3}? <MAS>\S*(?: \S+){0,4}? ضمان\S*"),
        "تُستبعد جميع الضمانات فلا يبقى للطرف المتعاقد سبيل يُذكر إذا كانت الخدمة أو المنتج معيباً.",
        "طلب ضمان على الأقل بمطابقة المواصفات والأداء المهني.",
        name_en="'As is' warranty disclaimer",
        explanation_en="All warranties are excluded, leaving little recourse if the service or product is defective.",
        recommendation_en="Seek at least a warranty of conformance to specifications and professional performance.",
    ),
    Rule(
        "ar_unilateral_assignment", "التنازل عن العقد بإرادة طرف واحد", "medium",
        _p(r"(?:يحق|يجوز|من حق) (?:\S+ ){1,4}?(?:التنازل|حواله|نقل)(?: \S+){0,10}? (?:دون|بدون) (?:موافقه|اخطار|الرجوع)"),
        "يستطيع أحد الطرفين نقل العقد إلى طرف ثالث لم تتم دراسته دون موافقة الطرف الآخر.",
        "اشتراط الموافقة الكتابية على التنازل، أو على الأقل الإخطار مع حق الإنهاء.",
        unless=_MUTUAL, context=60,
        name_en="Assignment without consent",
        explanation_en="A party can transfer the contract to a third party you have not vetted, without your consent.",
        recommendation_en="Require written consent for assignment, or at least notice and a right to terminate.",
    ),
    Rule(
        "ar_foreign_currency", "السداد بعملة أجنبية", "low",
        _p(r"بالدولار|بالعمله الاجنبيه|باليورو"),
        "السداد بعملة أجنبية يعرّض لتقلب سعر الصرف ويلزم التحقق من توافقه مع القواعد المصرية للتعامل بالنقد الأجنبي.",
        "اعتماد الجنيه المصري مع بند لتعديل سعر الصرف إن لزم.",
        requires=_p(r"سداد|يدفع|الدفع|الاجر|الاتعاب|المقابل|الثمن|القيمه|تسدد"),
        name_en="Payment in foreign currency",
        explanation_en="Payment in a foreign currency exposes you to exchange-rate movements and should be checked against Egyptian foreign-exchange rules.",
        recommendation_en="Use Egyptian pounds with an exchange-rate adjustment clause if needed.",
    ),
    Rule(
        "ar_sole_discretion", "قرار وفق التقدير المنفرد", "low",
        _p(r"وفق تقديره(?: \S+)?|حسب تقديره(?: \S+)?|بمطلق ارادته|بمحض ارادته|بارادته المنفرده|بارادتها المنفرده|بتقديره المطلق|حسب ما يراه وحده"),
        "يستطيع طرف أن يقرر منفرداً دون التزام بالتصرف بشكل معقول.",
        "استبدال العبارة بـ«تقدير معقول» أو اشتراط ذكر الأسباب والإخطار.",
        name_en="Decision at sole discretion",
        explanation_en="A party can decide unilaterally without having to act reasonably.",
        recommendation_en="Replace with 'reasonable discretion' or require reasons and notice.",
    ),
]

RULE_INDEX = {r.id: r for r in AR_RULES}

# Document-level expectations: key -> (pattern on normalised text, Arabic message, English message, severity)
AR_EXPECTED = {
    "termination": (_p(r"فسخ|انهاء|ينتهي العقد|انتهاء العقد"), "لا يوجد بند للفسخ أو إنهاء العقد",
                    "No termination / rescission clause found", "medium"),
    "governing_law": (_p(r"القانون الواجب|(?:يخضع|تخضع|يحكم|تحكم|تسري|يسري|تطبق|يطبق)(?: \S+){0,10}? (?:القانون|قانون|قوانين)"),
                      "لم يحدد العقد القانون الواجب التطبيق", "No governing law specified", "medium"),
    "dispute_resolution": (_p(r"التحكيم|محكمه|محاكم|الاختصاص القضايي|المنازعات|الخلافات|وديا"),
                           "لا توجد آلية لفض المنازعات أو تحديد للاختصاص القضائي",
                           "No dispute-resolution mechanism or jurisdiction clause found", "low"),
    "confidentiality": (_p(r"سريه|سري|اسرار|افشاء|افصاح"), "لا يوجد بند للسرية", "No confidentiality clause found", "low"),
}
