"""Section skeletons for the documents a brief asks for (PRD FR-7), in French and Arabic.

A template gives the draft its usual section order and adds search topics, in statute wording,
for the rules such a document has to follow. It holds no article numbers and no law: the rules
and their sources still come from the retrieved passages only (hard rule 5). Placeholder rules
keep the facts a brief does not give (parties, amounts, dates, identifiers) as visible gaps.

``pick`` takes the template the brief prompt chose, or else matches the document type and the
brief by keyword, most specific template first. Anything else gets ``GENERIC``.
"""

from dataclasses import dataclass

from workbench.legal.models import Language


@dataclass(frozen=True)
class Template:
    key: str
    name: dict[Language, str]
    # Lower-case substrings of the document type or the brief that select this template
    keywords: tuple[str, ...]
    sections: dict[Language, tuple[str, ...]]
    # Extra search queries for the rules such a document must follow, in statute wording
    topics: dict[Language, tuple[str, ...]]
    # How many topics search. Most templates need 2; a document whose rules sit in many
    # separate articles of one text (a public contract) needs more, or its later sections get
    # no rule to cite and stay bare placeholders.
    topic_limit: int = 2


# Most specific first: a micro-importer is an auto-entrepreneur, a label request concerns a
# start-up, and a start-up deal is an investment.
TEMPLATES: tuple[Template, ...] = (
    Template(
        key="micro_import_supply",
        name={
            "fr": "convention d'approvisionnement avec un auto-entrepreneur micro-importateur",
            "ar": "اتفاقية تموين مع مقاول ذاتي يمارس نشاط الاستيراد المصغر",
        },
        keywords=("micro-import", "micro import", "الاستيراد المصغر", "استيراد مصغر"),
        sections={
            "fr": (
                "Parties",
                "Objet",
                "Statut du fournisseur micro-importateur",
                "Marchandises et quantités",
                "Marchandises exclues",
                "Étiquetage et conformité",
                "Prix et paiement",
                "Livraison",
                "Durée",
                "Règlement des litiges",
            ),
            "ar": (
                "الأطراف",
                "موضوع الاتفاقية",
                "وضعية المورد الممارس للاستيراد المصغر",
                "البضائع وكمياتها",
                "البضائع المستثناة",
                "الوسم والمطابقة",
                "السعر والدفع",
                "التسليم",
                "المدة",
                "تسوية النزاعات",
            ),
        },
        topics={
            "fr": (
                "conditions et modalités d'exercice de l'activité de micro-importation par "
                "l'auto-entrepreneur",
                "marchandises exclues de la micro-importation et plafond des quantités",
                "étiquetage des marchandises micro-importées",
            ),
            "ar": (
                "شروط وكيفيات ممارسة نشاط الاستيراد المصغر من طرف المقاول الذاتي",
                "البضائع المستثناة من الاستيراد المصغر",
            ),
        },
    ),
    Template(
        key="auto_entrepreneur_services",
        name={
            "fr": "contrat de prestation de services avec un auto-entrepreneur",
            "ar": "عقد تقديم خدمات مع مقاول ذاتي",
        },
        keywords=("auto-entrepreneur", "auto entrepreneur", "المقاول الذاتي", "مقاول ذاتي"),
        sections={
            "fr": (
                "Parties",
                "Objet",
                "Statut du prestataire auto-entrepreneur",
                "Durée et délais d'exécution",
                "Prix et modalités de paiement",
                "Obligations du prestataire",
                "Obligations du client",
                "Résiliation",
                "Règlement des litiges",
            ),
            "ar": (
                "الأطراف",
                "موضوع العقد",
                "وضعية المقاول الذاتي",
                "المدة وآجال التنفيذ",
                "المقابل المالي وكيفيات الدفع",
                "التزامات مقدم الخدمة",
                "التزامات الزبون",
                "الفسخ",
                "تسوية النزاعات",
            ),
        },
        topics={
            "fr": (
                "inscription au registre national de l'auto-entrepreneur et carte "
                "d'auto-entrepreneur",
                "déclaration d'existence et numéro d'identification fiscale de l'auto-entrepreneur",
                "domiciliation de l'activité de l'auto-entrepreneur au lieu de résidence",
            ),
            "ar": (
                "التسجيل في السجل الوطني للمقاول الذاتي",
                "توطين نشاط المقاول الذاتي في محل إقامته",
            ),
        },
    ),
    Template(
        key="public_procurement",
        name={"fr": "marché public", "ar": "صفقة عمومية"},
        keywords=(
            "marché public",
            "marchés publics",
            "service contractant",
            "appel d'offres",
            "صفقة عمومية",
            "الصفقات العمومية",
            "الصفقة العمومية",
            "المصلحة المتعاقدة",
        ),
        sections={
            "fr": (
                "Parties",
                "Visas",
                "Objet du marché",
                "Montant et prix",
                "Délai d'exécution",
                "Sous-traitance",
                "Emploi et insertion professionnelle",
                "Garanties",
                "Déclaration de probité",
                "Pénalités de retard",
                "Modalités de paiement",
                "Résiliation",
                "Règlement des litiges",
            ),
            "ar": (
                "الأطراف",
                "التأشيرات",
                "موضوع الصفقة",
                "المبلغ والأسعار",
                "أجل التنفيذ",
                "المناولة",
                "التشغيل والإدماج المهني",
                "الضمانات",
                "التصريح بالنزاهة",
                "عقوبات التأخير",
                "كيفيات الدفع",
                "الفسخ",
                "تسوية النزاعات",
            ),
        },
        # Most needed first: the later sections (penalties, payment, disputes) went out as bare
        # placeholders when only the first two topics searched (dev147, 2026-12-11).
        topics={
            "fr": (
                "pénalités financières pour retard d'exécution, mise en demeure et résiliation "
                "unilatérale du marché public",
                "règlement financier du marché par avances, acomptes et solde, délais de "
                "mandatement et intérêts moratoires",
                "règlement amiable des litiges nés de l'exécution du marché public et recours à "
                "l'arbitrage international",
                "sous-traitance d'une partie du marché public et part confiée aux entreprises de "
                "droit algérien",
                "le marché public vise la loi et la législation en vigueur, déclaration de "
                "probité du partenaire cocontractant",
                "insertion professionnelle de la main-d'œuvre nationale et recours au produit "
                "local dans les appels à la concurrence internationaux",
                "actualisation et révision des prix du marché public",
            ),
            "ar": (
                "العقوبات المالية على التأخير في التنفيذ والإعذار والفسخ من جانب واحد للصفقة "
                "العمومية",
                "التسوية المالية للصفقة بالتسبيقات والدفع على الحساب والتسوية على رصيد الحساب "
                "وفوائد التأخير",
                "الحل الودي للنزاعات التي تطرأ عند تنفيذ الصفقة العمومية واللجوء إلى التحكيم "
                "الدولي",
                "المناولة في الصفقة العمومية والجزء الممنوح للمؤسسات الخاضعة للقانون الجزائري",
                "إشارة الصفقة العمومية إلى القانون والتشريع ذي الصلة والتصريح بالنزاهة",
                "الإدماج المهني لليد العاملة الوطنية واللجوء إلى المنتوج المحلي في دعوات المنافسة "
                "الدولية",
                "تحيين ومراجعة أسعار الصفقة العمومية",
            ),
        },
        topic_limit=6,
    ),
    Template(
        key="startup_label_application",
        name={
            "fr": "demande de label « start-up »",
            "ar": "طلب الحصول على وسم «مؤسسة ناشئة»",
        },
        keywords=(
            "demande de label",
            "demande du label",
            "demande d'obtention du label",
            "طلب الحصول على وسم",
            "طلب وسم",
            "طلب منح وسم",
        ),
        sections={
            "fr": (
                "Demandeur",
                "Description du projet innovant",
                "Respect des critères du label",
                "Pièces jointes",
                "Engagements du demandeur",
            ),
            "ar": (
                "مقدم الطلب",
                "وصف المشروع المبتكر",
                "استيفاء معايير الوسم",
                "الوثائق المرفقة",
                "تعهدات مقدم الطلب",
            ),
        },
        topics={
            "fr": (
                "critères d'attribution du label « start-up »",
                "dossier de demande du label « start-up » et durée de validité",
            ),
            "ar": (
                "معايير منح وسم مؤسسة ناشئة",
                "ملف طلب وسم مؤسسة ناشئة ومدة صلاحيته",
            ),
        },
    ),
    Template(
        key="startup_investment",
        name={
            "fr": "contrat de souscription au capital d'une start-up",
            "ar": "عقد اكتتاب في رأسمال مؤسسة ناشئة",
        },
        keywords=("start-up", "startup", "مؤسسة ناشئة", "المؤسسة الناشئة"),
        sections={
            "fr": (
                "Parties",
                "Objet",
                "Souscription et répartition du capital",
                "Maintien du label",
                "Avantages fiscaux",
                "Déclarations et garanties",
                "Information de l'investisseur",
                "Règlement des litiges",
            ),
            "ar": (
                "الأطراف",
                "الموضوع",
                "الاكتتاب وتوزيع رأس المال",
                "الحفاظ على الوسم",
                "المزايا الجبائية",
                "التصريحات والضمانات",
                "إعلام المستثمر",
                "تسوية النزاعات",
            ),
        },
        topics={
            "fr": (
                "critères du label « start-up » et détention du capital",
                "avantages fiscaux des start-up et des investisseurs",
            ),
            "ar": (
                "معايير وسم مؤسسة ناشئة وحيازة رأس المال",
                "المزايا الجبائية للمؤسسات الناشئة",
            ),
        },
    ),
    Template(
        key="investment_project",
        name={
            "fr": "convention de réalisation d'un investissement",
            "ar": "اتفاقية إنجاز استثمار",
        },
        keywords=(
            "investissement",
            "régime des secteurs",
            "استثمار",
            "الاستثمار",
            "نظام القطاعات",
        ),
        sections={
            "fr": (
                "Parties",
                "Objet",
                "Enregistrement de l'investissement",
                "Délai de réalisation",
                "Biens bénéficiant des avantages",
                "Obligations des parties",
                "Suivi de l'investissement",
                "Règlement des litiges",
            ),
            "ar": (
                "الأطراف",
                "الموضوع",
                "تسجيل الاستثمار",
                "أجل الإنجاز",
                "السلع المستفيدة من المزايا",
                "التزامات الطرفين",
                "متابعة الاستثمار",
                "تسوية النزاعات",
            ),
        },
        topics={
            "fr": (
                "enregistrement de l'investissement et avantages du régime des secteurs",
                "délai de réalisation de l'investissement et suivi",
            ),
            "ar": (
                "تسجيل الاستثمار ومزايا نظام القطاعات",
                "أجل إنجاز الاستثمار ومتابعته",
            ),
        },
    ),
)

GENERIC = Template(
    key="generic",
    name={"fr": "document juridique", "ar": "وثيقة قانونية"},
    keywords=(),
    sections={
        "fr": (
            "Parties",
            "Objet",
            "Durée",
            "Prix et paiement",
            "Obligations des parties",
            "Résiliation",
            "Règlement des litiges",
        ),
        "ar": (
            "الأطراف",
            "الموضوع",
            "المدة",
            "السعر والدفع",
            "التزامات الطرفين",
            "الفسخ",
            "تسوية النزاعات",
        ),
    },
    topics={"fr": (), "ar": ()},
)

_BY_KEY = {t.key: t for t in (*TEMPLATES, GENERIC)}

# What a missing fact becomes in the draft, per kind (FR-7 step 5). Shown to the brief prompt
# and the draft prompt so both name gaps the same way.
PLACEHOLDER_RULES: dict[Language, tuple[str, ...]] = {
    "fr": (
        "partie non nommée : [NOM DU <RÔLE>] (ex. [NOM DU CLIENT]), et [ADRESSE DU <RÔLE>]",
        "montant non donné : [MONTANT EN DA] ou [PRIX EN DA]",
        "date non donnée : [DATE DE <ÉVÉNEMENT>] (ex. [DATE DE SIGNATURE])",
        "identifiant non donné : [NUMÉRO DE <PIÈCE>] (ex. [NUMÉRO D'IDENTIFICATION FISCALE])",
        "lieu non donné : [WILAYA] ou [LIEU]",
        "valeur que la loi encadre : la limite dans le crochet, ex. [DURÉE ≤ 6 MOIS]",
    ),
    "ar": (
        "طرف غير مسمى: [اسم <الصفة>] (مثل [اسم الزبون]) و[عنوان <الصفة>]",
        "مبلغ غير محدد: [المبلغ بالدينار] أو [السعر بالدينار]",
        "تاريخ غير محدد: [تاريخ <الحدث>] (مثل [تاريخ التوقيع])",
        "معرّف غير محدد: [رقم <الوثيقة>] (مثل [رقم التعريف الجبائي])",
        "مكان غير محدد: [الولاية] أو [المكان]",
        "قيمة يحددها القانون: الحد بين المعقوفين، مثل [المدة ≤ 6 أشهر]",
    ),
}


def by_key(key: object) -> Template | None:
    return _BY_KEY.get(key.strip()) if isinstance(key, str) else None


def match(*texts: str) -> Template:
    """The first template, most specific first, with a keyword in the first text that has one
    (the document type before the brief); ``GENERIC`` when none does."""
    for text in texts:
        folded = (text or "").casefold()
        for template in TEMPLATES:
            if any(word in folded for word in template.keywords):
                return template
    return GENERIC


def pick(chosen: object, doc_type: str, brief: str) -> Template:
    """The template the brief prompt chose if it is one of ours, else the keyword match."""
    template = by_key(chosen)
    if template is not None and template is not GENERIC:
        return template
    return match(doc_type, brief)


def outline(template: Template, language: Language) -> str:
    """The numbered section list for the draft prompt."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(template.sections[language], start=1))


def choices() -> str:
    """The template keys and names for the brief prompt, one per line."""
    return "\n".join(f"- {t.key}: {t.name['fr']}" for t in (*TEMPLATES, GENERIC))


def search_topics(template: Template, language: Language, limit: int | None = None) -> list[str]:
    """Up to ``limit`` (default: the template's ``topic_limit``) topic queries, in the task's
    language first."""
    other: Language = "ar" if language == "fr" else "fr"
    cap = template.topic_limit if limit is None else limit
    return [*template.topics[language], *template.topics[other]][:cap]
