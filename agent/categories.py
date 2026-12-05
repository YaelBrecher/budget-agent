"""Expense categories: stable English ids, Hebrew labels and keyword rules."""

from __future__ import annotations

import re
from enum import StrEnum


class Category(StrEnum):
    """Category ids. The LLM must answer with one of these values."""

    GROCERIES = "groceries"
    HOUSING = "housing"
    UTILITIES = "utilities"
    TRANSPORT = "transport"
    COMMUNICATION = "communication"
    EDUCATION = "education"
    HEALTH = "health"
    INSURANCE = "insurance"
    CLOTHING = "clothing"
    HOUSEHOLD = "household"
    DINING = "dining"
    DONATIONS = "donations"
    CASH = "cash"
    FEES = "fees"
    SAVINGS = "savings"
    INCOME = "income"
    OTHER = "other"


LABELS_HE: dict[Category, str] = {
    Category.GROCERIES: "מזון וסופר",
    Category.HOUSING: "דיור",
    Category.UTILITIES: "חשמל, מים וגז",
    Category.TRANSPORT: "תחבורה ורכב",
    Category.COMMUNICATION: "תקשורת",
    Category.EDUCATION: "חינוך",
    Category.HEALTH: "בריאות",
    Category.INSURANCE: "ביטוחים",
    Category.CLOTHING: "ביגוד והנעלה",
    Category.HOUSEHOLD: "משק בית וכלי בית",
    Category.DINING: "אוכל בחוץ",
    Category.DONATIONS: "צדקה ותרומות",
    Category.CASH: "משיכות מזומן",
    Category.FEES: "עמלות בנק",
    Category.SAVINGS: "חיסכון",
    Category.INCOME: "הכנסות",
    Category.OTHER: "אחר",
}

# Keyword rules, checked in order. Keep keywords specific enough to avoid false matches.
KEYWORDS: dict[Category, tuple[str, ...]] = {
    Category.GROCERIES: (
        "שופרסל",
        "רמי לוי",
        "יוחננוף",
        "ויקטורי",
        "אושר עד",
        "חצי חינם",
        "יש חסד",
        "מגה בעיר",
        "טיב טעם",
        "קשת טעמים",
        "סופר",
        "מכולת",
        "מינימרקט",
        "ירקן",
        "ירקות",
        "פירות",
        "קצביה",
        "אטליז",
        "מאפיה",
        "מאפה",
        "שוק",
        "supermarket",
        "grocery",
        "shufersal",
        "rami levy",
    ),
    Category.HOUSING: (
        "משכנתא",
        "משכנתה",
        "שכר דירה",
        "שכירות",
        "ועד בית",
        "ארנונה",
        "עירייה",
        "rent",
        "mortgage",
    ),
    Category.UTILITIES: (
        "חברת החשמל",
        "חשמל",
        "תאגיד מים",
        "מי ",
        "מים ",
        "סופרגז",
        "אמישראגז",
        "פזגז",
        "גז ",
        "electric",
        "water",
    ),
    Category.TRANSPORT: (
        "דלק",
        "פז ",
        "סונול",
        "דור אלון",
        "תן ",
        "רב קו",
        "רב-קו",
        "רכבת",
        "אגד",
        "מונית",
        "גט ",
        "חניה",
        "חנייה",
        "פנגו",
        "סלופארק",
        "מוסך",
        "צמיגים",
        "טסט",
        "רישוי",
        "fuel",
        "parking",
        "taxi",
    ),
    Category.COMMUNICATION: (
        "בזק",
        "פרטנר",
        "סלקום",
        "פלאפון",
        "גולן טלקום",
        "הוט ",
        "hot ",
        "אינטרנט",
        "019",
        "012",
        "רימון",
        "נטספארק",
        "internet",
        "mobile",
    ),
    Category.EDUCATION: (
        "תלמוד תורה",
        'ת"ת',
        "ישיבה",
        "סמינר",
        "גן ילדים",
        "גני",
        "מעון",
        "צהרון",
        "שכר לימוד",
        "בית ספר",
        "ספרי לימוד",
        "חיידר",
        "school",
        "tuition",
    ),
    Category.HEALTH: (
        "מכבי",
        "כללית",
        "מאוחדת",
        "לאומית שירותי בריאות",
        "בית מרקחת",
        "סופר-פארם",
        "סופר פארם",
        "רופא",
        "מרפאה",
        "שיניים",
        "אופטיקה",
        "pharmacy",
        "clinic",
    ),
    Category.INSURANCE: (
        "ביטוח",
        "הראל",
        "מגדל",
        "הפניקס",
        "מנורה",
        "איילון",
        "insurance",
    ),
    Category.CLOTHING: (
        "ביגוד",
        "הלבשה",
        "נעליים",
        "נעלי",
        "גרביים",
        "חליפות",
        "כובעים",
        "clothing",
        "shoes",
    ),
    Category.HOUSEHOLD: (
        "כלי בית",
        "הום סנטר",
        "איקאה",
        "ACE",
        "חומרי ניקוי",
        "כלבו",
        "מוצרי חשמל",
        "home center",
        "ikea",
    ),
    Category.DINING: (
        "מסעדה",
        "פיצה",
        "פיצריה",
        "שווארמה",
        "פלאפל",
        "קפה",
        "בית קפה",
        "וולט",
        "תן ביס",
        "restaurant",
        "pizza",
        "wolt",
    ),
    Category.DONATIONS: (
        "צדקה",
        "תרומה",
        "תרומות",
        "קופת העיר",
        "ועד הרבנים",
        'גמ"ח',
        "גמח",
        "מעשרות",
        "donation",
        "charity",
    ),
    Category.CASH: ("משיכת מזומן", "משיכה מכספומט", "כספומט", "מזומן", "atm", "cash withdrawal"),
    Category.FEES: ("עמלה", "עמלת", "דמי ניהול חשבון", "דמי כרטיס", "ריבית חובה", "fee"),
    Category.SAVINGS: ("הפקדה לחיסכון", "חיסכון", "פיקדון", "קופת גמל", "savings", "deposit"),
}

_WORD = r"[\w\"']"


def _compile(keyword: str) -> re.Pattern[str]:
    escaped = re.escape(keyword.strip()) + (r"(?!\w)" if keyword.endswith(" ") else "")
    # Hebrew bank texts are short; require a word boundary at the start of the keyword only,
    # so "דלק" matches "דלק ישראל" and "תחנת דלק" but "מים" does not match inside "סיימים".
    return re.compile(rf"(?<!{_WORD}){escaped}", re.IGNORECASE)


# Money coming in from these sources is income even if another rule would match
# (for example "ביטוח לאומי" child allowance must not reduce the insurance expenses).
INCOME_KEYWORDS: tuple[str, ...] = (
    "משכורת",
    "שכר עבודה",
    "קצבת",
    "קצבה",
    "ביטוח לאומי",
    "החזר מס",
    "מענק",
    "העברה מ",
    "salary",
    "payroll",
)

# Longest keyword first, so "סופר פארם" wins over "סופר" and "סופרגז" over "סופר".
_RULES: tuple[tuple[Category, re.Pattern[str]], ...] = tuple(
    (category, _compile(keyword))
    for category, keyword in sorted(
        ((c, k) for c, words in KEYWORDS.items() for k in words),
        key=lambda item: -len(item[1].strip()),
    )
)
_INCOME_RULES: tuple[re.Pattern[str], ...] = tuple(_compile(k) for k in INCOME_KEYWORDS)


def categorize_by_rules(description: str, amount_is_income: bool = False) -> Category | None:
    """Return a category from the keyword rules, or None when no rule matches.

    Positive amounts (money coming in) are income unless they look like a refund of a known
    expense category, which keeps the category totals honest.
    """
    text = f" {description.strip()} "
    if amount_is_income and any(pattern.search(text) for pattern in _INCOME_RULES):
        return Category.INCOME
    for category, pattern in _RULES:
        if pattern.search(text):
            return category
    if amount_is_income:
        return Category.INCOME
    return None


def parse_category(value: str) -> Category:
    """Parse an id (or a Hebrew label) returned by the model; unknown values become OTHER."""
    cleaned = value.strip().lower()
    for category in Category:
        if cleaned == category.value or cleaned == LABELS_HE[category]:
            return category
    return Category.OTHER


def label(category: str) -> str:
    """Hebrew display label for a category id."""
    try:
        return LABELS_HE[Category(category)]
    except ValueError:
        return LABELS_HE[Category.OTHER]
