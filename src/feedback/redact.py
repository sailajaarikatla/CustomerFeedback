"""Step 3: mask guest personal data and replace employee names with <STAFF>.

Microsoft Presidio is used for English when it is installed (pip install presidio-analyzer
presidio-anonymizer, plus python -m spacy download en_core_web_lg). Pattern rules always run,
so phone numbers, emails, room numbers and loyalty IDs are masked in both languages even
without Presidio.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PATTERNS: list[tuple[str, str]] = [
    ("<EMAIL>", r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    ("<PHONE>", r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    ("<LOYALTY_ID>", r"\b(?:CS|CORAL)[-\s]?\d{6,10}\b"),
    ("<LOYALTY_ID>", r"(?i)\b(?:loyalty|member(?:ship)?|rewards|socio|lealtad)\s*(?:number|no\.?|#|id|número)?\s*:?\s*\d{6,10}\b"),
    ("<ROOM>", r"(?i)\b(?:room|rm\.?|suite|habitación|cuarto)\s*#?\s*\d{2,4}\b"),
    ("<CARD>", r"\b(?:\d[ -]?){13,16}\b"),
]
# "My name is Ana Ruiz" / "me llamo Ana Ruiz" -> keep the phrase, mask the name.
NAME_INTRO = re.compile(r"(?i)\b(my name is|i am|i'm|me llamo|soy)\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?)")
# Presidio entity types we mask, and the tag each becomes.
PRESIDIO_TAGS = {"PERSON": "<PERSON>", "EMAIL_ADDRESS": "<EMAIL>", "PHONE_NUMBER": "<PHONE>",
                 "CREDIT_CARD": "<CARD>", "LOCATION": None, "DATE_TIME": None}


@dataclass
class Redactor:
    staff_names: list[str] = field(default_factory=list)
    use_presidio: bool = True

    def __post_init__(self):
        self._staff_re = None
        if self.staff_names:
            names = sorted({n.strip() for n in self.staff_names if n.strip()}, key=len, reverse=True)
            self._staff_re = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b", re.IGNORECASE)
        self._analyzer = self._anonymizer = None
        if self.use_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine  # type: ignore
                from presidio_anonymizer import AnonymizerEngine  # type: ignore
                self._analyzer = AnalyzerEngine()
                self._anonymizer = AnonymizerEngine()
            except Exception:
                self._analyzer = self._anonymizer = None

    @property
    def backend(self) -> str:
        return "presidio+patterns" if self._analyzer else "patterns"

    def _presidio(self, text: str) -> str:
        from presidio_anonymizer.entities import OperatorConfig  # type: ignore
        entities = [k for k, v in PRESIDIO_TAGS.items() if v]
        results = self._analyzer.analyze(text=text, language="en", entities=entities)
        # Never re-mask our own tags.
        results = [r for r in results if "<" not in text[r.start:r.end]]
        operators = {k: OperatorConfig("replace", {"new_value": v}) for k, v in PRESIDIO_TAGS.items() if v}
        return self._anonymizer.anonymize(text=text, analyzer_results=results, operators=operators).text

    def redact(self, text: str, language: str = "en") -> str:
        out = text
        # Staff first, so employee names become <STAFF> rather than <PERSON>.
        if self._staff_re:
            out = self._staff_re.sub("<STAFF>", out)
        for tag, pattern in PATTERNS:
            out = re.sub(pattern, tag, out)
        out = NAME_INTRO.sub(lambda m: f"{m.group(1)} <PERSON>", out)
        if self._analyzer and language == "en":
            out = self._presidio(out)
        return out
