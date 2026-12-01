"""Rank local sections with sparse cosine similarity; answer only with source text."""
from dataclasses import dataclass
import json
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.pipeline import FeatureUnion

from .paths import DOCUMENTS, SETTINGS

NO_ANSWER = "I could not find that information in the provided documents."
COMMON = set(ENGLISH_STOP_WORDS) | set("hi hey help please thanks want need tell know like just do does don im did yesterday really possible".split())
# Shared vocabulary for common customer terms. Original document text is kept for display.
ALIASES = {
    "package": "parcel", "box": "parcel", "shipment": "parcel",
    "sticker": "label", "postage": "shipping", "courier": "carrier",
    "forgotten": "forgot", "login": "signin", "sign-in": "signin",
    "credit card": "card", "cards": "card", "paid": "payment", "pay": "payment",
    "money back": "refund", "send back": "return", "sending back": "return",
    "shipped": "dispatch", "dispatched": "dispatch",
    "follow": "tracking", "track": "tracking", "scans": "scan",
    "screen is white": "blank screen", "white screen": "blank screen",
    "frozen": "freeze", "froze": "freeze", "freezes": "freeze",
    "shut": "close", "delete": "close", "staff": "team", "paperwork": "proof",
    "hours": "hour", "days": "day", "charges": "charge", "entries": "charge",
    "formats": "format", "attach": "attachment", "photo": "image",
    "guarantee": "warranty", "measurements": "dimensions", "colour": "color",
    "how long": "duration", "how fast": "duration", "time": "duration",
    "deadline": "window", "credited": "refund", "refunded": "refund",
    "too old": "expired", "expires": "expired", "expire": "expired",
    "packed": "packing", "correct": "change", "edit": "change",
    "take": "accept", "accepts": "accept", "accepted": "accept",
    "how many days": "day", "signin": "signin",
}
WORDS = re.compile(r"[a-z0-9]+")
ALIAS_PATTERN = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(ALIASES, key=len, reverse=True))) + r")\b")


def search_text(text):
    text = ALIAS_PATTERN.sub(lambda m: ALIASES[m.group()], text.lower())
    return " ".join(w for w in WORDS.findall(text) if w not in COMMON)


@dataclass(frozen=True)
class Section:
    document: str
    heading: str
    section_id: str
    text: str


def chunk_document(path):
    """Markdown ##/### sections; plain text without headings becomes one section."""
    content = path.read_text(encoding="utf-8-sig")
    heading, body, sections = "Overview", [], []
    for line in [*content.splitlines(), "## End"]:
        match = re.match(r"^#{1,3}\s+(.+?)\s*$", line)
        if match:
            paragraph = "\n".join(body).strip()
            if paragraph:
                sections.append(Section(path.name, heading, f"{path.name}#{len(sections)+1}", paragraph))
            heading, body = match[1], []
        else:
            body.append(line)
    return sections


def document_signature(directory=DOCUMENTS):
    paths = sorted(p for p in directory.glob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"})
    signature = []
    for path in paths:
        stat = path.stat()
        signature.append((path.name, stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


def load_sections(directory=DOCUMENTS):
    sections, warnings = [], []
    for name, _, _ in document_signature(directory):
        try:
            parts = chunk_document(directory / name)
            if not parts:
                warnings.append(f"{name} has no section text.")
            sections.extend(parts)
        except (OSError, UnicodeError) as exc:
            warnings.append(f"Could not read {name}: {exc}")
    return sections, warnings


class DocumentIndex:
    def __init__(self, sections, features="combined"):
        if not sections:
            raise ValueError("Add a non-empty .md or .txt support document and rebuild the index.")
        self.sections = sections
        self.terms = []
        corpus = []
        for section in sections:
            title = search_text(section.document.rsplit(".", 1)[0].replace("_", " "))
            heading, body = search_text(section.heading), search_text(section.text)
            corpus.append(f"{title} {heading} {heading} {body}")
            self.terms.append(set(corpus[-1].split()))
        word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
        self.vectorizer = (FeatureUnion([("word", word), ("char", char)], transformer_weights={"word": 1, "char": 0.8})
                           if features == "combined" else word)
        self.matrix = normalize(self.vectorizer.fit_transform(corpus))

    def rank(self, question):
        if not question.strip():
            raise ValueError("Enter a support question.")
        cleaned = search_text(question)
        query = normalize(self.vectorizer.transform([cleaned]))
        # Both operands have unit L2 norm, so their dot product is cosine similarity.
        scores = (self.matrix @ query.T).toarray().ravel()
        words = set(cleaned.split())
        hits = []
        for i in np.argsort(-scores, kind="stable")[:3]:
            coverage = len(words & self.terms[i]) / max(1, len(words))
            hits.append({"section": self.sections[i], "similarity": float(scores[i]), "coverage": coverage})
        return hits


def supported(question, hit, settings):
    if hit["similarity"] < settings["similarity"] or hit["coverage"] < settings["coverage"]:
        return False
    # A price or percentage question needs a price or percentage in the passage.
    passage = hit["section"].text.lower()
    text = question.lower()
    if re.search(r"\b(how many|how often|how long|how fast|processing time)\b", text):
        if not re.search(r"\d|\b(one|two|three|four|five|once|twice|unlimited)\b", passage):
            return False
    if re.search(r"\b(interest|discount|currency|balance|postcode|limit)\b", text):
        requested = set(re.findall(r"\b(interest|discount|currency|balance|postcode|limit)\b", text))
        if not requested.issubset(set(WORDS.findall(passage))):
            return False
    # Static policies cannot look up a person's unique transaction or identifier.
    if re.search(r"\b(give me|tell me|what is|what's) (my |the )?(exact |current )?(tracking number|balance|refund reference)\b", text):
        return False
    if re.search(r"\b(price|cost|fee|surcharge|how much|percentage|percent)\b", question.lower()):
        return bool(re.search(r"[$£€%]|\b(free|prepaid|costs?|fee|percent|dollars?|pounds?)\b", passage))
    return True


def read_settings(path=SETTINGS):
    return json.loads(path.read_text(encoding="utf-8"))
