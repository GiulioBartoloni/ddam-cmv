import html
import re

PLACEHOLDERS = {"[deleted]", "[removed]"}
QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
FOOTER_LINE = re.compile(r"Hello, users of CMV|This is a footnote from the CMV moderators")
RULE_LINE = re.compile(r"^\s*_{3,}\s*$")
HAS_WORD = re.compile(r"\w")
EDIT_LINE = re.compile(r"(?i)^\W*(edit|update)\b\s*\d*\s*[:\-]")
INLINE_EDIT = re.compile(r"(?i)[(\[]\s*(edit|update)\b[^)\]]*[)\]]")
DELTA_TOKENS = re.compile(r"(?i)!delta|∆|Δ")
CMV_PREFIX = re.compile(r"(?i)^[\[(]?\s*cm[vw]\b\s*[\])]?\s*[:\-]?\s*")
SPACES = re.compile(r"[ \t]+")
WORD = re.compile(r"[A-Za-z0-9']+")


def unescape_twice(text: str) -> str:
    return html.unescape(html.unescape(text))


def clean_title(title: str | None) -> str:
    if title is None:
        return ""
    text = unescape_twice(title).translate(QUOTES).strip()
    return CMV_PREFIX.sub("", text).strip()


def clean_body(body: str | None) -> str:
    if body is None:
        return ""
    text = unescape_twice(body)
    if text.strip() in PLACEHOLDERS:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(QUOTES)
    lines = [without_inline_edits(line) for line in text.split("\n")]
    lines = drop_leading_edit_paragraphs(lines)

    kept = []
    for line in lines:
        if FOOTER_LINE.search(line) or EDIT_LINE.search(line):
            break
        line = DELTA_TOKENS.sub("", line)
        kept.append(SPACES.sub(" ", line).strip())

    while kept and kept[-1] == "":
        kept.pop()
    return "\n".join(kept)


def without_inline_edits(line: str) -> str:
    line = INLINE_EDIT.sub("", line)
    if RULE_LINE.match(line) or not HAS_WORD.search(line):
        return ""
    return line


def drop_leading_edit_paragraphs(lines: list[str]) -> list[str]:
    start = 0
    while True:
        while start < len(lines) and not lines[start].strip():
            start += 1
        if start == len(lines) or not EDIT_LINE.search(lines[start]):
            return lines[start:]
        while start < len(lines) and lines[start].strip():
            start += 1


def clean_post_text(title: str | None, body: str | None) -> str:
    parts = [clean_title(title), clean_body(body)]
    return "\n".join(part for part in parts if part)


def count_words(text: str) -> int:
    return len(WORD.findall(text))
