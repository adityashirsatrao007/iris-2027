"""Build a one-page, ATS-safe resume PDF with clickable links.

Differences from the older generators in this repo:
  * WinAnsiEncoding + cp1252, so en dashes and bullets no longer degrade to "?".
  * Real /Annots link annotations, so every URL is clickable in a reader.
  * Visible URLs as well, because ATS parsing strips annotations.
  * Fails loudly instead of overflowing onto a second page.
"""

from pathlib import Path

OUT = Path("Aditya_Shirsatrao_Resume.pdf")
PAGE_W, PAGE_H = 612, 792
LEFT, RIGHT = 40, 572
TOP = 754

# Helvetica / Helvetica-Bold widths per 1000 units for ASCII 32..126.
W_REG = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556,
    278, 278, 584, 584, 584, 556, 1015,
    667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667,
    778, 722, 667, 611, 722, 667, 944, 667, 667, 611,
    278, 278, 278, 469, 556, 333,
    556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556,
    556, 333, 500, 278, 556, 500, 722, 500, 500, 500,
    334, 260, 334, 584,
]
W_BOLD = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556,
    333, 333, 584, 584, 584, 611, 975,
    722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667,
    778, 722, 667, 611, 722, 667, 944, 667, 667, 611,
    333, 278, 333, 584, 556, 333,
    556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611,
    611, 389, 556, 333, 611, 556, 778, 556, 556, 500,
    389, 280, 389, 584,
]
EXTRA_REG = {"\u00b7": 278, "\u2013": 556, "\u2014": 1000, "\u2019": 222, "\u2022": 350}
EXTRA_BOLD = {"\u00b7": 278, "\u2013": 556, "\u2014": 1000, "\u2019": 238, "\u2022": 350}


def width(text, size, bold=False):
    table, extra = (W_BOLD, EXTRA_BOLD) if bold else (W_REG, EXTRA_REG)
    total = 0.0
    for ch in text:
        code = ord(ch)
        if 32 <= code <= 126:
            total += table[code - 32]
        else:
            total += extra.get(ch, 556)
    return total * size / 1000.0


def wrap(text, size, max_width, bold=False):
    words, lines, current = text.split(), [], ""
    for word in words:
        attempt = word if not current else current + " " + word
        if width(attempt, size, bold) <= max_width:
            current = attempt
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def esc(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class Page:
    def __init__(self):
        self.ops = ["BT"]
        self.links = []
        self.y = TOP

    def text(self, x, y, text, size=8.2, bold=False, gray=0.12):
        font = "F2" if bold else "F1"
        self.ops.append(
            f"/{font} {size} Tf {gray} {gray} {gray} rg 1 0 0 1 {x:.2f} {y:.2f} Tm ({esc(text)}) Tj"
        )
        return width(text, size, bold)

    def link(self, x, y, text, url, size=8.2, bold=False, gray=0.12):
        w = self.text(x, y, text, size, bold, gray)
        self.links.append((x, y - 2.2, x + w, y + size - 1.2, url))
        return w

    def rule(self, y, gray=0.80):
        self.ops.append(f"{gray} {gray} {gray} RG 0.7 w {LEFT} {y:.2f} m {RIGHT} {y:.2f} l S")


p = Page()

# ---------------------------------------------------------------- header
name = "ADITYA VISHAL SHIRSATRAO"
name_size = 20
p.y -= name_size
p.text(LEFT, p.y, name, name_size, bold=True, gray=0.10)

def contact_line(parts, size=8.2):
    x = LEFT
    for chunk, url in parts:
        x += p.link(x, p.y, chunk, url, size, gray=0.25) if url else p.text(x, p.y, chunk, size, gray=0.25)


p.y -= 12
contact_line([
    ("adityashirsatrao007@gmail.com", "mailto:adityashirsatrao007@gmail.com"),
    ("   \u00b7   ", None),
    ("+91 80800 35087", "tel:+918080035087"),
    ("   \u00b7   ", None),
    ("Solapur, Maharashtra, India", None),
])
p.y -= 10.4
contact_line([
    ("github.com/adityashirsatrao007", "https://github.com/adityashirsatrao007"),
    ("   \u00b7   ", None),
    ("linkedin.com/in/adityashirsatrao", "https://www.linkedin.com/in/adityashirsatrao"),
    ("   \u00b7   ", None),
    ("adityashirsatrao007.github.io", "https://adityashirsatrao007.github.io/"),
    ("   \u00b7   ", None),
    ("leetcode.com/u/adityashirsatrao007", "https://leetcode.com/u/adityashirsatrao007/"),
])

p.y -= 15
p.text(LEFT, p.y, "AI FULL-STACK ENGINEER  \u2014  MODEL, API, INTERFACE", 10.0, bold=True, gray=0.16)

# ---------------------------------------------------------------- summary
p.y -= 17
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "SUMMARY", 8.8, bold=True, gray=0.30)

body = ("Final-year B.Tech (AI & Data Science) student, CGPA 8.3, who ships AI products end to end: "
        "PyTorch and Hugging Face models, FastAPI services, and React interfaces that people actually use. "
        "Two IEEE Xplore publications, 96 merged pull requests across 35 open-source organisations, "
        "and 1st place at Hack to Future 3.0 from 600+ teams. Available Jan\u2013Jun 2027 for a 6-month internship.")
for line in wrap(body, 8.5, RIGHT - LEFT):
    p.y -= 10.4
    p.text(LEFT, p.y, line)

# ---------------------------------------------------------------- education
p.y -= 17
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "EDUCATION", 8.8, bold=True, gray=0.30)
p.y -= 10.6
p.text(LEFT, p.y, "B.Tech, Artificial Intelligence & Data Science", 8.5, bold=True, gray=0.14)
p.text(RIGHT - width("2023 \u2013 2027", 8.5), p.y, "2023 \u2013 2027", 8.5, gray=0.30)
p.y -= 10.2
p.text(LEFT, p.y, "N. K. Orchid College of Engineering & Technology, Solapur (DBATU)", 8.5)
p.text(RIGHT - width("CGPA 8.3 / 10", 8.5, True), p.y, "CGPA 8.3 / 10", 8.5, bold=True, gray=0.14)

# ---------------------------------------------------------------- skills
p.y -= 17
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "TECHNICAL SKILLS", 8.8, bold=True, gray=0.30)

skills = [
    ("Modelling", "PyTorch, TensorFlow, scikit-learn, Hugging Face Transformers (BERT, DistilBERT, Wav2Vec2), OpenCV"),
    ("Evaluation", "Recall@k, nDCG@k, MRR, token-F1, WER/CER, precision/recall, error analysis, reproducible benchmarks"),
    ("Backend & data", "FastAPI, PostgreSQL, Redis, Celery, Chroma, Pandas, SQL, Airflow, Kafka, dbt, DuckDB"),
    ("Delivery", "Docker, GitHub Actions CI, Linux, Git, React, Next.js, Tailwind CSS"),
]
for label, value in skills:
    p.y -= 10.2
    w = p.text(LEFT, p.y, label + ": ", 8.5, bold=True, gray=0.14)
    p.text(LEFT + w, p.y, value, 8.5)

# ---------------------------------------------------------------- experience
p.y -= 17
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "EXPERIENCE", 8.8, bold=True, gray=0.30)

p.y -= 10.6
p.text(LEFT, p.y, "Independent AI & Full-Stack Developer  \u2014  freelance and open source", 8.5, bold=True, gray=0.14)
p.text(RIGHT - width("2023 \u2013 Present", 8.5), p.y, "2023 \u2013 Present", 8.5, gray=0.30)

experience_bullets = [
    ("Own the whole path: data preparation, model training, an evaluation harness, a FastAPI service, "
     "a container, and a responsive interface."),
    ("Shipped complete projects with test suites and CI; 96 merged pull requests to 35 external organisations, "
     "including Stanford DSPy and Sarvam AI."),
    ("Turned model work into peer-reviewed output: two papers accepted at IEEE conferences in 2026."),
]
for b in experience_bullets:
    for i, line in enumerate(wrap(b, 8.4, RIGHT - LEFT - 12)):
        p.y -= 9.7
        if i == 0:
            p.text(LEFT + 2, p.y, "\u2022", 8.4, gray=0.30)
        p.text(LEFT + 12, p.y, line, 8.4)

# ---------------------------------------------------------------- projects
p.y -= 17
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "SELECTED PROJECTS", 8.8, bold=True, gray=0.30)
p.text(RIGHT - width("all code: github.com/adityashirsatrao007", 7.8), p.y,
       "all code: github.com/adityashirsatrao007", 7.8, gray=0.32)

projects = [
    ("SentinelX \u2014 real-time threat detection", "DistilBERT, FastAPI, React, Redis, PostgreSQL, Docker",
     None,
     ["Scores phishing, scam and social-engineering messages across email, SMS and voice through a weighted "
      "four-signal risk engine.",
      "1st place, Hack to Future 3.0 (600+ teams); built backend, frontend and architecture."]),
    ("RAG Knowledge Assistant + evaluation harness", "FastAPI, Chroma, BM25, sentence-transformers",
     "https://github.com/adityashirsatrao007/rag-knowledge-assistant",
     ["Hybrid dense + BM25 retrieval with citations over 500+ documents; runs offline with no model downloads.",
      "Labelled-query harness reporting Recall@k, MRR and token-F1, so retrieval changes are measured, not guessed."]),
    ("Indic ASR benchmark", "Python, Sarvam saaras:v3, WER/CER",
     "https://github.com/adityashirsatrao007/sarvam-asr-benchmark",
     ["16 real speech clips across Hindi and English: WER 0.090 and CER 0.037, micro-averaged by language and domain.",
      "55 automated tests; a single command reproduces every reported number."]),
    ("Voice-agent regression gate", "LangGraph, tool calling, GitHub Actions",
     "https://github.com/adityashirsatrao007/voice-agent-regression",
     ["16-scenario gold matrix with 212 tests; CI rejects prompt or model changes that drop below the committed baseline."]),
    ("Nyaya AI \u2014 FIR digitisation", "FastAPI, React, EasyOCR, PostgreSQL, Docker",
     "https://github.com/adityashirsatrao007/fir-digitization-legal-ai",
     ["OCR (English and Hindi) plus IPC section detection to digitise scanned First Information Reports, "
      "with evidence handling and case search."]),
    ("StyleSense \u2014 personalised fashion recommendation", "MobileNet, transfer learning",
     "https://github.com/adityashirsatrao007/StyleSense",
     ["Predicts outfit category and a body-and-skin-tone-aware palette from one image: 96% accuracy, 0.95 weighted F1 "
      "across five classes."]),
]
for title, stack, url, bullets in projects:
    p.y -= 10.8
    if url:
        p.link(LEFT, p.y, title, url, 8.5, bold=True, gray=0.14)
    else:
        p.text(LEFT, p.y, title, 8.5, bold=True, gray=0.14)
    p.text(LEFT + width(title, 8.5, True) + 6, p.y, "| " + stack, 7.9, gray=0.32)
    for b in bullets:
        for line in wrap(b, 8.4, RIGHT - LEFT - 12):
            p.y -= 9.4
            p.text(LEFT + 12, p.y, line, 8.4)

# ---------------------------------------------------------------- open source
p.y -= 16
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "OPEN SOURCE", 8.8, bold=True, gray=0.30)

open_source = [
    ("stanfordnlp/dspy", "raise a clear error when a student predictor has no language model configured (teleprompt)."),
    ("sarvamai/sarvam-ai-cookbook", "fixed CI so validation failures are reported on fork pull requests."),
    ("hiero-ledger/hiero-sdk-python", "added unit tests for crypto_utils; modularised an account-creation example."),
]
for repo, what in open_source:
    p.y -= 10.0
    p.text(LEFT + 2, p.y, "\u2022", 8.4, gray=0.30)
    p.text(LEFT + 12, p.y, repo, 8.4, bold=True, gray=0.14)
    p.text(LEFT + 12 + width(repo, 8.4, True), p.y, "  \u2014  " + what, 8.4)

# ---------------------------------------------------------------- publications
p.y -= 16
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "PUBLICATIONS  \u00b7  IEEE XPLORE", 8.8, bold=True, gray=0.30)

pubs = [
    ("Deep Multilingual Sentiment Analysis using Uncased BERT Representations", "ICCTWC 2026",
     "https://doi.org/10.1109/ICCTWC68241.2026.11583557"),
    ("StyleSense: A Lightweight MobileNet-Based Framework for Real Time Personalized Fashion Recommendation",
     "ICNGWCET 2026", "https://doi.org/10.1109/ICNGWCET70105.2026.11800325"),
]
for title, venue, doi in pubs:
    p.y -= 10.0
    p.text(LEFT + 2, p.y, "\u2022", 8.4, gray=0.30)
    used = p.text(LEFT + 12, p.y, title, 8.4)
    p.text(LEFT + 12 + used, p.y, ", " + venue, 8.4, gray=0.30)
    p.y -= 9.2
    p.text(LEFT + 12, p.y, "DOI: ", 7.9, bold=True, gray=0.32)
    p.link(LEFT + 12 + width("DOI: ", 7.9, True), p.y, doi.replace("https://doi.org/", ""), doi, 7.9, gray=0.25)

# ---------------------------------------------------------------- achievements
p.y -= 11
p.rule(p.y)
p.y -= 11
p.text(LEFT, p.y, "ACHIEVEMENTS", 8.8, bold=True, gray=0.30)
for text in [
    "1st place, Hack to Future 3.0 (600+ teams)  \u00b7  1st runner-up, Orchathon 2026 (800+ teams)",
    "366 problems solved on LeetCode  \u00b7  96 merged pull requests across 35 organisations",
]:
    p.y -= 9.7
    p.text(LEFT + 2, p.y, "\u2022", 8.4, gray=0.30)
    p.text(LEFT + 12, p.y, text, 8.4)

if p.y < 28:
    raise SystemExit(f"overflows one page: bottom at {p.y:.1f}")

p.ops.append("ET")
stream = "\n".join(p.ops).encode("cp1252")

# ---------------------------------------------------------------- assemble PDF
objects = []
objects.append("<< /Type /Catalog /Pages 2 0 R >>")
objects.append("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")

annot_ids = list(range(7, 7 + len(p.links)))
annots = "[" + " ".join(f"{i} 0 R" for i in annot_ids) + "]" if annot_ids else "[]"
objects.append(
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
    "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> "
    f"/Annots {annots} /Contents 6 0 R >>"
)
objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode("cp1252") + stream + b"\nendstream")

for x1, y1, x2, y2, url in p.links:
    objects.append(
        f"<< /Type /Annot /Subtype /Link /Rect [{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}] "
        f"/Border [0 0 0] /A << /S /URI /URI ({esc(url)}) >> >>"
    )

pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
offsets = []
for i, body in enumerate(objects, 1):
    offsets.append(len(pdf))
    if isinstance(body, bytes):
        pdf.extend(f"{i} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    else:
        pdf.extend(f"{i} 0 obj\n{body}\nendobj\n".encode("cp1252"))

xref = len(pdf)
pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
for off in offsets:
    pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
pdf.extend(
    f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
)
OUT.write_bytes(pdf)
print(f"{OUT.resolve()}  ({len(pdf)} bytes, {len(p.links)} links, bottom y={p.y:.1f})")
