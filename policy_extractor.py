"""
policy_extractor.py

Extract basic structured fields (title, effective_date, definitions, rules, entities)
from free-text policy documents. Supports TXT and PDF (pdfplumber).
"""

import re
from typing import Dict
import spacy

# Load spaCy model. Ensure en_core_web_sm is installed in your venv:
# python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

def load_text_from_file(path: str) -> str:
    """
    Load text from a .txt or .pdf file.
    """
    path = str(path)
    if path.lower().endswith(".pdf"):
        try:
            import pdfplumber
        except Exception as e:
            raise RuntimeError("pdfplumber is required to read PDFs. Install via pip.") from e
        text_parts = []
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                text_parts.append(p.extract_text() or "")
        return "\n\n".join(text_parts)
    else:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

def _first_match(regex, text):
    m = re.search(regex, text, re.I|re.M)
    return m.group(1).strip() if m else ""

def extract_policy(text: str) -> Dict:
    """
    Returns a dict:
    {
      "title": str,
      "effective_date": str,
      "definitions": str,
      "rules": [str],
      "entities": {NER_LABEL: [str]}
    }
    """
    out = {"title": "", "effective_date": "", "definitions": "", "rules": [], "entities": {}}
    if not text:
        return out

    # Title heuristics
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        for ln in lines[:6]:
            if re.search(r'policy|terms|agreement|privacy|cancellation|membership', ln, re.I):
                out["title"] = ln
                break
        else:
            out["title"] = lines[0]

    # Effective date
    d = _first_match(r'(?:Effective Date|Effective|Date of Issue)[:\-\s]*([A-Za-z0-9,\s]+)', text)
    out["effective_date"] = d

    # Definitions block
    defs = re.search(r'(Definitions[:\s\n]+)(.*?)(?:\n\n|\Z)', text, re.I|re.S)
    if defs:
        out["definitions"] = defs.group(2).strip()
    else:
        m = re.search(r'Definitions\s*(?:\n|-)+\s*(.*?)(?:\n\n|(?:ELIGIBILITY|SCOPE|RULES|PROVISIONS)\s*)', text, re.I|re.S)
        if m:
            out["definitions"] = m.group(1).strip()

    # Sentence-based rule extraction with keywords
    doc = nlp(text[:160000])
    candidates = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]
    keywords = ['eligible', 'eligibility', 'must', 'shall', 'may not', 'prohibited', 'not permitted',
                'penalty', 'suspend', 'disqualify', 'deny', 'allow', 'restriction', 'cancel', 'refund']
    rules = []
    for s in candidates:
        if any(k in s.lower() for k in keywords):
            rules.append(" ".join(s.split()))
    # dedupe preserving order
    seen = set()
    filtered = []
    for r in rules:
        if r not in seen:
            seen.add(r)
            filtered.append(r)
    out["rules"] = filtered

    # Named entities using spaCy
    ents = {}
    for ent in doc.ents:
        ents.setdefault(ent.label_, set()).add(ent.text)
    out["entities"] = {k: sorted(v) for k, v in ents.items()}

    return out

# quick test via CLI
if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 2:
        print("Usage: python policy_extractor.py [policy.txt|policy.pdf]")
        sys.exit(1)
    text = load_text_from_file(sys.argv[1])
    out = extract_policy(text)
    print(json.dumps(out, indent=2))
