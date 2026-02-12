"""
matcher.py

Provides:
- heuristic matching (rules-based) with small scoring
- semantic matching using TF-IDF cosine similarity
- utilities to compare heuristic vs semantic scores and compute RMSE
"""

import re
from typing import Dict, List, Tuple
import math

# For TF-IDF semantic matching
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Scoring weights for heuristic matcher
AGE_SCORE = 1.5
OCCUPATION_SCORE = 1.0
KEYWORD_SCORE = 0.8

def _find_numbers(text: str) -> List[int]:
    return [int(n) for n in re.findall(r'\b(\d{1,3})\b', text)]

def _in_range(age: int, a: int, b: int) -> bool:
    return a <= age <= b

def matches_profile_single_rule(rule_text: str, profile: Dict) -> Tuple[bool, float, List[str]]:
    """
    Heuristic rule matching:
    Returns (matched_bool, score, reasons_list)
    """
    matched = False
    score = 0.0
    reasons = []
    rt = rule_text.lower()

    # Age checks
    nums = _find_numbers(rt)
    if nums:
        # range detection 18-25
        rng = re.search(r'(\b(\d{1,3})\s*-\s*(\d{1,3})\b)', rt)
        if rng:
            a = int(rng.group(2)); b = int(rng.group(3))
            if _in_range(profile.get("age", -1), a, b):
                matched = True
                score += AGE_SCORE
                reasons.append(f"age_in_{a}_{b}")
        # under/over detection
        if 'under' in rt:
            for n in nums:
                if profile.get("age", -1) < n:
                    matched = True
                    score += AGE_SCORE
                    reasons.append(f"age_under_{n}")
        if 'over' in rt or 'above' in rt:
            for n in nums:
                if profile.get("age", -1) > n:
                    matched = True
                    score += AGE_SCORE
                    reasons.append(f"age_over_{n}")

    # Occupation checks — token match
    occ = profile.get("occupation","").lower()
    if occ:
        occ_tokens = [t for t in re.findall(r'\w+', occ)]
        for t in occ_tokens:
            if t and t in rt:
                matched = True
                score += OCCUPATION_SCORE
                reasons.append(f"occupation_{t}")

    # Keyword-based
    common_keywords = ['student','teacher','employee','contractor','resident','citizen','applicant','vendor','member','senior','child']
    for kw in common_keywords:
        if kw in rt and kw in occ:
            matched = True
            score += KEYWORD_SCORE
            reasons.append(f"keyword_{kw}")

    # Exact name match
    name = profile.get("name","").lower()
    if name and name in rt:
        matched = True
        score += 1.0
        reasons.append("name_exact")

    return matched, score, reasons

def match_profile_against_policy(policy: Dict, profile: Dict) -> Dict:
    """
    Heuristic matching across all rules.
    Returns {matches: [ {rule, matched, score, reasons} ], total_score}
    """
    results = []
    total = 0.0
    for r in policy.get("rules", []):
        m, s, reasons = matches_profile_single_rule(r, profile)
        results.append({"rule": r, "matched": m, "score": round(s,3), "reasons": reasons})
        total += s
    return {"matches": results, "total_score": round(total,3)}

# --- Semantic matching using TF-IDF ---
def semantic_match_profile(policy: Dict, profile: Dict, top_k: int = 3) -> Dict:
    """
    Compute TF-IDF cosine similarity between profile text and each rule sentence.
    Returns a dict with semantic scores for each rule (0..1).
    """
    rules = policy.get("rules", [])
    if not rules:
        return {"semantic": []}
    # create simple profile text (occupation + age + location + name)
    prof_text = " ".join([
        str(profile.get("occupation","")),
        str(profile.get("name","")),
        "age"+str(profile.get("age","")) if profile.get("age") is not None else "",
        str(profile.get("location",""))
    ])
    texts = rules + [prof_text]
    vec = TfidfVectorizer().fit_transform(texts)
    # last vector is profile
    sim = cosine_similarity(vec[-1], vec[:-1]).flatten()  # similarity to each rule
    semantic_results = [{"rule": r, "semantic_score": float(round(float(sim[i]),4))} for i, r in enumerate(rules)]
    # sort top_k
    top = sorted(semantic_results, key=lambda x: x["semantic_score"], reverse=True)[:top_k]
    return {"semantic": semantic_results, "top_k": top}

# --- RMSE utility comparing two score lists ---
def rmse(list_a: List[float], list_b: List[float]) -> float:
    if not list_a or not list_b or len(list_a) != len(list_b):
        return float("nan")
    s = 0.0
    n = len(list_a)
    for a, b in zip(list_a, list_b):
        s += (a - b)**2
    return float((s / n) ** 0.5)

# Combine heuristics & semantic into one result for analysis
def combined_match(policy: Dict, profile: Dict, semantic_threshold: float = 0.15) -> Dict:
    """
    Returns combined structure with:
    - heuristic matches (score)
    - semantic matches (score)
    - binary semantic match if semantic_score >= threshold
    """
    heur = match_profile_against_policy(policy, profile)
    sem = semantic_match_profile(policy, profile)
    combined = []
    for h, s in zip(heur["matches"], sem.get("semantic", [])):
        combined.append({
            "rule": h["rule"],
            "heuristic_score": h["score"],
            "heuristic_matched": h["matched"],
            "semantic_score": s["semantic_score"],
            "semantic_matched": s["semantic_score"] >= semantic_threshold,
            "reasons": h["reasons"]
        })
    total_heur = heur["total_score"]
    return {"combined": combined, "total_heuristic_score": total_heur}
