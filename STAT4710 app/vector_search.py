import os
import re
from difflib import get_close_matches
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

NOISE_PHRASES = [
    r"\bi am\b",
    r"\bi'm\b",
    r"\bwhich companies fit best\b",
    r"\bwhat companies\b",
    r"\bwhich company\b",
    r"\bwant to improve\b",
    r"\bimprove my\b",
    r"\blooking for\b",
    r"\bcan i choose\b",
]
NOISE_WORDS = {
    "i", "am", "a", "an", "the", "to", "for", "of", "in", "on", "and", "or",
    "my", "me", "is", "are", "want", "improve", "which", "what", "who",
    "company", "companies", "fit", "best", "good", "at", "with", "student",
    "internship", "intern", "role", "roles", "position", "positions",
    "posting", "postings", "job", "jobs", "looking", "please", "help",
}

TERM_EXPANSIONS = {
    "ml": ["machine learning", "predictive modeling", "model", "ai"],
    "js": ["javascript", "typescript", "node.js", "web", "frontend", "dashboard"],
    "ai": ["artificial intelligence", "machine learning", "llm", "rag", "agent"],
    "dl": ["deep learning", "neural network", "machine learning"],
    "nlp": ["natural language processing", "text", "llm", "rag"],
    "cv": ["computer vision", "image", "deep learning"],
    "stats": ["statistics", "statistical", "data analysis", "modeling"],
    "stat": ["statistics", "statistical", "data analysis"],
    "da": ["data analytics", "data analysis", "analytics"],
    "rm": ["risk management", "risk", "actuarial"],
    "bi": ["business intelligence", "power bi", "tableau", "dashboard", "reporting"],
    "db": ["database", "sql", "query", "data"],
    "viz": ["visualization", "visualisation", "dashboard", "chart", "power bi", "tableau"],
    "ts": ["time series", "forecasting", "prophet", "arima"],
}

CANONICAL_VOCAB = [
    "python", "javascript", "typescript", "excel", "vba", "sql", "prophet",
    "tableau", "powerbi", "statistics", "statistical", "actuarial", "analytics",
    "machine", "learning", "modeling", "modelling", "forecasting", "valuation",
    "pricing", "reserving", "risk", "management", "visualization", "visualisation",
    "database", "agent", "developer", "engineering", "automation", "dashboard",
    "reporting", "insurance", "financial", "quantitative", "portfolio",
    "consulting", "regression",
]


class InternshipSearchEngine:
    def __init__(self, data_path="database.csv"):
        self.df = pd.read_csv(data_path).fillna("")
        self.df["combined_text"] = self.df.apply(
            lambda r: (
                f"Major: {r['major']}. Role: {r['job title']} at {r['company']}. "
                f"Description: {r['job description']} {r['job duties']}. "
                f"Preparation: {r['pre-internship preparation']}. "
                f"Technical skills: {r['technical skills']}. Tools: {r['tools and software']}. "
                f"Soft skills: {r['soft skills']}. Courses: {r['courses mentioned']}. "
                f"Learned: {r['what have I learned']}. Advice: {r['advice for future interns']}."
            ),
            axis=1,
        )

        self.word_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=6000,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=8000,
        )
        self.word_matrix = self.word_vectorizer.fit_transform(self.df["combined_text"])
        self.char_matrix = self.char_vectorizer.fit_transform(self.df["combined_text"])

        # Known corpus terms skip typo correction; unknown typos match domain terms only
        self.known_vocab = set(CANONICAL_VOCAB)
        for w in self.word_vectorizer.vocabulary_.keys():
            if " " not in w and len(w) >= 4 and w.isalpha():
                self.known_vocab.add(w)
        self.typo_targets = sorted(set(CANONICAL_VOCAB))

        self.dense_backend = "none"
        self.dense_matrix = None
        self.local_st_model = None
        self.svd_model = None
        self._init_local_dense_embeddings()

    def _init_local_dense_embeddings(self):
        texts = self.df["combined_text"].tolist()

        if SentenceTransformer is not None:
            try:
                local_name = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
                self.local_st_model = SentenceTransformer(local_name)
                vecs = self.local_st_model.encode(texts, normalize_embeddings=True)
                self.dense_matrix = np.array(vecs, dtype=np.float32)
                self.dense_backend = f"st:{local_name}"
                return
            except Exception:
                self.local_st_model = None
                self.dense_matrix = None

        n_features = self.word_matrix.shape[1]
        n_samples = self.word_matrix.shape[0]
        n_components = max(2, min(64, n_features - 1, n_samples - 1))
        if n_components >= 2:
            self.svd_model = TruncatedSVD(n_components=n_components, random_state=42)
            dense_vecs = self.svd_model.fit_transform(self.word_matrix)
            norms = np.linalg.norm(dense_vecs, axis=1, keepdims=True)
            self.dense_matrix = dense_vecs / np.maximum(norms, 1e-12)
            self.dense_backend = f"local-svd-{n_components}d"

    def _correct_typo(self, token: str) -> str | None:
        t = (token or "").strip().lower()
        if len(t) < 4 or not t.isalpha() or t in self.known_vocab:
            return None
        matches = get_close_matches(t, self.typo_targets, n=1, cutoff=0.80)
        return matches[0] if matches else None

    @staticmethod
    def _expand_term_variants(term: str) -> list[str]:
        t = (term or "").strip().lower()
        if not t:
            return []
        variants = [t]
        for exp in TERM_EXPANSIONS.get(t, []):
            if exp not in variants:
                variants.append(exp)
        return variants

    def _extract_focus_terms(self, query_str: str) -> list[str]:
        cleaned = (query_str or "").lower()
        for pat in NOISE_PHRASES:
            cleaned = re.sub(pat, " ", cleaned)
        tokens = re.findall(r"[a-z0-9+#.-]{2,}|(?<![a-z0-9_])[a-z](?![a-z0-9_])", cleaned)
        focus = []
        for tok in tokens:
            t = tok.strip(".,?!")
            if not t or t in NOISE_WORDS:
                continue
            candidates = [t]
            fixed = self._correct_typo(t)
            if fixed and fixed not in candidates:
                candidates.append(fixed)
            for cand in candidates:
                for variant in self._expand_term_variants(cand):
                    if variant not in focus:
                        focus.append(variant)
        return focus

    def _build_effective_query(self, query_str: str, extra_terms: list[str] | None = None) -> str:
        focus_terms = self._extract_focus_terms(query_str)
        for ext in extra_terms or []:
            ext_clean = (ext or "").strip().lower()
            cands = [ext_clean]
            fixed = self._correct_typo(ext_clean)
            if fixed and fixed not in cands:
                cands.append(fixed)
            for cand in cands:
                for variant in self._expand_term_variants(cand):
                    if variant not in focus_terms:
                        focus_terms.append(variant)
        base = (query_str or "").strip()
        if not focus_terms:
            return base
        return f"{base} {' '.join(focus_terms)}".strip()

    def _encode_query_dense(self, query_str: str):
        if self.dense_matrix is None or not query_str:
            return None
        if self.local_st_model is not None:
            try:
                q_vec = self.local_st_model.encode([query_str], normalize_embeddings=True)[0]
                return np.array(q_vec, dtype=np.float32)
            except Exception:
                return None

        if self.svd_model is not None:
            q_sparse = self.word_vectorizer.transform([query_str])
            q_vec = self.svd_model.transform(q_sparse)[0]
            norm = float(np.linalg.norm(q_vec))
            if norm > 1e-12:
                return q_vec / norm
        return None

    @staticmethod
    def _single_variant_in_text(variant: str, text: str) -> bool:
        v = (variant or "").strip().lower()
        hay = str(text or "").lower()
        if not v or not hay:
            return False
        if len(v) <= 2 and v.isalpha():
            return bool(re.search(rf"(?<![a-z0-9_]){re.escape(v)}(?![a-z0-9_])", hay))
        return v in hay

    def _term_in_text(self, term: str, text: str) -> bool:
        t = (term or "").strip().lower()
        cands = [t]
        fixed = self._correct_typo(t)
        if fixed and fixed not in cands:
            cands.append(fixed)
        for cand in cands:
            for variant in self._expand_term_variants(cand):
                if self._single_variant_in_text(variant, text):
                    return True
        return False

    @staticmethod
    def _truncate_words(text: str, max_len: int) -> str:
        s = str(text or "").strip()
        if len(s) <= max_len:
            return s
        cut = s[:max_len].rsplit(" ", 1)[0].rstrip(",;:|/- ")
        return (cut if cut else s[:max_len]) + "..."

    @staticmethod
    def _clean_advice(row: dict) -> str:
        raw = str(row.get("advice for future interns", "")).strip()
        if raw and raw.lower() not in {"nan", "none", "na", "n/a", "nil"}:
            return raw
        learned = str(row.get("what have I learned", "")).strip()
        if learned:
            return f"Key reflection from intern: {learned}"
        return "Prepare relevant foundational courses early, clarify project expectations with your team, and document your workflow."

    @staticmethod
    def _sanitize_record(row: dict) -> dict:
        cleaned = dict(row)
        cleaned.pop("ID", None)
        cleaned.pop("combined_text", None)
        if not str(cleaned.get("company", "")).strip():
            cleaned["company"] = "Host Organization (Unspecified)"
        elif str(cleaned.get("company", "")).strip().lower().startswith("d actuarial science"):
            cleaned["company"] = "Department of Statistics and Actuarial Science, HKU"
        if not str(cleaned.get("job title", "")).strip():
            cleaned["job title"] = "Internship Role"
        if not str(cleaned.get("major", "")).strip():
            cleaned["major"] = "Unspecified Major"
        cleaned["advice_clean"] = InternshipSearchEngine._clean_advice(cleaned)
        return cleaned

    def _compute_hybrid_similarity(self, effective_query: str) -> tuple[np.ndarray, bool, np.ndarray, np.ndarray]:
        w_vec = self.word_vectorizer.transform([effective_query])
        c_vec = self.char_vectorizer.transform([effective_query])
        w_sim = cosine_similarity(w_vec, self.word_matrix).flatten()
        c_sim = cosine_similarity(c_vec, self.char_matrix).flatten()
        lexical_sim = 0.70 * w_sim + 0.30 * c_sim

        q_dense = self._encode_query_dense(effective_query)
        if q_dense is not None and self.dense_matrix is not None:
            dense_sim = np.clip(np.dot(self.dense_matrix, q_dense), 0.0, 1.0)
            return 0.50 * dense_sim + 0.50 * lexical_sim, True, w_sim, c_sim

        return lexical_sim, False, w_sim, c_sim

    def search_nlp(self, query: str, major: str = "", tech_skill: str = "", top_k: int = 6, candidate_limit: int = 12):
        """Typo-tolerant, abbreviation-expanded hybrid retrieval with strict filters."""
        query_str = (query or "").strip()
        major_str = (major or "").strip()
        skill_terms = [t.strip().lower() for t in re.split(r"[,;/]+", tech_skill or "") if t.strip()]
        limit = min(top_k, candidate_limit)

        # Delegate filter-only and empty requests directly to structured_filter
        if not query_str:
            return self.structured_filter(major=major_str, tech_skill=tech_skill, top_k=limit)

        effective_query = self._build_effective_query(query_str, extra_terms=skill_terms)
        focus_terms = self._extract_focus_terms(query_str)

        sim_scores, used_dense, w_sim, c_sim = self._compute_hybrid_similarity(effective_query)
        max_sim = float(sim_scores.max()) if len(sim_scores) > 0 and sim_scores.max() > 0 else 0.0

        scored_items = []
        for idx, row in self.df.iterrows():
            major_ok = True if not major_str else self._term_in_text(major_str, row.get("major", ""))
            if not major_ok:
                continue

            skill_blob = (
                f"{row.get('technical skills', '')} {row.get('tools and software', '')} "
                f"{row.get('job description', '')} {row.get('job duties', '')}"
            )
            matched_skills = [t for t in skill_terms if self._term_in_text(t, skill_blob)]
            if skill_terms and not matched_skills:
                continue

            doc_blob = str(row.get("combined_text", ""))
            hit_focus = [t for t in focus_terms if self._term_in_text(t, doc_blob)]
            focus_ratio = (len(hit_focus) / len(focus_terms)) if focus_terms else 0.0

            raw_sim = float(sim_scores[idx])
            rel_sim = (raw_sim / max_sim) if max_sim > 0 else 0.0

            # Reject OOV / off-topic queries that lack lexical or strong semantic signal
            if not major_str and not skill_terms:
                if raw_sim < 0.05:
                    continue
                if self.local_st_model is None and w_sim[idx] < 0.02 and not hit_focus and c_sim[idx] < 0.28:
                    continue

            score = 55.0 * rel_sim + 18.0 * focus_ratio
            if major_str:
                score += 15.0
            if skill_terms:
                score += 18.0 * (len(matched_skills) / len(skill_terms))

            if score > 0 and str(row.get("advice for future interns", "")).strip():
                score = min(99.0, score + 1.5)

            if score <= 0:
                continue

            scored_items.append((score, idx, matched_skills, hit_focus))

        scored_items.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, idx, matched_skills, hit_focus in scored_items[:limit]:
            row_dict = self._sanitize_record(self.df.iloc[idx].to_dict())
            row_dict["match_score"] = round(min(99.0, max(1.0, score)), 1)
            row_dict["rationale"] = self._generate_rationale(
                query=query_str,
                major=major_str,
                matched_skills=matched_skills,
                hit_focus=hit_focus,
                row=row_dict,
                used_dense=used_dense,
            )
            results.append(row_dict)

        return results

    def structured_filter(self, major: str = "", tech_skill: str = "", top_k: int = 6):
        """Strict structured filtering with typo correction & abbreviation expansion."""
        major_str = (major or "").strip()
        skill_terms = [t.strip().lower() for t in re.split(r"[,;/]+", tech_skill or "") if t.strip()]

        scored_items = []
        for idx, row in self.df.iterrows():
            major_match = bool(major_str and self._term_in_text(major_str, row.get("major", "")))
            if major_str and not major_match:
                continue

            skill_blob = (
                f"{row.get('technical skills', '')} {row.get('tools and software', '')} "
                f"{row.get('job description', '')} {row.get('job duties', '')}"
            )
            matched_skills = [t for t in skill_terms if self._term_in_text(t, skill_blob)]
            if skill_terms and not matched_skills:
                continue

            if major_str and skill_terms:
                score = 72.0 + 24.0 * (len(matched_skills) / len(skill_terms))
            elif major_str:
                score = 84.0
            elif skill_terms:
                score = 68.0 + 22.0 * (len(matched_skills) / len(skill_terms))
            else:
                score = 60.0

            scored_items.append((score, idx, matched_skills))

        scored_items.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, idx, matched_skills in scored_items[:top_k]:
            row_dict = self._sanitize_record(self.df.iloc[idx].to_dict())
            row_dict["match_score"] = round(min(99.0, score), 1)
            m_flag = "Matched" if major_str else "Any"
            s_flag = ", ".join(matched_skills) if matched_skills else "Any"
            row_dict["rationale"] = f"Filtered match — Major: {m_flag}; Skill/Tool: {s_flag}."
            results.append(row_dict)

        return results

    def _generate_rationale(
        self,
        query: str,
        major: str,
        matched_skills: list[str],
        hit_focus: list[str],
        row: dict,
        used_dense: bool = False,
    ) -> str:
        skills = self._truncate_words(row.get("technical skills", ""), 105)
        courses = self._truncate_words(row.get("courses mentioned", ""), 75)
        company = row.get("company", "Host Organization")
        title = row.get("job title", "Internship Role")

        reasons = []
        if major:
            reasons.append(f"major includes {major}")
        if matched_skills:
            reasons.append(f"skills/expanded terms match {', '.join(matched_skills)}")
        if hit_focus:
            reasons.append(f"key/expanded/typo-matched terms hit: {', '.join(hit_focus[:5])}")
        elif query:
            reasons.append("dense + lexical hybrid match" if used_dense else "lexical match to query")

        prefix = f"Relevant {title} at {company}"
        if reasons:
            prefix += f" ({'; '.join(reasons)})"
        if skills:
            prefix += f" — Technical skills: {skills}"
        if courses and courses.lower() != "nan":
            prefix += f" | Courses: {courses}"
        return prefix + "."