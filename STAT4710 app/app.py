import os
import re
from flask import Flask, jsonify, render_template, request
from dashboard_service import DashboardService
from vector_search import InternshipSearchEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "database.csv")

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

dashboard_service = DashboardService(DATA_PATH)
search_engine = InternshipSearchEngine(DATA_PATH)


def _extract_course_codes(text: str) -> list[str]:
    if not text:
        return []
    return sorted({c.replace(" ", "") for c in re.findall(r"\b(?:[A-Z]{2,5}\s*)?\d{4}\b", str(text).upper())})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/dashboard/stats", methods=["GET"])
def get_dashboard_stats():
    """REST API endpoint to feed analytics dashboard."""
    try:
        summary = dashboard_service.get_summary_stats()
        charts = dashboard_service.get_chart_data()
        return jsonify({
            "summary": summary,
            "charts": charts,
            "engine_info": {
                "dense_backend": search_engine.dense_backend,
                "llm_enabled": False,
            },
        })
    except Exception as e:
        return jsonify({"error": f"Failed to load dashboard stats: {str(e)}"}), 500


@app.route("/api/recommend", methods=["POST"])
def recommend_internships():
    """REST API endpoint for Dense + Lexical hybrid retrieval and intern advice."""
    try:
        data = request.get_json(silent=True) or {}
        query = (data.get("query") or "").strip()
        major = (data.get("major") or "").strip()
        tech_skill = (data.get("tech_skill") or "").strip()
        mode = data.get("mode", "nlp")
        top_k = max(1, min(6, int(data.get("top_k") or 6)))

        if mode == "filter" and not query:
            results = search_engine.structured_filter(major=major, tech_skill=tech_skill, top_k=top_k)
        else:
            results = search_engine.search_nlp(
                query=query,
                major=major,
                tech_skill=tech_skill,
                top_k=top_k,
                candidate_limit=12,
            )

        all_courses = []
        for r in results:
            all_courses.extend(_extract_course_codes(r.get("courses mentioned", "")))
        top_matched_courses = list(dict.fromkeys(all_courses))[:8]

        lead_advice = results[0]["advice_clean"] if results else (
            "No matching records found for this combination. Try broadening the query, choosing 'All Majors', or clearing the skill filter."
        )
        echoed_question = query or f"Major: {major or 'All'} | Skill: {tech_skill or 'All'}"
        assistant_summary = (
            f"Found {len(results)} matching internship records from the 2025 dataset"
            + (f" (courses often noted in these matches: {', '.join(top_matched_courses)})" if top_matched_courses else "")
            + f". Key advice for interns: {lead_advice}"
        )

        return jsonify({
            "question": echoed_question,
            "assistant_reply": assistant_summary,
            "llm_active": False,
            "dense_backend": search_engine.dense_backend,
            "count": len(results),
            "results": results,
        })
    except Exception as e:
        return jsonify({
            "question": "",
            "assistant_reply": f"Error processing recommendation request: {str(e)}",
            "llm_active": False,
            "dense_backend": search_engine.dense_backend,
            "count": 0,
            "results": [],
        }), 500


if __name__ == "__main__":
    print(f"STAT 4710 Web App running at http://127.0.0.1:5005 | Dense={search_engine.dense_backend}")
    app.run(debug=True, port=5005)