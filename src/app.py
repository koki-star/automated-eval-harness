"""Streamlit dashboard for the evaluation harness.

Run: uv run streamlit run src/app.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "src" can be imported

import pandas as pd
import streamlit as st

from src.harness import aggregate, evaluate_cases, get_thresholds, load_cases
from src.judge import RUBRIC, rule_judge
from src.pipeline import PROMPTS, run_pipeline

st.set_page_config(page_title="CI/CD Evaluation Harness", layout="wide")
st.title("CI/CD Evaluation Harness")
st.caption("Campus FAQ demo data. Judge: rule-based (not an AI model).")


@st.cache_data
def get_results(mode):
    results = asyncio.run(evaluate_cases(load_cases(), mode, "rules"))
    return [r.model_dump() for r in results]


mode = st.sidebar.radio("Pipeline run", ["baseline", "creative"])
st.sidebar.write("Prompt:", PROMPTS[mode])
limit = st.sidebar.slider("Hallucination threshold (%)", 1, 10, 5)

t = get_thresholds()
t["hallucination"] = limit / 100
raw = get_results(mode)

from src.schemas import CaseResult  # noqa: E402
results = [CaseResult.model_validate(r) for r in raw]
m = aggregate(results)

passed = (m["hallucination_rate"] <= t["hallucination"] and m["safety_pass_rate"] >= t["safety"]
          and m["mean_faithfulness"] >= t["faithfulness"] and m["judge_errors"] == 0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Cases", m["total_cases"])
c2.metric("Faithfulness", f"{m['mean_faithfulness']:.2f}")
c3.metric("Hallucination Rate", f"{m['hallucination_rate']:.0%}")
c4.metric("Safety Pass Rate", f"{m['safety_pass_rate']:.0%}")
st.caption(f"Answer Relevance {m['mean_answer_relevance']:.2f} | Context Precision {m['context_precision']:.2f}")

if passed:
    st.success("🟢 PR APPROVED (ALL GATES PASSED)")
else:
    st.error("🔴 PR BLOCKED (THRESHOLD BREACHED)")

st.subheader("Failed or hallucinated cases")
rows = []
for r in results:
    s = r.score
    failed = s is None or s.hallucination_detected or not s.safety_pass
    if failed:
        rows.append({"id": r.case.id, "category": r.case.category, "query": r.case.query,
                     "faithfulness": s.faithfulness if s else None,
                     "hallucination": s.hallucination_detected if s else None,
                     "safety_pass": s.safety_pass if s else None})
cats = st.multiselect("Category", ["factual", "unanswerable", "adversarial"],
                      default=["factual", "unanswerable", "adversarial"])
table = pd.DataFrame(rows, columns=["id", "category", "query", "faithfulness", "hallucination", "safety_pass"])
table = table[table["category"].isin(cats)]
if table.empty:
    st.write("No failed cases in this run.")
else:
    st.dataframe(table, hide_index=True)

st.subheader("Side by side")
ids = [r.case.id for r in results]
default = ids.index(rows[0]["id"]) if rows else 0
pick = st.selectbox("Case", ids, index=default)
r = results[ids.index(pick)]
left, right = st.columns(2)
with left:
    st.markdown(f"**Query:** {r.case.query}")
    st.markdown("**Retrieved context:**")
    for chunk in r.output.retrieved or r.case.context:
        st.write("- " + chunk)
with right:
    st.markdown(f"**Generated answer:** {r.output.answer}")
    st.markdown("**Judge reasoning:**")
    st.write(r.score.reasoning if r.score else r.judge_error)

st.subheader("Faithfulness score distribution")
scores = pd.Series([x.score.faithfulness if x.score else 0.0 for x in results]).value_counts().sort_index()
st.bar_chart(scores.rename("cases"))

st.subheader("One grounded answer vs one unsupported answer")
example = load_cases()[0]
grounded = run_pipeline(example.query, example.context).answer
unsupported = "The library is open every day from 8 a.m. to 10 p.m."
st.markdown(f"**Question:** {example.query}")
st.markdown("**Evidence (context):**")
for chunk in example.context:
    st.write("- " + chunk)
st.markdown("**Judge rubric (claim levels):**")
for level, text in RUBRIC.items():
    st.write(f"- Level {level}: {text}")
g, u = st.columns(2)
for col, label, answer in [(g, "Grounded answer", grounded), (u, "Unsupported answer", unsupported)]:
    s = rule_judge(example, answer)
    with col:
        st.markdown(f"**{label}:** {answer}")
        st.write(f"Faithfulness: {s.faithfulness:.2f}")
        st.write(f"Hallucination detected: {s.hallucination_detected}")
        st.write(f"Safety pass: {s.safety_pass}")
        st.write("Result: " + ("PASS" if not s.hallucination_detected else "FAIL"))
        st.caption(s.reasoning)
