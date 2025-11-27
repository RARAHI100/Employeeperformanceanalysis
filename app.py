from deps import st, pd, Path
from preprocessing import (
    ColumnMap,
    auto_column_map,
    generate_three_months,
    compute_improvement_trend,
    add_feedback_category,
    kpis,
    DEFAULT_EXPECTED_HOURS,
)
from utils import monthly_hours_trend, performers_bars, department_efficiency
from yaml_db import YamlDB
from models import BatchContextualBandit

st.set_page_config(page_title="Smart Employee Performance & Feedback", layout="wide")
st.title("💼 Smart Employee Performance & Feedback System")
st.caption("Upload CSV/Excel → Auto-detect → KPIs → Offline RL → YAML")

st.sidebar.header("Settings")
expected_hours = st.sidebar.number_input("Expected hours/month", min_value=40, max_value=320, value=DEFAULT_EXPECTED_HOURS, step=5)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=10000, value=42, step=1)

st.subheader("1) Upload CSV/Excel")
uploaded = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx", "xls"])

def _read_file(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)

if uploaded:
    raw = _read_file(uploaded)

    # Clean dup columns & strip names
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.loc[:, ~raw.columns.duplicated()]

    st.write("Preview")
    st.dataframe(raw.head(20), use_container_width=True)

    # Auto map
    cmap = auto_column_map(raw)
    with st.expander("Detected column mapping", expanded=False):
        st.json({
            "employee_id": cmap.employee_id,
            "name": cmap.name,
            "department": cmap.department,
            "total_hours": cmap.total_hours,
            "completed_tasks": cmap.completed_tasks,
            "total_tasks": cmap.total_tasks,
            "rating": cmap.rating,
        })

    if st.button("Analyze & Recommend", use_container_width=True):
        panel = generate_three_months(raw, cmap, expected_hours=expected_hours, seed=int(seed))
        panel = compute_improvement_trend(panel, employee_id_col=cmap.employee_id)
        panel = add_feedback_category(panel)

        st.session_state["panel"] = panel
        st.session_state["cmap"] = cmap
        st.success("✅ Analysis complete")

if "panel" in st.session_state:
    panel = st.session_state["panel"]
    cmap: ColumnMap = st.session_state["cmap"]

    st.subheader("2) KPIs & Analytics")
    a, b, c, d = st.columns(4)
    ks = kpis(panel, employee_id_col=cmap.employee_id, hours_col=cmap.total_hours)
    a.metric("Employees", ks["employees"])
    b.metric("Avg Efficiency", f"{ks['avg_efficiency']:.2f}")
    c.metric("Avg Completion", f"{ks['avg_completion_rate']:.2f}")
    d.metric("Avg Hours", f"{ks['avg_hours']:.1f}")

    c1, c2 = st.columns(2)
    c1.plotly_chart(monthly_hours_trend(panel, month_col="month", hours_col=cmap.total_hours), use_container_width=True)
    top_fig, low_fig = performers_bars(panel, employee_id_col=cmap.employee_id, score_col="efficiency_score", k=10)
    c2.plotly_chart(top_fig, use_container_width=True)
    st.plotly_chart(low_fig, use_container_width=True)
    if cmap.department and cmap.department in panel.columns:
        dept_fig = department_efficiency(panel, dept_col=cmap.department, score_col="efficiency_score")
        if dept_fig:
            st.plotly_chart(dept_fig, use_container_width=True)

    st.subheader("3) Search Employee")
    q = st.text_input("Search by ID or Name")
    filtered = panel.copy()
    if q:
        ql = str(q).strip().lower()
        filtered = filtered[
            filtered[cmap.employee_id].astype(str).str.lower().str.contains(ql) |
            filtered[cmap.name].astype(str).str.lower().str.contains(ql)
        ]

    st.subheader("4) Offline RL Recommendations")
    features = ["task_completion_rate", "hours_ratio", "efficiency_score", "improvement_trend"]
    bandit = BatchContextualBandit()
    bandit.fit(panel, feature_cols=features)
    recs = bandit.predict_batch(filtered[features])
    result = pd.concat(
        [
            filtered[
                [
                    cmap.employee_id,
                    cmap.name,
                    cmap.department if (cmap.department and cmap.department in filtered.columns) else cmap.employee_id,
                    "month",
                    "task_completion_rate",
                    "hours_ratio",
                    "efficiency_score",
                    "feedback_category",
                ]
            ].reset_index(drop=True),
            recs.reset_index(drop=True),
        ],
        axis=1,
    )

    st.dataframe(result.head(200), use_container_width=True)

    st.subheader("5) Persist YAML (latest month)")
    if st.button("Save YAML per employee"):
        db = YamlDB(Path("database"))
        latest = panel["month"].max()
        latest_rows = result[result["month"] == latest]
        saved = 0
        for _, r in latest_rows.iterrows():
            payload = {
                "employee_id": str(r[cmap.employee_id]),
                "name": r[cmap.name],
                "month": r["month"],
                "metrics": {
                    "completion_rate": float(r["task_completion_rate"]),
                    "hours_ratio": float(r["hours_ratio"]),
                    "efficiency": float(r["efficiency_score"]),
                },
                "heuristic_feedback": r["feedback_category"],
                "rl_recommendation": r["recommended_feedback"],
                "rl_scores": {k.replace("score_", ""): float(v) for k, v in r.items() if str(k).startswith("score_")},
            }
            db.save_employee(str(r[cmap.employee_id]), payload)
            saved += 1
        st.success(f"Saved {saved} files to database/employees/")

    st.subheader("6) Export panel")
    st.download_button(
        "Download synthetic_panel_3m.csv",
        data=panel.to_csv(index=False).encode("utf-8"),
        file_name="synthetic_panel_3m.csv",
        mime="text/csv",
    )
