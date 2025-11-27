from deps import dataclass, Optional, np, pd

DEFAULT_EXPECTED_HOURS = 160

@dataclass
class ColumnMap:
    employee_id: str
    name: str
    department: Optional[str]
    total_hours: str
    completed_tasks: str
    total_tasks: str
    rating: Optional[str]

def _norm(s: str) -> str:
    return str(s).strip().lower().replace(" ", "").replace("_", "")

def auto_column_map(df: pd.DataFrame) -> ColumnMap:
    cols = list(df.columns)
    norm = {_norm(c): c for c in cols}

    def pick(candidates, fallback=None):
        for c in candidates:
            if c in norm: return norm[c]
        for k, orig in norm.items():
            if any(c in k for c in candidates):
                return orig
        return fallback

    emp_id = pick(["employeeid","empid","id","eid"])
    name   = pick(["name","employeename","fullname","teammembers","member","employee"])
    dept   = pick(["department","team","dept","division"])
    hours  = pick(["totalhours","hours","signedin","workedhours","monthlyhours"])
    comp   = pick(["completedtasks","taskcompleted","taskscompleted","done","task(completed)","taskcompleted)"])
    inprog = pick(["task(inprogress)","tasksinprogress","inprogress","progress"])
    total  = pick(["totaltasks","tasks","taskcount","ntasks"])

    # if total missing, try derive
    if total is None and comp is not None and inprog is not None:
        df["__auto_total"] = pd.to_numeric(df[comp], errors="coerce").fillna(0) +                              pd.to_numeric(df[inprog], errors="coerce").fillna(0)
        df["__auto_total"] = df["__auto_total"].astype(int)
        total = "__auto_total"

    rating = pick(["rating","score","performancerating"])

    if emp_id is None: emp_id = name or cols[0]
    if name is None:   name   = emp_id
    if hours is None:  hours  = cols[0]
    if comp is None:   comp   = cols[0]
    if total is None:  total  = comp

    return ColumnMap(
        employee_id=emp_id,
        name=name,
        department=dept,
        total_hours=hours,
        completed_tasks=comp,
        total_tasks=total,
        rating=rating,
    )

def generate_three_months(df: pd.DataFrame, cmap: ColumnMap, expected_hours: int = DEFAULT_EXPECTED_HOURS, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = df.copy().reset_index(drop=True)
    base[cmap.total_hours] = pd.to_numeric(base[cmap.total_hours], errors="coerce").fillna(0.0)
    base[cmap.completed_tasks] = pd.to_numeric(base[cmap.completed_tasks], errors="coerce").fillna(0).astype(int)
    base[cmap.total_tasks] = pd.to_numeric(base[cmap.total_tasks], errors="coerce").fillna(base[cmap.completed_tasks]).astype(int)
    if cmap.rating and cmap.rating in base.columns:
        base[cmap.rating] = pd.to_numeric(base[cmap.rating], errors="coerce").fillna(3.0)
    else:
        base["_rating_fallback"] = 3.0
        cmap = ColumnMap(**{**cmap.__dict__, "rating": "_rating_fallback"})
    months = pd.date_range(end=pd.Timestamp.today().normalize(), periods=3, freq="MS")
    frames = []
    for m in months:
        dfm = base.copy()
        dfm[cmap.total_hours] = (dfm[cmap.total_hours].astype(float) + rng.normal(0, 5.0, size=len(dfm))).clip(0, expected_hours * 1.25)
        drift = rng.integers(-2, 3, size=len(dfm))
        dfm[cmap.total_tasks] = (dfm[cmap.total_tasks] + drift).clip(1, None)
        dfm[cmap.completed_tasks] = np.clip(dfm[cmap.completed_tasks], 0, dfm[cmap.total_tasks])
        dfm[cmap.rating] = (dfm[cmap.rating].astype(float) + rng.normal(0, 0.15, size=len(dfm))).clip(1.0, 5.0)
        dfm["month"] = m.strftime("%Y-%m")
        frames.append(dfm)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.drop_duplicates(subset=[cmap.employee_id, "month"], keep="first").reset_index(drop=True)
    panel["task_completion_rate"] = (panel[cmap.completed_tasks] / panel[cmap.total_tasks]).replace([np.inf, -np.inf], 0).fillna(0).clip(0, 1)
    panel["hours_ratio"] = (panel[cmap.total_hours] / expected_hours).fillna(0).clip(0, 1.5)
    panel["efficiency_score"] = (0.6 * panel["task_completion_rate"] + 0.3 * panel["hours_ratio"].clip(0, 1) + 0.1 * (panel[cmap.rating] / 5.0)).clip(0, 1)
    return panel

def add_feedback_category(panel: pd.DataFrame) -> pd.DataFrame:
    def cat(x: float) -> str:
        if x >= 0.85: return "Excellent"
        if x >= 0.70: return "Perform well"
        if x >= 0.55: return "Needs improvement"
        if x >= 0.40: return "Needs mentor"
        return "Not good"
    panel = panel.copy()
    panel["feedback_category"] = panel["efficiency_score"].apply(cat)
    return panel

def compute_improvement_trend(panel: pd.DataFrame, employee_id_col: str) -> pd.DataFrame:
    df = panel.copy()
    df["m_index"] = pd.to_datetime(df["month"] + "-01").rank(method="dense")
    trends = np.zeros(len(df))
    for emp, grp in df.groupby(employee_id_col):
        x = grp["m_index"].values
        y = grp["efficiency_score"].values
        if len(x) < 2:
            trends[grp.index] = 0.0
            continue
        x_mean, y_mean = x.mean(), y.mean()
        num = ((x - x_mean) * (y - y_mean)).sum()
        den = ((x - x_mean) ** 2).sum() + 1e-9
        slope = float(num / den)
        trends[grp.index] = slope
    df["improvement_trend"] = trends
    mn, mx = float(df["improvement_trend"].min()), float(df["improvement_trend"].max())
    df["improvement_trend"] = (df["improvement_trend"] - mn) / (mx - mn + 1e-9)
    return df

def kpis(panel: pd.DataFrame, employee_id_col: str, hours_col: str) -> dict:
    return {
        "employees": int(panel[employee_id_col].nunique()),
        "avg_efficiency": float(panel["efficiency_score"].mean()),
        "avg_completion_rate": float(panel["task_completion_rate"].mean()),
        "avg_hours": float(panel[hours_col].mean()),
    }
