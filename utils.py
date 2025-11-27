from deps import pd, px

def monthly_hours_trend(df: pd.DataFrame, month_col: str, hours_col: str):
    agg = df.groupby(month_col)[hours_col].sum().reset_index()
    fig = px.line(agg, x=month_col, y=hours_col, markers=True, title="Monthly Total Working Hours")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig

def performers_bars(df: pd.DataFrame, employee_id_col: str, score_col: str, k: int = 10):
    mean_scores = df.groupby(employee_id_col)[score_col].mean().reset_index()
    topk = mean_scores.sort_values(score_col, ascending=False).head(k)
    lowk = mean_scores.sort_values(score_col, ascending=True).head(k)
    top = px.bar(topk, x=employee_id_col, y=score_col, title=f"Top {k} Performers")
    low = px.bar(lowk, x=employee_id_col, y=score_col, title=f"Lowest {k} Performers")
    for f in (top, low):
        f.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return top, low

def department_efficiency(df: pd.DataFrame, dept_col: str, score_col: str):
    if dept_col not in df.columns:
        return None
    agg = df.groupby(dept_col)[score_col].mean().reset_index()
    fig = px.bar(agg.sort_values(score_col, ascending=False), x=dept_col, y=score_col, title="Department Efficiency")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig
