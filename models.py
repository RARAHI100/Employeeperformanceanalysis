from deps import dataclass, List, Dict, np, pd, RandomForestRegressor

ACTIONS = ["Excellent", "Perform well", "Needs improvement", "Needs mentor", "Not good"]

@dataclass
class RewardConfig:
    w_completion: float = 0.5
    w_hours: float = 0.3
    w_trend: float = 0.2

def compute_reward(df: pd.DataFrame, cfg: RewardConfig) -> pd.Series:
    comp = df["task_completion_rate"].clip(0, 1).fillna(0)
    hrs = df["hours_ratio"].clip(0, 1).fillna(0)
    tr = df.get("improvement_trend", pd.Series(0, index=df.index)).clip(0, 1).fillna(0)
    r = cfg.w_completion * comp + cfg.w_hours * hrs + cfg.w_trend * tr
    return r.clip(0, 1)

class BatchContextualBandit:
    def __init__(self, actions: List[str] = ACTIONS, random_state: int = 42):
        self.actions = actions
        self.models: Dict[str, RandomForestRegressor] = {}
        self.feature_cols: List[str] = []
        self.random_state = random_state

    def fit(self, df: pd.DataFrame, feature_cols: List[str]) -> None:
        self.feature_cols = feature_cols
        data = df.copy()
        data["reward"] = compute_reward(data, RewardConfig())
        for action in self.actions:
            Xa = data.loc[data["feedback_category"] == action, feature_cols]
            ya = data.loc[data["feedback_category"] == action, "reward"]
            if len(Xa) < 5:
                Xa = data[feature_cols]
                ya = data["reward"]
            model = RandomForestRegressor(n_estimators=150, random_state=self.random_state)
            model.fit(Xa, ya)
            self.models[action] = model

    def predict_one(self, row: pd.Series) -> dict:
        x = row[self.feature_cols].values.reshape(1, -1)
        scores = {a: float(self.models[a].predict(x)[0]) for a in self.actions}
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        return {"action": best, "scores": scores}

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        out = []
        for _, r in df.iterrows():
            p = self.predict_one(r)
            row = {"recommended_feedback": p["action"]}
            row.update({f"score_{k}": v for k, v in p["scores"].items()})
            out.append(row)
        return pd.DataFrame(out)
