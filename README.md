# Smart Employee Performance & Feedback (No-Mapping Version)

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## What it does
- Upload CSV/Excel (no manual mapping)
- Auto-detects columns (Employee ID, Name, Department, Hours, Tasks, Rating)
- Builds features across 3 months
- KPIs + Top/Bottom performers + Department efficiency
- Search any employee by ID/Name
- Offline RL recommends feedback action
- Save latest month per-employee YAML files
- Export full synthetic panel CSV
