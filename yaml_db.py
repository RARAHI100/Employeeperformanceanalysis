from deps import Path, yaml
from typing import Dict, Any, Optional

class YamlDB:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.emp_dir = self.root / "employees"
        self.emp_dir.mkdir(parents=True, exist_ok=True)

    def save_employee(self, employee_id: str, payload: Dict[str, Any]) -> Path:
        path = self.emp_dir / f"{employee_id}.yaml"
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
        return path

    def read_employee(self, employee_id: str) -> Optional[Dict[str, Any]]:
        path = self.emp_dir / f"{employee_id}.yaml"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
