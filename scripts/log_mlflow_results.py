from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mlflow_tracking import log_selected_model_results

if __name__ == "__main__":
    print(log_selected_model_results())
