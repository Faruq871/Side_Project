from pathlib import Path
import kagglehub
from kagglehub import KaggleDatasetAdapter

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "sonialikhan/heart-attack-analysis-and-prediction-dataset"
file_path = "heart.csv"

df = kagglehub.load_dataset(KaggleDatasetAdapter.PANDAS, DATASET, file_path)
df.to_csv(RAW_DIR / "heart.csv", index=False)
print(f"Loaded dataset: {df.shape}")
print(f"Saved to: {RAW_DIR / 'heart.csv'}")
