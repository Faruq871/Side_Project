import kagglehub
from kagglehub import KaggleDatasetAdapter
from _common import RAW

df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS, "fedesoriano/stroke-prediction-dataset", "healthcare-dataset-stroke-data.csv")
df.to_csv(RAW / "stroke.csv", index=False)
print(f"Dataset shape: {df.shape}\n\n{df.head()}")