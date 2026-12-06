import kagglehub
from kagglehub import KaggleDatasetAdapter
from _common import RAW

df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS, "balaka18/email-spam-classification-dataset-csv", "emails.csv")
df.to_csv(RAW / "emails.csv", index=False)
print(f"Dataset shape: {df.shape}\n\n{df.head()}")
