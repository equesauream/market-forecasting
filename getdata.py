import torch
import polars as pl
from torch.utils.data import IterableDataset, DataLoader

class StreamingMarketDataset(IterableDataset):
    def __init__(self, file_paths, features, target):
        self.file_paths = file_paths
        self.features = features
        self.target = target

    def preprocess(self, df):
        # Fill missing values with 0 and clip outliers
        return df.with_columns([
            pl.col(self.features).fill_null(0).clip(-5, 5)
        ])

    def __iter__(self):
        for path in self.file_paths:
            lf = pl.scan_parquet(path)
            df = self.preprocess(lf).collect()
            
            feat_array = df.select(self.features).to_numpy().astype("float32")
            targ_array = df.select(self.target).to_numpy().astype("float32")

            for i in range(len(feat_array)):
                yield torch.from_numpy(feat_array[i]), torch.from_numpy(targ_array[i])

# Define your columns based on the Jane Street data
FEATURE_COLS = [f"feature_{i:02d}" for i in range(79)]
TARGET_COL = "responder_6"

# Initialize
ds = StreamingMarketDataset(["data/part-0.parquet"], FEATURE_COLS, TARGET_COL)
loader = DataLoader(ds, batch_size=2048)

# Test the loop
for x, y in loader:
    print(f"Batch shape: {x.shape}") # Should be [2048, 79]
    break

