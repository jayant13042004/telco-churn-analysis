from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import make_customer_data

out = Path(__file__).resolve().parents[1] / "data" / "sample_customers.csv"
make_customer_data(n=2500, seed=42).to_csv(out, index=False)
print(f"Wrote {out}")
