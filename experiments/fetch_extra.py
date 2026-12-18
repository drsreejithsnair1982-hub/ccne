"""Save the six additional datasets as CSV files into a folder (default ./data_extra)."""
import sys
from pathlib import Path
import rdatasets
from sklearn.datasets import load_breast_cancer

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_extra"); out.mkdir(parents=True, exist_ok=True)
for pkg, item in [("MASS", "Pima.tr"), ("MASS", "Pima.te"), ("MASS", "biopsy"), ("MASS", "birthwt"),
                  ("rpart", "kyphosis"), ("modeldata", "ischemic_stroke")]:
    rdatasets.data(pkg, item).to_csv(out / f"{item}.csv", index=False)
load_breast_cancer(as_frame=True).frame.to_csv(out / "wdbc.csv", index=False)
print("saved to", out)
