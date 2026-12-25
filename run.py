"""Create submission.csv, or check the method on hidden orders with --hide 0.2"""
import argparse

import pandas as pd

from navapur.pipeline import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--test", default="data/test.csv")
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--hide", type=float, default=0, help="share of training orders to hide and score on")
    a = p.parse_args()
    result = run(a.train, a.test, hide=a.hide)
    if not a.hide:
        test = pd.read_csv(a.test, usecols=["id"])
        out = pd.DataFrame({"id": test["id"], "delivery_minutes": result["final"][result["n"]:].round(4)})
        assert out["id"].is_unique and out["delivery_minutes"].between(1, 300).all()
        out.to_csv(a.out, index=False)
        print(f"wrote {a.out} with {len(out):,} rows")
