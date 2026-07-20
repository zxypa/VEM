#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument("--balanced-csv", required=True); p.add_argument("--output-csv", required=True)
a=p.parse_args(); df=pd.read_csv(a.balanced_csv)
out=df.groupby(["dataset","method"],as_index=False).agg(ap_mean=("ap","mean"),ap_std=("ap","std"),auc_mean=("auc","mean"),auc_std=("auc","std"),folds=("held_out_generator","nunique"),seeds=("seed","nunique"))
Path(a.output_csv).parent.mkdir(parents=True,exist_ok=True); out.to_csv(a.output_csv,index=False); print(out.to_string(index=False))
