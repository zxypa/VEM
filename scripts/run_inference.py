#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metacalib_stal.inference import predict_csv
p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--evidence-csv",required=True); p.add_argument("--output-csv",required=True)
a=p.parse_args(); out=predict_csv(a.model,a.evidence_csv); Path(a.output_csv).parent.mkdir(parents=True,exist_ok=True); out.to_csv(a.output_csv,index=False)
