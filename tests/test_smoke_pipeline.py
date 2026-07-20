from pathlib import Path
from metacalib_stal.data import load_evidence, feature_columns
from metacalib_stal.feature_engineering import engineer
from metacalib_stal.metrics import ap_auc

def test_smoke_pipeline():
    root=Path(__file__).parents[1]; df=load_evidence(root/"examples/sample_feature_schema.csv")
    out,features=engineer(df); assert features and feature_columns(out)
    ap,auc=ap_auc(out.label,out.stall_tail); assert 0<=ap<=1 and 0<=auc<=1
