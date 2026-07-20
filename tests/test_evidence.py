import pandas as pd
from metacalib_stal.feature_engineering import engineer

def test_evidence_construction():
    df=pd.DataFrame({"subset":["r","f"],"source_model":["real","g"],"filename":["r","f"],"label":[0,1],"dataset":["x","x"],"spatial_tail":[.1,.8],"temporal_tail":[.2,.7]})
    out,features=engineer(df); assert "branch_abs_diff" in features and len(out)==2

