import pandas as pd
from metacalib_stal.data import load_evidence
from metacalib_stal.metrics import ap_auc, balanced_subset

def test_ap_auc():
    assert ap_auc([0,0,1,1],[0.1,0.2,0.8,0.9]) == (1.0,1.0)

def test_balanced_and_identity():
    df=pd.DataFrame({"label":[0,0,0,1,1],"score":[.1,.2,.3,.8,.9]})
    out=balanced_subset(df,["score"],0); assert out.label.value_counts().to_dict()=={0:2,1:2}

def test_stable_row_identity(tmp_path):
    path=tmp_path/"duplicate.csv"
    pd.DataFrame({"subset":["x","x"],"source_model":["g","g"],"filename":["f","f"],"label":[1,1],"dataset":["d","d"],"score":[.1,.2]}).to_csv(path,index=False)
    try:
        load_evidence(path)
    except ValueError as exc:
        assert "not unique" in str(exc)
    else:
        raise AssertionError("duplicate stable row identity was accepted")
