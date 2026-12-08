"""Aggregate diagnostics for the existing batch-held-out evaluation; never export individual scores."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score
from loan_analysis import load, split, models, scores, metrics, diagnostic, reliability, FEATURES, TARGET, GROUP

PERCENTILES = [0, 25, 50, 75, 80, 85, 90, 95, 99, 100]

def threshold_rows(y, p, oof):
    """Thresholds defined using development-fold predictions, not holdout labels."""
    return [{"percentile": q, **diagnostic(y,p,float(np.quantile(oof,q/100,method="higher")))}
            for q in PERCENTILES]

def paired_bootstrap(y, a, b, groups, repeats=500, seed=2026):
    """Paired batch resampling for the AP difference of two fixed models."""
    y,a,b,groups=map(np.asarray,(y,a,b,groups))
    indices=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(repeats):
        ix=np.concatenate([indices[i] for i in rng.integers(0,len(indices),len(indices))])
        if np.unique(y[ix]).size==2:
            draws.append(average_precision_score(y[ix],a[ix])-average_precision_score(y[ix],b[ix]))
    return {"replicates":len(draws),"batches":len(indices),
            "difference":float(average_precision_score(y,a)-average_precision_score(y,b)),
            "interval":np.quantile(draws,[.025,.975]).tolist() if draws else None}

def build(frame, recorded):
    train,test=split(frame)
    y=test[TARGET].to_numpy()
    folds=list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=73).split(
        train[FEATURES],train[TARGET],train[GROUP]))
    result={}; predictions={}
    for name in ("logistic","gradient_boosting"):
        oof=np.full(len(train),np.nan)
        for a,b in folds:
            assert not set(train[GROUP].iloc[a]) & set(train[GROUP].iloc[b])
            fit,val=train.iloc[a],train.iloc[b]
            oof[b]=scores(models()[name].fit(fit[FEATURES],fit[TARGET]),val)
        assert np.isfinite(oof).all()
        p=scores(models()[name].fit(train[FEATURES],train[TARGET]),test)
        for key,value in metrics(y,p).items():
            if not np.isclose(value,recorded["test"][name][key],rtol=1e-5,atol=1e-7):
                raise ValueError("Recorded metrics do not match fresh predictions: "+name+"/"+key)
        predictions[name]=p
        rows=threshold_rows(y,p,oof)
        if name==recorded["selected"]:
            expected=recorded["test"][name]["threshold_diagnostic"]
            if rows[PERCENTILES.index(90)]["flagged"]!=expected["flagged"]:
                raise ValueError("Training threshold disagrees with recorded diagnostic")
        result[name]={"thresholds":rows,"reliability":reliability(y,p)}
    comparison=paired_bootstrap(y,predictions["gradient_boosting"],predictions["logistic"],test[GROUP])
    omission=[]
    for i,group in enumerate(sorted(test[GROUP].unique()),1):
        ix=test[GROUP].ne(group).to_numpy()
        omission.append({"omitted":i,"n":int(ix.sum()),
            "gradient_ap":float(average_precision_score(y[ix],predictions["gradient_boosting"][ix])),
            "logistic_ap":float(average_precision_score(y[ix],predictions["logistic"][ix])),
            "prevalence":float(y[ix].mean())})
    return {"recorded":recorded,"diagnostics":result,"comparison":comparison,"omission":omission,
            "holdout_positives":int(y.sum()),"holdout_negatives":int((1-y).sum())}

def from_files(train=Path("train.csv"),external=Path("test.csv"),metrics_path=Path("results/metrics.json")):
    recorded=json.loads(metrics_path.read_text())
    for name,path in (("train",train),("test",external)):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=recorded["source_sha256"][name]:
            raise ValueError("Source fingerprint mismatch: "+name)
    return build(load(train),recorded)
