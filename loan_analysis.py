"""Offline evaluation of loan-status classification using a restricted feature set."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_recall_curve, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Loan Status"
GROUP = "Batch Enrolled"
ID = "ID"
# Candidate variables, not verified to be available at origination.
NUMERIC = ["Loan Amount", "Term", "Debit to Income", "Delinquency - two years",
           "Inquires - six months", "Open Account", "Public Record", "Revolving Balance",
           "Revolving Utilities", "Total Accounts"]
CATEGORICAL = ["Verification Status", "Application Type"]
FEATURES = NUMERIC + CATEGORICAL
EXCLUDED = ["Funded Amount", "Funded Amount Investor", "Interest Rate", "Grade",
            "Sub Grade", "Employment Duration", "Home Ownership", "Payment Plan",
            "Loan Title", "Initial List Status", "Total Received Interest",
            "Total Received Late Fee", "Recoveries", "Collection Recovery Fee",
            "Collection 12 months Medical", "Last week Pay", "Accounts Delinquent",
            "Total Collection Amount", "Total Current Balance", "Total Revolving Credit Limit"]


def load(path, labelled=True):
    frame = pd.read_csv(path, dtype={ID:"string", GROUP:"string"})
    required = set(FEATURES + [ID, GROUP, TARGET])
    if not required.issubset(frame.columns):
        raise ValueError("Missing required columns: "+str(sorted(required-set(frame.columns))))
    if frame[ID].isna().any() or not frame[ID].str.fullmatch(r"[0-9]+").all() or frame[ID].map(int).duplicated().any():
        raise ValueError("Expected unique numeric record identifiers")
    if frame[GROUP].isna().any() or frame[GROUP].str.strip().eq("").any():
        raise ValueError("Missing enrolment batch")
    if labelled:
        if not frame[TARGET].isin([0,1]).all() or frame[TARGET].nunique()!=2:
            raise ValueError("Expected both binary labels and no missing labels")
        frame[TARGET] = frame[TARGET].astype(int)
    elif frame[TARGET].notna().any():
        raise ValueError("Expected an unlabelled external file")
    for name in NUMERIC:
        frame[name] = pd.to_numeric(frame[name],errors="raise")
        if np.isinf(frame[name]).any() or (frame[name].dropna()<0).any():
            raise ValueError("Invalid numeric feature: "+name)
    return frame


def split(frame):
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    train,test=next(splitter.split(frame[FEATURES],frame[TARGET],frame[GROUP]))
    assert not set(frame[GROUP].iloc[train])&set(frame[GROUP].iloc[test])
    return frame.iloc[train].reset_index(drop=True),frame.iloc[test].reset_index(drop=True)


def models():
    def preprocessor():
        return ColumnTransformer([
            ("numbers",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUMERIC),
            ("categories",make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore",sparse_output=False)),CATEGORICAL)])
    return {
        "prevalence":make_pipeline(preprocessor(),DummyClassifier(strategy="prior")),
        "logistic":make_pipeline(preprocessor(),LogisticRegression(max_iter=1000,random_state=42)),
        "gradient_boosting":make_pipeline(preprocessor(),HistGradientBoostingClassifier(
            max_iter=120,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=4.,
            early_stopping=False,random_state=42)),
    }


def scores(model,frame):
    return model.predict_proba(frame[FEATURES])[:,1]


def metrics(y,p):
    return {"average_precision":float(average_precision_score(y,p)),
            "roc_auc":float(roc_auc_score(y,p)), "brier":float(brier_score_loss(y,p)),
            "mean_score":float(np.mean(p)), "prevalence":float(np.mean(y))}


def diagnostic(y,p,threshold):
    y=np.asarray(y);p=np.asarray(p,dtype=float)
    if y.ndim!=1 or p.shape!=y.shape or not len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("Expected aligned nonempty binary labels and scores")
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not 0<=threshold<=1:
        raise ValueError("Expected finite scores and threshold in [0,1]")
    flag=p>=threshold
    tp=int(np.sum(flag&(y==1)));fp=int(np.sum(flag&(y==0)))
    fn=int(np.sum(~flag&(y==1)));tn=int(np.sum(~flag&(y==0)))
    return {"threshold":float(threshold),"flagged":tp+fp,"true_positive":tp,
            "false_positive":fp,"false_negative":fn,"true_negative":tn,
            "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None,
            "flagged_share":(tp+fp)/len(y)}


def reliability(y,p,bins=10,minimum=30):
    """Equal-frequency score groups, keeping tied scores together and merging small bins."""
    y=np.asarray(y);p=np.asarray(p,dtype=float)
    if y.ndim!=1 or p.shape!=y.shape or not len(y) or bins<1 or minimum<1:
        raise ValueError("Invalid reliability inputs")
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all():
        raise ValueError("Expected binary labels and finite scores in [0,1]")
    edges=np.unique(np.quantile(p,np.linspace(0,1,bins+1)))
    group=np.searchsorted(edges[1:-1],p,side="right")
    parts=[]
    pending=[]
    for i in np.unique(group):
        pending.extend(np.flatnonzero(group==i).tolist())
        if len(pending)>=minimum:
            parts.append(pending);pending=[]
    if pending:
        if parts: parts[-1].extend(pending)
        else: parts.append(pending)
    return [{"n":len(ix),"mean_score":float(p[ix].mean()),
             "observed_rate":float(y[ix].mean())} for ix in parts]


def bootstrap_ap(y,p,groups,repeats=300,seed=42):
    """Batch resampling; intervals descriptive given the small number of batches."""
    y=np.asarray(y);p=np.asarray(p);groups=np.asarray(groups)
    labels=np.unique(groups);indices=[np.flatnonzero(groups==g) for g in labels]
    rng=np.random.default_rng(seed);draws=[];lifts=[]
    for _ in range(repeats):
        ix=np.concatenate([indices[i] for i in rng.integers(0,len(labels),len(labels))])
        if len(np.unique(y[ix]))==2:
            ap=average_precision_score(y[ix],p[ix])
            draws.append(ap)
            lifts.append(ap-float(np.mean(y[ix])))
    return {"batches":len(labels),"replicates":len(draws),
            "interval":np.quantile(draws,[.025,.975]).tolist() if draws else None,
            "lift_over_prevalence_interval":np.quantile(lifts,[.025,.975]).tolist() if lifts else None}


def source_checks(frame, external, train, test):
    """Report aggregate consistency issues without exposing record-level values."""
    result={}
    for name,data in (("labelled",frame),("unlabelled",external)):
        d={"missing_candidate_values":int(data[FEATURES].isna().sum().sum()),
           "duplicate_candidate_rows":int(data.duplicated(FEATURES).sum()),
           "distinct_batches":int(data[GROUP].nunique())}
        if {"Grade","Sub Grade"}.issubset(data.columns):
            grade=data["Grade"].astype("string").str.strip()
            sub=data["Sub Grade"].astype("string").str.strip()
            known=grade.notna()&sub.notna()
            d["grade_subgrade_prefix_mismatch"]=int((known&(grade!=sub.str[0])).sum())
        if "Funded Amount" in data:
            d["funded_above_loan_amount"]=int((pd.to_numeric(data["Funded Amount"],errors="coerce")>data["Loan Amount"]).sum())
        result[name]=d
    # Exact feature matches can be different borrowers; count them, do not assume identity.
    unique_train=train[FEATURES].drop_duplicates()
    hits=test[FEATURES].merge(unique_train,on=FEATURES,how="inner")
    result["holdout_feature_matches"]=int(len(hits))
    return result


def evaluate(frame, external):
    train,test=split(frame)
    folds=list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=73).split(
        train[FEATURES],train[TARGET],train[GROUP]))
    cv={};thresholds={}
    for name in models():
        oof=np.full(len(train),np.nan);fold_scores=[]
        for a,b in folds:
            assert not set(train[GROUP].iloc[a])&set(train[GROUP].iloc[b])
            fit,val=train.iloc[a],train.iloc[b]
            model=models()[name].fit(fit[FEATURES],fit[TARGET])
            p=scores(model,val)
            oof[b]=p
            fold_scores.append(metrics(val[TARGET],p))
        assert np.isfinite(oof).all()
        cv[name]={"folds":fold_scores,"mean_ap":float(np.mean([x["average_precision"] for x in fold_scores]))}
        # Illustrative 10% score threshold, fitted using training-fold predictions only.
        thresholds[name]=float(np.quantile(oof,.9,method="higher"))
    chosen=max(cv,key=lambda k:cv[k]["mean_ap"])
    results={};curves={}
    for name,model in models().items():
        model.fit(train[FEATURES],train[TARGET]);p=scores(model,test)
        results[name]=metrics(test[TARGET],p)
        precision,recall,_=precision_recall_curve(test[TARGET],p)
        fpr,tpr,_=roc_curve(test[TARGET],p)
        curves[name]={"pr":[recall,precision],"roc":[fpr,tpr]}
        if name==chosen:
            results[name]["threshold_diagnostic"]=diagnostic(test[TARGET],p,thresholds[name])
            results[name]["reliability"]=reliability(test[TARGET],p)
            results[name]["batch_bootstrap_ap"]=bootstrap_ap(test[TARGET],p,test[GROUP])
            results[name]["batch_metrics"]=[{"n":len(g),"positives":int(g[TARGET].sum()),
                **metrics(g[TARGET],p[g.index]),
                "ap_lift":float(average_precision_score(g[TARGET],p[g.index])-g[TARGET].mean())}
                for _,g in test.groupby(GROUP) if g[TARGET].nunique()==2]
    audit={"labelled_records":len(frame),"positive_labels":int(frame[TARGET].sum()),
           "labelled_batches":int(frame[GROUP].nunique()),"unlabelled_records":len(external),
           "record_id_overlap":len(set(frame[ID].map(int))&set(external[ID].map(int))),
           "train_rows":len(train),"test_rows":len(test),"train_batches":int(train[GROUP].nunique()),
           "test_batches":int(test[GROUP].nunique()),"batch_overlap":0,
           "features":FEATURES,"excluded_fields":EXCLUDED,
           "unlabelled_batch_overlap":len(set(frame[GROUP])&set(external[GROUP]))}
    return {"audit":audit,"source_checks":source_checks(frame,external,train,test),
            "training_cv":cv,"selected":chosen,"test":results,
            "notes":["Positive label means the value 1 in the supplied Loan Status field.",
                     "No verified origination timestamps, observation horizon, label definition or source provenance.",
                     "Batch holdout is not a temporal validation or an independent borrower split.",
                     "The unlabelled file is audited only; no performance or individual scores are reported.",
                     "The threshold is an offline diagnostic, not a lending rule."]},curves


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=Path("train.csv"))
    parser.add_argument("--test",type=Path,default=Path("test.csv"))
    parser.add_argument("--output",type=Path,default=Path("results"))
    args=parser.parse_args()
    frame=load(args.train);external=load(args.test,labelled=False)
    report,curves=evaluate(frame,external)
    report["source_sha256"]={k:hashlib.sha256(p.read_bytes()).hexdigest()
                            for k,p in [("train",args.train),("test",args.test)]}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    from risk_charts import render
    render(report,curves,args.output)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
