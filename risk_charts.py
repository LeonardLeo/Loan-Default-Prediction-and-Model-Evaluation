"""Aggregate evaluation charts for the offline loan-status study."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES={"prevalence":"Prevalence baseline","logistic":"Logistic regression","gradient_boosting":"Gradient boosting"}
COLORS={"prevalence":"#a4a6ac","logistic":"#344e70","gradient_boosting":"#a26943"}

def render(report,curves,output):
    plt.rcParams.update({"figure.facecolor":"#faf9f6","axes.facecolor":"#faf9f6",
        "axes.spines.top":False,"axes.spines.right":False,"font.size":11,
        "text.color":"#273341","axes.labelcolor":"#273341","axes.titleweight":"normal"})
    fig,ax=plt.subplots(figsize=(8.5,4.5),layout="constrained")
    for key,curve in curves.items():
        x,y=curve["pr"]
        ax.step(x,y,where="post",label=NAMES[key],color=COLORS[key],linewidth=1.7)
    ax.set(xlim=(0,1),ylim=(0,1.03),xlabel="Recall of positive labels",ylabel="Precision")
    ax.set_title("Precision and recall on held-out enrolment batches",loc="left")
    ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.savefig(output/"precision_recall.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.5),layout="constrained")
    keys=list(report["test"])
    v=[report["test"][k]["average_precision"] for k in keys]
    bars=ax.barh([NAMES[k] for k in keys],v,color=[COLORS[k] for k in keys])
    ax.bar_label(bars,fmt="%.3f",padding=5)
    ax.set_xlim(0,max(v)*1.25);ax.set_xlabel("Average precision")
    ax.set_title("Held-out model comparison",loc="left");ax.invert_yaxis()
    fig.savefig(output/"model_comparison.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    data=report["test"][report["selected"]]["reliability"]
    x=[v["mean_score"] for v in data];y=[v["observed_rate"] for v in data]
    limit=max(.15,max(x+y)*1.15)
    ax.plot([0,limit],[0,limit],linestyle="--",color="#909090",label="Perfect agreement")
    ax.scatter(x,y,s=[25+180*v["n"]/max(d["n"] for d in data) for v in data],
               color="#344e70",label="Score groups")
    ax.set(xlim=(0,limit),ylim=(0,limit),xlabel="Mean model score",ylabel="Observed positive label share")
    ax.set_title("Observed label rates across score groups",loc="left")
    ax.legend(frameon=False)
    # Mark sparse bins explicitly rather than imply their estimates are stable.
    for v in data:
        if v["n"]<30:
            ax.annotate(f'n={v["n"]}',(v["mean_score"],v["observed_rate"]),
                        xytext=(3,9),textcoords="offset points",fontsize=9)
    fig.savefig(output/"score_reliability.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.8),layout="constrained")
    batches=report["test"][report["selected"]]["batch_metrics"]
    batches=sorted(batches,key=lambda v:v["ap_lift"])
    vals=[v["ap_lift"] for v in batches]
    y=np.arange(len(batches))
    ax.barh(y,vals,color=["#344e70" if v>=0 else "#a26943" for v in vals])
    ax.axvline(0,color="#666",linewidth=1)
    ax.set_yticks(y,[f'Batch {i+1} (n={v["n"]:,})' for i,v in enumerate(batches)])
    ax.set_xlabel("Average precision minus positive label prevalence")
    ax.set_title("Model improvement varies across held-out batches",loc="left")
    ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True)
    fig.savefig(output/"batch_lift.png",dpi=160);plt.close(fig)
