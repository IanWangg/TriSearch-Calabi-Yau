"""Reconstruct the first h=35 volume pool and its measured Face Quota choices."""
import csv
import json
from pathlib import Path
import zipfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent/"icml_revision_20261220/results"
OUT = ROOT/"plots"
OUT.mkdir(exist_ok=True)
with zipfile.ZipFile(OLD/"supplement/cyjump.zip") as bundle:
    pool=json.loads(bundle.read("cyjump/pool.json"))
    scores=json.loads(bundle.read("cyjump/reference.json"))["volume"]["scores"]
assert (pool["h"],pool["polytope_index"],pool["start_index"],pool["search_seed"])==(35,0,0,0)
with (OLD/"h35/queries/quota_r0/p0_s0.jsonl").open() as f:
    next(f)
    selected=[tuple(json.loads(next(f))["dna"]) for _ in range(16)]
ids=sorted((i for i,c in enumerate(pool["candidates"]) if c["feasible"]),key=lambda i:-scores[i])
faces=[]
points=[]
for i in ids:
    row=pool["candidates"][i]
    face=row["face"]
    dna=tuple(row["dna"])
    points.append(dict(rank=len(points)+1,face=face,score=scores[i],tier=faces.count(face)+1,
                       chosen=selected.index(dna)+1 if dna in selected else 0))
    faces.append(face)
labels=list(dict.fromkeys(faces))
assert len(points)==94 and len(labels)==12 and len(set(faces[:16]))==1
assert [p["chosen"] for p in sorted(points,key=lambda p:p["tier"])[:16]]==list(range(1,17))
with (OUT/"quota_pool.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(points[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(points)

ink="#182F47"
gray="#B2BFCC"
blue="#17698A"
rust="#BE562E"
mpl.rcParams.update({"font.family":"DejaVu Sans","axes.labelcolor":ink,"text.color":ink,
                    "xtick.color":ink,"ytick.color":ink,"pdf.fonttype":42,"font.size":10})
fig,axes=plt.subplots(1,2,figsize=(9.3,3.65),sharex=True,sharey=True)
fig.subplots_adjust(left=.091,right=.989,top=.79,bottom=.188,wspace=.11)
for ax,j,title,sub in zip(axes,range(2),["(a)  Top 16","(b)  Face Quota"],
                         ["16 edits on one face","12 first choices and 4 second choices"]):
    ax.set_title(title,loc="left",fontsize=11.5,fontweight="bold",pad=23)
    ax.text(0,1.035,sub,transform=ax.transAxes,fontsize=9.7,color="#41586E")
    for y in range(12):
        ax.axhline(y,color="#E7ECF2",lw=.8,zorder=0)
    for p in points:
        pick=p["chosen"] if j else p["rank"]<=16
        second=j and p["tier"]==2
        ax.scatter(p["rank"],labels.index(p["face"]),s=(34 if pick else 15),
                   color=(rust if second else blue) if pick else gray,
                   marker="D" if pick and second else "o",zorder=3 if pick else 2,
                   edgecolors="white",linewidth=.35)
    ax.set_xlim(-1,96)
    ax.set_ylim(11.65,-.65)
    ax.set_xticks([1,16,32,48,64,80,94])
    ax.set_yticks(range(12),labels)
    ax.set_xlabel("Score rank among feasible edits")
    ax.tick_params(length=0,labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[0].set_ylabel("Face index")
fig.legend(handles=[Line2D([0],[0],linestyle="",marker=m,markersize=5.8,color=c,label=l)
                    for m,c,l in [("o",gray,"Unselected"),("o",blue,"Selected"),("D",rust,"Selected on second pass")]],
           loc="upper right",bbox_to_anchor=(1,.995),ncol=3,frameon=False,fontsize=9,handletextpad=.15,columnspacing=1.1)
fig.savefig(OUT/"quota_pool.pdf",bbox_inches="tight",pad_inches=.04)
