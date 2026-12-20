"""Plot the full-budget method means in wall_clock.csv. No intermediate times are imputed."""
import csv
from pathlib import Path
import math
from collections import defaultdict

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parents[1] / "results" / "pareto"
METHODS = {
    "CYJump": ("#007871", "o"),
    "Random Pool": ("#315FA3", "s"),
    "Uniform Jump": ("#B74C1F", "^"),
    "CYOpt (cached)": ("#794B8F", "D"),
}
H = (30, 35, 50)
TASKS = ("volume", "axion", "mori")
panels = defaultdict(list)
with (HERE / "wall_clock.csv").open() as f:
    for r in csv.DictReader(f):
        task, h = r["task"], int(r["h"])
        assert (int(r["polytopes"]), int(r["starts_per_polytope"]), int(r["runs"])) == (10, 2, 20)
        assert int(r["queries_per_run"]) == (500 if task == "mori" else 1000)
        mins = float(r["mean_minutes"])
        value = float(r["mean_best_objective"])
        assert math.isfinite(mins) and mins > 0 and math.isfinite(value)
        panels[task, h].append(dict(task=task, h=h, method=r["method"],
              runs=int(r["runs"]), queries_per_run=int(r["queries_per_run"]), minutes=mins, value=value,
              utility=-value if task=="mori" else value))
assert set(panels) == {(t,h) for t in TASKS for h in H}

def dominates(a,b):
    return (a["minutes"] <= b["minutes"] and a["utility"] >= b["utility"]
            and (a["minutes"] < b["minutes"] or a["utility"] > b["utility"]))

for key, records in panels.items():
    assert len(records)==len(METHODS) and {r["method"] for r in records}==set(METHODS)
    records.sort(key=lambda p:(p["minutes"],-p["utility"]))
    for r in records:
        better = [s["method"] for s in records if dominates(s,r)]
        r.update(frontier=not better, dominated_by=" | ".join(better))
    print(*key, [p["method"] for p in records if p["frontier"]])

with (HERE/"pareto_frontier.csv").open("w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=["task","h","method","runs","queries_per_run","minutes","value","frontier","dominated_by"], extrasaction="ignore",lineterminator="\n")
    w.writeheader()
    for t in TASKS:
        for h in H:
            w.writerows(panels[t,h])

# x-limits, x-ticks, y-limits and y-ticks. Reverse the Mori axis to keep the best direction upper left.
axes_spec = {
    ("volume",30): ((17.0,23.0), [17,18,19,20,21,22,23], (19.0,20.55), [19,19.5,20,20.5]),
    ("volume",35): ((25,34.5), [26,28,30,32,34], (23.20,24.25), [23.2,23.4,23.6,23.8,24,24.2]),
    ("volume",50): ((48,89), [50,60,70,80], (27.25,29.3), [27.5,28,28.5,29]),
    ("axion",30): ((20.3,28.9), [21,23,25,27], (-7.39,-6.78), [-7.3,-7.2,-7.1,-7,-6.9,-6.8]),
    ("axion",35): ((27.5,42), [28,32,36,40], (-8.21,-7.81), [-8.2,-8.1,-8,-7.9]),
    ("axion",50): ((66.5,81.5), [68,72,76,80], (-9.03,-8.455), [-9,-8.9,-8.8,-8.7,-8.6,-8.5]),
    ("mori",30): ((183,236), [185,195,205,215,225,235], (32.45,30.95), [31,31.4,31.8,32.2]),
    ("mori",35): ((27,35.3), [27,29,31,33,35], (37.10,35.6), [35.8,36.2,36.6,37]),
    ("mori",50): ((105.5,128), [106,111,116,121,126], (54.2,51.55), [52,52.5,53,53.5,54]),
}
labels=["Log volume", "Log axion decay\nconstant", "Mori ray count\n(reversed)"]
ink="#162D48"
muted="#485F76"
frontink="#3B5369"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#B7C4CF","axes.linewidth":.8,"pdf.fonttype":42,
    "text.color":ink, "axes.labelcolor":ink,
    "xtick.color":muted,"ytick.color":muted,"xtick.major.size":0,"ytick.major.size":0})
fig,axes=plt.subplots(3,3,figsize=(12.0,8.25))
fig.subplots_adjust(left=.097,right=.981,top=.88,bottom=.108,hspace=.354,wspace=.263)
legend=[Line2D([0],[0],ls="none",marker=mk,markerfacecolor=c,markeredgecolor=c,ms=8,label=name) for name,(c,mk) in METHODS.items()]
legend += [Line2D([0],[0],ls="-",lw=1.55,color=frontink,drawstyle="steps-post",marker="o",markerfacecolor=frontink,ms=6.2,label="Pareto frontier"),
           Line2D([0],[0],ls="none",marker="o",mec=frontink,mfc="white",mew=1.6,ms=8,label="Dominated")]
fig.legend(handles=legend,ncol=6,loc="center",bbox_to_anchor=(.502,.974),frameon=False,
           handlelength=1.5,handletextpad=.52,columnspacing=1.05,fontsize=12.3)
for i,t in enumerate(TASKS):
    for j,h in enumerate(H):
        ax=axes[i,j]
        if i==0:
            ax.set_title(r"$h = "+str(h)+"$",weight="bold",fontsize=15.1,pad=9)
        if j==0:
            ax.set_ylabel(labels[i],fontsize=12.6,weight="bold",labelpad=10)
            ax.yaxis.set_label_coords(-.223,.50)
        xlim,xticks,ylim,yticks=axes_spec[t,h]
        ax.set(xlim=xlim,ylim=ylim,xticks=xticks,yticks=yticks)
        ax.tick_params(axis="both",pad=5,labelsize=11.8)
        ax.set_axisbelow(True)
        ax.grid(True,color="#E0E8ED",lw=.65)
        records=panels[t,h]
        front=[p for p in records if p["frontier"]]
        xs=[p["minutes"] for p in front]+[xlim[1]]
        ys=[p["value"] for p in front]+[front[-1]["value"]]
        ax.fill_between(xs,ys,ylim[0],step="post",color="#EBF2F6",alpha=.65,lw=0,zorder=1)
        ax.step(xs,ys,where="post",color=frontink,lw=1.55,zorder=2)
        for k,p in enumerate(records):
            color,marker=METHODS[p["method"]]
            if p["frontier"]:
                face,edge,lw=color,"white",1.
            else:
                face,edge,lw="white",color,1.65
            gid=f"pt-{t}-{h}-{k}"
            ax.plot(p["minutes"],p["value"],marker=marker,ms=9.6 if marker in ["o","^"] else 6.75,
                mfc=face,mec=edge,mew=lw,zorder=4,linestyle="none",gid=gid)
fig.text(.529,.026,"Mean wall-clock time per run (minutes)",ha="center",weight="bold",fontsize=13.3)
fig.savefig(HERE/"pareto_frontier.pdf",metadata={"CreationDate":None})
plt.close(fig)
