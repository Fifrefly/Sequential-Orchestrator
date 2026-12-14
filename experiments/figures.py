"""Figures for the course report. Differences in accuracy are percentage points."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .boundaries import price_rows
from .model import Config
from .plots import read
from pathlib import Path

BLUE, RED, GREEN, INK = "#0072B2", "#D55E00", "#009E73", "#19324a"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f0f7fb", "#69b9de", "#004f80"])
DIVERGING = LinearSegmentedColormap.from_list("contrast", [RED, "#fcf9f4", BLUE])


def save(root, name, fig):
    target = root / "figures"
    target.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(target/f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.10,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def adaptation(root):
    r = read(root,"adaptation")
    fig, axes = plt.subplots(1,3, figsize=(11,3.9),layout="constrained")
    for ax, key, title in zip(axes, ("adapt","lookahead","vs_L"),
                              ("DP vs. fixed order + stopping", "DP vs. greedy", "DP vs. large model")):
        a = np.full((6,5),np.nan)
        for x in r:
            if x[key]:
                a[int(x["M"])-1,int(x["C"])-2] = 100*float(x[key])
        norm = TwoSlopeNorm(vmin=-15,vcenter=0,vmax=4) if key == "vs_L" else plt.Normalize(0,18)
        im = ax.imshow(a, origin="lower", norm=norm, aspect="auto",
                       cmap=DIVERGING if key == "vs_L" else SEQUENTIAL)
        ax.set(xticks=range(5),xticklabels=range(2,7),yticks=range(6),yticklabels=range(1,7),
               xlabel="Compute cap C", title=title, facecolor="#e3e7eb")
        for (i,j), v in np.ndenumerate(a):
            text = "N/A" if np.isnan(v) else ("0" if abs(v)<1e-9 else f"{v:+.2f}")
            ax.text(j,i,text,ha="center",va="center",fontsize=9,
                    color="white" if norm(v)>.77 or (key=="vs_L" and norm(v)<.15) else INK)
        ax.set_xlabel("Compute cap C")
    axes[0].set_ylabel("Communication cap M")
    save(root,"E2_adaptive_gains",fig)


def horizons(root):
    rows = read(root,"horizons")
    fig, axes = plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    for ax,field,label in zip(axes,("gain_horizon","gain_fourth","gain_verify"),
                               ("Four vs. two calls","Fourth call vs. three","Verification vs. none")):
        z = np.zeros((11,9))
        for r in rows:
            if r["M"]=="5":
                z[round(10*float(r["g"])),round(40*float(r["h"]))] = 100*float(r[field])
        im = ax.imshow(z,origin="lower",aspect="auto",cmap=SEQUENTIAL,vmin=0)
        fig.colorbar(im,ax=ax,shrink=.87,label="pp")
        ax.set(xticks=range(0,9,2),xticklabels=["0",".05",".10",".15",".20"],
               yticks=range(0,11,2),yticklabels=np.round(np.arange(0,1.01,.2),1),
               xlabel="Specialization h",title=label)
        ax.scatter(4,3,facecolors="none",edgecolors=RED,s=65,linewidths=1.6)
    axes[0].set_ylabel("Shared error strength g")
    save(root,"E6_horizon",fig)


def learning(root,suite):
    rows = [r for r in read(root,suite+"_common") if r["cohort"]=="all"]
    pts = list(dict.fromkeys(r["point"] for r in rows))
    names = {"default":"Default","h010":"h = .10","p08":"p = .8","M2":"M = 2",
             "g1":"g = 1","price010":"Price = .10"}
    fig,axes = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    methods = ["accuracy","efficient","utility"] if suite=="E7" else ["accuracy","utility"]
    for ax,field,title in zip(axes,("accuracy","utility"),("Accuracy (%)","Utility at common prices")):
        for j,method in enumerate(methods):
            subset = [r for r in rows if r["method"]==method]
            ax.scatter([float(r[field])*(100 if field=="accuracy" else 1) for r in subset],
                       [pts.index(r["point"])+(j-(len(methods)-1)/2)*.21 for r in subset],
                       color={"accuracy":BLUE,"efficient":GREEN,"utility":RED}[method],
                       marker=("o","s","^")[j],s=42,
                       label={"accuracy":"Accuracy","utility":"Utility","efficient":"Cost tie-break"}[method])
        ax.set(yticks=range(len(pts)),yticklabels=[names[p] for p in pts],xlabel=title)
        ax.set_ylim(len(pts)-.5,-.5)
        ax.grid(alpha=.18)
    axes[0].legend(loc="lower center",bbox_to_anchor=(1.06,1),ncols=3,frameon=False)
    save(root,suite+"_objectives",fig)
    if suite != "E7":
        return
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    default = [r for r in read(root,"E7_resources") if r["point"]=="default"]
    for j,(method,label,color) in enumerate(zip(methods,("Accuracy","Cost tie-break","Utility"),(BLUE,GREEN,RED))):
        members = [r for r in default if r["method"]==method]
        a.scatter([.01*float(r["compute"])+.02*float(r["communication"]) for r in members],
                  [100*float(r["accuracy"]) for r in members],marker=("o","s","^")[j],s=60,
                  color=color,alpha=.56,label=label)
    a.scatter([.09,.06],[92.1,90],color=INK,marker="x",s=76)
    a.text(.09,91.84,"DP",ha="center")
    a.text(.06,90.18,"L",ha="center")
    a.set(xlabel="Mean resource penalty",ylabel="Accuracy (%)",title="Default environment",ylim=(89.7,92.5))
    a.legend(frameon=False,fontsize=9,loc="lower right")
    r = [x for x in rows if x["method"]=="accuracy"]
    start=np.zeros(len(r))
    for field,color,label in (("terminal_loss",RED,"Final prediction"),("decision_loss",BLUE,"Other decisions"),
                              ("cost_gap",GREEN,"Extra cost")):
        x=100*np.array([float(v[field]) for v in r])
        b.barh(range(len(r)),x,left=start,color=color,label=label,height=.5)
        start+=x
    b.set(yticks=range(len(r)),yticklabels=[names[v["point"]] for v in r],
          xlabel="Common utility gap × 100",title="Accuracy training vs. accuracy DP",ylim=(3.5,-1.35))
    b.legend(frameon=False,fontsize=8,loc="upper center",ncols=3,columnspacing=.9,handlelength=1)
    save(root,"E7_resource_loss",fig)


def asymmetry(root):
    rows=read(root,"asymmetry")
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for ax,p in zip(axes,("0.5","0.8")):
        for field,label,marker,color in (("dp","Adaptive","o",BLUE),("fixed_early","Fixed + stop","s",RED),
                                         ("single","Single expert","^",GREEN)):
            r=[x for x in rows if x["prior"]==p and x["h"]=="0.2" and x["M"]=="3"]
            ax.plot([float(x["delta"]) for x in r],[100*float(x[field]) for x in r],marker=marker,
                    color=color,lw=1.9,label=label,ls="--" if field=="single" else "-")
        ax.axhline(90,ls=":",color=INK,lw=1.2,label="Large model")
        ax.set(xticks=[0,.025,.05],ylim=(73,97),xlabel="Ability offset δ",title=f"Prior p = {p}")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="lower center",bbox_to_anchor=(1.06,1.12),ncols=4,frameon=False,fontsize=9)
    save(root,"E8_asymmetry",fig)


def prices(root):
    base=Config.read(Path(__file__).resolve().parents[1]/"configs/base.json")
    points=list(price_rows(base))
    fig, ax=plt.subplots(figsize=(6.5,3.1),layout="constrained")
    ax.plot([r["price"] for r in points[:6]],[r["gain"] for r in points[:6]],color=BLUE,lw=2)
    ax.scatter([.02],[-.009],color=RED,zorder=3)
    ax.axhline(0,color=INK,ls=":",lw=1)
    ax.axvline(.0155,color=INK,ls="--",lw=1)
    ax.text(.015,.018,"Tie at 0.0155",ha="right")
    ax.set(xlabel="Communication price",ylabel="Optimal utility minus L",xticks=[0,.005,.01,.0155,.02])
    save(root,"E4_price_threshold",fig)
