import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tangle import config as part1
from tangle import data
from tangle.paths import DATA
from untangle import config
from untangle.pairs import TYPE_NAMES
from untangle.paths import ANALYSIS

plt.switch_backend("Agg")

parser = argparse.ArgumentParser(description="what the clutter slots respond to, read as RULES section 14 fixed it before any slot was read")
parser.add_argument("results",type=Path,help="the results folder of the downloaded slot run")
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--dataset",default=config.DATASET)
args = parser.parse_args()

saved = np.load(args.results/"slots"/args.model/args.dataset/"slots.npz")
names = [str(v) for v in saved["versions"]]
folds = [int(f) for f in saved["folds"]]
base = [names.index(v) for v in config.SLOT_VERSIONS]
clutter_cat = lambda v:1+2*(v-1)
untouched_cat = lambda v:2+2*(v-1)
KINDS = ["specific","mixed","shared","inactive"]
CLUTTER = TYPE_NAMES.index("clutter")


def read(variant,fold_list):
    """The summed arrays of one autoencoder over the folds given"""
    keys = ["act_sum","fire","count","l1","base_sum","left_sum","squares"]
    return {k:sum(saved[f"{k}_{variant}_f{f}"] for f in fold_list) for k in keys}


def classify(r):
    """Active slots and their class from the version profile over the base versions"""
    cats = [clutter_cat(v) for v in base]
    a = r["act_sum"][:,cats]/r["count"][cats]
    rate = r["fire"][:,cats].sum(1)/r["count"][cats].sum()
    mass = r["act_sum"][:,cats].sum(1)
    active = rate>=config.SLOT_ACTIVE
    total = a.sum(1,keepdims=True)
    p = np.divide(a,total,out=np.zeros_like(a),where=total>0)
    top = p.max(1)
    kind = np.where(~active,"inactive",np.where(top>=config.SLOT_SPECIFIC,"specific",np.where(top<config.SLOT_SHARED,"shared","mixed")))
    return {"a":a,"rate":rate,"mass":mass,"active":active,"p":p,"top":top,"kind":kind,"best":p.argmax(1)}


def mass_share(c,kind):
    """The share of the mass of the active slots that sits in slots of one class"""
    return c["mass"][c["kind"]==kind].sum()/c["mass"][c["active"]].sum()


def reading(c):
    """RULES section 14 rule 4"""
    if mass_share(c,"specific")>=0.5:
        return "catalogue"
    if mass_share(c,"shared")>=0.5:
        return "shared"
    return "mixed"


def removed(r,v,t):
    """The share of the leak 1 - cos removed on the squares of one version and type"""
    return 1-(r["left_sum"][v,t]/r["squares"][v,t])/(r["base_sum"][v,t]/r["squares"][v,t])


lines = [f"# What the clutter slots respond to: {args.model} on {args.dataset}","",
         f"Partitioned autoencoders with the frozen settings, trained again on folds {folds} (full: every version; leave out: without "
         f"{' and '.join(config.HELD_OUT)}), read on the scenes each fold edits (RULES section 14). Slots are the {saved['decoder_full_f0'].shape[1]} clutter slots. "
         f"Base versions of the profile: {', '.join(config.SLOT_VERSIONS)}.",""]
csv_rows = []
classes = {}
for variant in ["full","lovo"]:
    for label,fold_list in [("pooled",folds)]+[(f"fold {f}",[f]) for f in folds]:
        classes[(variant,label)] = classify(read(variant,fold_list))

# primary reading
lines += ["## Primary reading: the full autoencoder (RULES section 14, rule 4)","",
          "| folds | active slots | type-specific | mixed | shared | mass in specific % | mass in shared % | reading |","|---|---|---|---|---|---|---|---|"]
readings = []
for label in ["pooled"]+[f"fold {f}" for f in folds]:
    c = classes[("full",label)]
    counts = {k:int((c["kind"]==k).sum()) for k in KINDS}
    word = reading(c)
    if label!="pooled":
        readings.append(word)
    lines.append(f"| {label} | {int(c['active'].sum())} | {counts['specific']} | {counts['mixed']} | {counts['shared']} | {100*mass_share(c,'specific'):.1f} | {100*mass_share(c,'shared'):.1f} | {word} |")
    csv_rows.append({"table":"primary","autoencoder":"full","folds":label,"active":int(c["active"].sum()),**{k:counts[k] for k in KINDS},
                     "mass_specific":mass_share(c,"specific"),"mass_shared":mass_share(c,"shared"),"reading":word})
stated = readings[0] if len(set(readings))==1 else "mixed"
lines += ["",f"**Stated reading (it must hold in every fold, otherwise mixed): {stated}.**",""]

# per version counts and rates on other squares
c = classes[("full","pooled")]
r = read("full",folds)
lines += ["## Type-specific slots per version (full autoencoder, pooled)","","| version | slots whose largest share is this version and is type-specific | mass of those slots % |","|---|---|---|"]
for i,v in enumerate(config.SLOT_VERSIONS):
    pick = (c["kind"]=="specific")&(c["best"]==i)
    lines.append(f"| {v} | {int(pick.sum())} | {100*c['mass'][pick].sum()/c['mass'][c['active']].sum():.1f} |")
lines.append("")
clean_rate = r["fire"][:,0]/r["count"][0]
lines += ["## Slots on clean and untouched squares (full autoencoder, pooled)","",
          "| squares | mean firing rate of the active slots % | active slots firing on at least 5% of these squares |","|---|---|---|",
          f"| clean picture, all squares | {100*clean_rate[c['active']].mean():.1f} | {int((clean_rate[c['active']]>=config.SLOT_ACTIVE).sum())} |"]
for v in base:
    rate = r["fire"][:,untouched_cat(v)]/r["count"][untouched_cat(v)]
    lines.append(f"| {names[v]}, untouched squares | {100*rate[c['active']].mean():.1f} | {int((rate[c['active']]>=config.SLOT_ACTIVE).sum())} |")
lines.append("")

# leak removed
lines += ["## Leak removed by the edit of section 10 (share of 1 − cos with the clean twin removed, pooled)","",
          "| version | squares | full autoencoder % | leave out autoencoder % |","|---|---|---|---|"]
r_full = read("full",folds)
r_lovo = read("lovo",folds)
for v in range(1,len(names)):
    for t in range(len(TYPE_NAMES)):
        a = removed(r_full,v,t)
        b = removed(r_lovo,v,t)
        lines.append(f"| {names[v]} | {TYPE_NAMES[t]} | {100*a:.1f} | {100*b:.1f} |")
        csv_rows.append({"table":"leak_removed","version":names[v],"square_type":TYPE_NAMES[t],"full":a,"lovo":b})
lines.append("")

# secondary reading
text = names.index("text_traps")
full_text = removed(r_full,text,CLUTTER)
lovo_text = removed(r_lovo,text,CLUTTER)
ratio = lovo_text/full_text
lines += ["## Secondary reading: the leave out autoencoder on the clutter squares of text_traps (RULES section 14, rule 6)","",
          f"Leak removed on text_traps clutter squares: leave out {100*lovo_text:.1f}%, full {100*full_text:.1f}%; ratio {ratio:.2f}. "
          f"**{'At most 0.5: the unseen clutter is mostly not captured by the slots.' if ratio<=0.5 else 'Above 0.5: it is captured, and the failure of section 13 is not a missing type.'}**",""]
csv_rows.append({"table":"secondary","version":"text_traps","full":full_text,"lovo":lovo_text,"ratio":ratio})
for label,fold_list in [(f"fold {f}",[f]) for f in folds]:
    a = removed(read("full",fold_list),text,CLUTTER)
    b = removed(read("lovo",fold_list),text,CLUTTER)
    lines.append(f"- {label}: leave out {100*b:.1f}%, full {100*a:.1f}%, ratio {b/a:.2f}")
lines.append("")

# the leave out autoencoder's own activity per clutter square
lines += ["## Mean total clutter-block activation per clutter square","","| version | full autoencoder | leave out autoencoder |","|---|---|---|"]
for v in range(1,len(names)):
    lines.append(f"| {names[v]} | {r_full['l1'][clutter_cat(v)]/r_full['count'][clutter_cat(v)]:.2f} | {r_lovo['l1'][clutter_cat(v)]/r_lovo['count'][clutter_cat(v)]:.2f} |")
    csv_rows.append({"table":"activation","version":names[v],"full":r_full["l1"][clutter_cat(v)]/r_full["count"][clutter_cat(v)],"lovo":r_lovo["l1"][clutter_cat(v)]/r_lovo["count"][clutter_cat(v)]})
lines += ["","## The leave out autoencoder's own slot classes (pooled)","","| active slots | type-specific | mixed | shared | mass in specific % | mass in shared % | reading |","|---|---|---|---|---|---|---|"]
d = classes[("lovo","pooled")]
counts = {k:int((d["kind"]==k).sum()) for k in KINDS}
lines.append(f"| {int(d['active'].sum())} | {counts['specific']} | {counts['mixed']} | {counts['shared']} | {100*mass_share(d,'specific'):.1f} | {100*mass_share(d,'shared'):.1f} | {reading(d)} |")
lines.append("")

# do the leave out directions contain the text directions of the full autoencoder
lines += ["## Closest leave out direction to each full-autoencoder slot (cosine of the decoder columns, same fold)","",
          "| fold | text-specific full slots | median closest cosine | other active full slots | median closest cosine |","|---|---|---|---|---|"]
for f in folds:
    cf = classes[("full",f"fold {f}")]
    cos = saved[f"decoder_full_f{f}"].T@saved[f"decoder_lovo_f{f}"]
    closest = cos.max(1)
    texty = (cf["kind"]=="specific")&(cf["best"]==config.SLOT_VERSIONS.index("text_traps"))
    others = cf["active"]&~texty
    lines.append(f"| {f} | {int(texty.sum())} | {np.median(closest[texty]) if texty.any() else float('nan'):.3f} | {int(others.sum())} | {np.median(closest[others]):.3f} |")
lines.append("")

# examples
rows = []
for variant in ["full","lovo"]:
    for f in folds:
        value = saved[f"best_val_{variant}_f{f}"]
        info = saved[f"best_info_{variant}_f{f}"]
        for slot in range(value.shape[1]):
            for rank in range(value.shape[0]):
                scene,version,token = (int(x) for x in info[rank,slot])
                rows.append({"autoencoder":variant,"fold":f,"slot":slot,"rank":rank+1,"activation":float(value[rank,slot]),
                             "image_id":f"obj_{scene:04d}_{names[version]}","scene_id":scene,"version":names[version],"square":token})
out = ANALYSIS/"stats"
out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(out/f"slots_top_squares_{args.model}_{args.dataset}.csv",index=False,lineterminator="\n")

# the squares of the twelve slots with the most mass in the full autoencoder, first fold
if (DATA/part1.DATASETS[args.dataset]["folder"]).exists():
    f = folds[0]
    c0 = classes[("full",f"fold {f}")]
    chosen = np.argsort(-c0["mass"])[:12]
    by_id = {(s["scene_id"],row["version"]):row for s in data.load_scenes(args.dataset) for row in s["rows"]}
    figure,axes = plt.subplots(len(chosen),5,figsize=(7.5,1.45*len(chosen)))
    value = saved[f"best_val_full_f{f}"]
    info = saved[f"best_info_full_f{f}"]
    for i,slot in enumerate(chosen):
        for rank in range(5):
            scene,version,token = (int(x) for x in info[rank,slot])
            image = data.load_image(args.dataset,by_id[(scene,names[version])])
            row,col = token//16,token%16
            axes[i,rank].imshow(image[row*32:row*32+32,col*32:col*32+32].repeat(3,0).repeat(3,1))
            axes[i,rank].set_xticks([])
            axes[i,rank].set_yticks([])
            axes[i,rank].set_title(f"{names[version].replace('_objects','')} {value[rank,slot]:.1f}",fontsize=6,pad=1)
        share = ", ".join(f"{p:.2f}" for p in c0["p"][slot])
        axes[i,0].set_ylabel(f"slot {slot}\n{c0['kind'][slot]}",rotation=0,ha="right",va="center",fontsize=7)
        axes[i,4].yaxis.set_label_position("right")
        axes[i,4].set_ylabel(f"profile {share}",rotation=0,ha="left",va="center",fontsize=6)
    figure.suptitle(f"Top five squares of the twelve slots with the most mass (full autoencoder, fold {f}); profile over {', '.join(config.SLOT_VERSIONS)}",fontsize=7)
    figure.tight_layout()
    figure.savefig(out/f"slots_{args.model}_{args.dataset}.png",dpi=160)

(out/f"slots_{args.model}_{args.dataset}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
pd.DataFrame(csv_rows).to_csv(out/f"slots_{args.model}_{args.dataset}.csv",index=False,lineterminator="\n")
print(f"slots {args.model} {args.dataset}: reading {stated}, leave out removes {100*lovo_text:.1f}% against {100*full_text:.1f}% on text clutter squares (ratio {ratio:.2f})")
