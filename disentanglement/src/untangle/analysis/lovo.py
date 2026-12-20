import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tangle.analysis.common import boot_ratio
from tangle.analysis.common import fmt
from tangle.analysis.common import load_swap
from tangle.analysis.common import scene_resamples
from untangle import config
from untangle.analysis.compare import compare
from untangle.analysis.compare import flat
from untangle.analysis.compare import markdown
from untangle.analysis.compare import wide
from untangle.paths import ANALYSIS

parser = argparse.ArgumentParser(description="the leave out run: does the clutter slot edit work on clutter its autoencoder never saw")
parser.add_argument("results",type=Path,help="the results folder of the downloaded leave out run")
parser.add_argument("--test",type=Path,required=True,help="the results folder of the stage 4 test run whose editors saw every version")
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--dataset",default=config.DATASET)
args = parser.parse_args()


def transfer(frame,name):
    """The leave out gain over A as a share of the test's gain over its own A on the same pictures"""
    scenes = np.sort(frame["scene_id"].unique())
    index = np.searchsorted(scenes,frame["scene_id"].to_numpy())
    per_scene = lambda values:np.bincount(index,weights=np.asarray(values,dtype=float),minlength=len(scenes))
    ours = per_scene(frame[name].astype(float)-frame["cluttered"].astype(float))
    theirs = per_scene(frame[f"test_{name}"]-frame["test_cluttered"])
    return boot_ratio(ours,theirs,scene_resamples(scenes))


table = load_swap(args.results/"eval"/args.model/args.dataset/"lovo")
spec = {kind:[name for batch in batches for name in batch] for kind,batches in config.EVAL_ROWS["lovo"].items()}
cluttered = wide(table[table["version"]!="clean"])
clean = wide(table[table["version"]=="clean"])
# the test's rows of the same pictures come from editors trained on every version and are read against the test's own A
before = wide(load_swap(args.test/"eval"/args.model/args.dataset/"test")).set_index("image_id")
for name in ["cluttered","sae","mlp"]:
    cluttered[f"test_{name}"] = cluttered["image_id"].map(before[name]).astype(float)
    cluttered[f"test_{name}_lp"] = cluttered["image_id"].map(before[name+"_lp"])
assert cluttered[[f"test_{n}" for n in ["cluttered","sae","mlp"]]].notna().all().all(),"every picture needs its rows from the test"
held = config.HELD_OUT
seen = [v for v in dict.fromkeys(cluttered["version"]) if v not in held]
# text traps is the clutter that no training picture holds in any form
primary = "text_traps"
lines = [f"# Leave one version out: {args.model} on {args.dataset}","",
         f"{len(cluttered)} cluttered and {len(clean)} clean pictures from {cluttered['scene_id'].nunique()} scenes, every scene outside validation "
         f"edited once by editors trained on the other {config.FOLDS-1} folds without {' and '.join(held)}. "
         "A is the plain cluttered picture and D the plain clean one. Ranges: 95%, 10,000 bootstrap resamples over scenes.",""]
csv_rows = []

# the primary test and the required comparison on the held out text traps
c = cluttered[cluttered["version"]==primary]
result = compare(c,spec["cluttered"],"cluttered",top="clean")
sae = next(r for r in result if r["run"]=="sae")
against = compare(c,["sae"],"sae_random")[0]
success = sae["share"][1]>0
beats_random = against["minus_base"][1]>0
if success and beats_random:
    reading = "The clutter slots carry over to a kind of clutter they never saw."
elif success:
    reading = "Edits help on the unseen clutter, but not through the clutter slots."
else:
    reading = "The clutter slots do not carry over; they are specific to the clutter they were trained on."
lines += ["## Primary test (RULES section 13, fixed before any leave out data)","",
          f"Gap closed on the {len(c)} {primary} pictures by the SAE trained without them: **{fmt(*sae['share'])}%**; accuracy "
          f"{fmt(*sae['accuracy'])}% against A {fmt(*next(r for r in result if r['run']=='nothing')['accuracy'])}%. "
          f"Success needs the range above 0: **{'success' if success else 'not shown'}**.","",
          f"Against its norm matched random edit: {fmt(*against['minus_base'])} points (log p {fmt(*against['logp_minus_base'],scale=1,digits=2)} nats), "
          f"range above 0: **{'yes' if beats_random else 'no'}**.","",
          f"**Reading: {reading}**",""]
csv_rows += flat([against],pictures="cluttered",version=primary,base="sae minus sae_random")

# how much of the gain of the editors that saw every version is kept
groups = [(v,cluttered[cluttered["version"]==v]) for v in held]+[("held out pooled",cluttered[cluttered["version"].isin(held)])]
groups += [(v,cluttered[cluttered["version"]==v]) for v in seen]
lines += ["## Transfer: the leave out gain as a share of the test's gain on the same pictures","",
          "The test's editors were trained on every version (Kaggle version 26). Each run is read against its own plain cluttered row.","",
          "| pictures | leave out sae gain (points) | test sae gain (points) | sae keeps % | leave out mlp gain (points) | test mlp gain (points) | mlp keeps % |",
          "|---|---|---|---|---|---|---|"]
for label,c in groups:
    cells = []
    for name in ["sae","mlp"]:
        keeps = transfer(c,name)
        cells += [fmt(*compare(c,[name],"cluttered")[0]["minus_base"]),fmt(*compare(c,[f"test_{name}"],"test_cluttered")[0]["minus_base"]),fmt(*keeps)]
        csv_rows.append({"pictures":"cluttered","version":label,"base":"share of the test's gain","run":name,"share":keeps[0],"share_low":keeps[1],"share_high":keeps[2]})
    lines.append(f"| {label} | "+" | ".join(cells)+" |")
lines.append("")

# whether the sparse edit carries over better than the dense one
c = cluttered[cluttered["version"]==primary]
versus = compare(c,["sae"],"mlp")[0]
word = "better than" if versus["minus_base"][1]>0 else ("worse than" if versus["minus_base"][2]<0 else "about as well as")
lines += [f"## The sparse edit against the dense one on {primary}","",
          f"Leave out SAE minus leave out MLP: {fmt(*versus['minus_base'])} points (log p {fmt(*versus['logp_minus_base'],scale=1,digits=2)} nats). "
          f"The sparse edit carries over {word} the dense one.",""]
csv_rows += flat([versus],pictures="cluttered",version=primary,base="sae minus mlp")

for label,c in [("all four pooled",cluttered)]+groups:
    result = compare(c,spec["cluttered"],"cluttered",top="clean")
    lines += [f"## Cluttered pictures, {label} (exact McNemar against A)",""]+markdown(result,"A",share=True)+[""]
    csv_rows += flat(result,pictures="cluttered",version=label,base="A")

# clean pictures are set against the 2 point rule of section 4 without changing the reading
result = compare(clean,spec["clean"],"clean")
lines += ["## Clean pictures (against section 4's 2 point rule, which does not change the reading here)",""]+markdown(result,"plain clean")+[""]
for name in ["sae","mlp"]:
    drop = next(r for r in result if r["run"]==name)["minus_base"]
    lines.append(f"- {name}: drop {fmt(-drop[0],-drop[2],-drop[1])} points, upper end below 2 points: {'yes' if -drop[1]<0.02 else 'no'}")
lines.append("")
csv_rows += flat(result,pictures="clean",version="clean",base="plain clean")

# accuracy per fold shows whether one fold carries the result
lines += ["## Per fold (cluttered pictures)","",f"| fold | scenes | A % | D % | sae % | mlp % | sae share of the gap on {primary} % |","|---|---|---|---|---|---|---|"]
folds_of = cluttered["image_id"].map(table.drop_duplicates("image_id").set_index("image_id")["fold"])
for fold in sorted(folds_of.unique()):
    c = cluttered[folds_of==fold]
    t = c[c["version"]==primary]
    gap = (t["sae"].astype(float)-t["cluttered"].astype(float)).sum()/(t["clean"].astype(float)-t["cluttered"].astype(float)).sum()
    lines.append(f"| {fold} | {c['scene_id'].nunique()} | {100*c['cluttered'].astype(float).mean():.1f} | {100*c['clean'].astype(float).mean():.1f} | "
                 f"{100*c['sae'].astype(float).mean():.1f} | {100*c['mlp'].astype(float).mean():.1f} | {100*gap:.1f} |")
lines.append("")

# the editors each fold trained, with the quiet number reported only
lines += ["## Editors trained per fold (validation numbers, reported only)","",
          "| fold | training scenes | training versions | training pairs | SAE epochs | SAE mean edit on clean tokens (quiet below) | quiet | SAE clutter active on clean % | MLP leak loss |",
          "|---|---|---|---|---|---|---|---|---|"]
root = args.results/"editors"/args.model/args.dataset/"lovo"
for fold in range(config.FOLDS):
    p = json.loads((root/f"fold{fold}"/"partitioned.json").read_text(encoding="utf-8"))
    cheap = json.loads((root/f"fold{fold}"/"cheap.json").read_text(encoding="utf-8"))
    lines.append(f"| {fold} | {len(p['train_scenes'])} | {', '.join(p['versions'])} | {p['train_pairs']:,} | {p['epochs']} | "
                 f"{p['clean_edit_alpha']:.4g} ({p['quiet_limit']:.4g}) | {'yes' if p['quiet'] else 'no'} | {100*p['clutter_active_clean']:.1f} | {cheap['mlp_val_leak_loss']:.4f} |")
lines.append("")

out = ANALYSIS/"stats"
out.mkdir(parents=True,exist_ok=True)
(out/f"lovo_{args.model}_{args.dataset}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
pd.DataFrame(csv_rows).to_csv(out/f"lovo_{args.model}_{args.dataset}.csv",index=False,lineterminator="\n")
print(f"lovo {args.model} {args.dataset}: gap closed on {primary} {fmt(*sae['share'])}% ({'success' if success else 'not shown'}), {reading}")
