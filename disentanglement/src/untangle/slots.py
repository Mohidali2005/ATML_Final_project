import json
import time

import numpy as np
import torch

from tangle import work
from tangle import records
from untangle import config
from untangle import sae as autoencoder
from untangle.mechanism import one_minus_cos
from untangle.pairs import TYPE_NAMES
from untangle.pairs import load_acts
from untangle.paths import ACTS
from untangle.paths import EDITORS
from untangle.paths import SLOTS
from untangle.split import folds

# the squares that activate each slot most are kept as examples
TOP = 5
CLUTTER = TYPE_NAMES.index("clutter")


def categories(versions):
    """Number of square categories: the clean picture and the clutter squares and untouched squares of each cluttered version"""
    return 1+2*(versions-1)


if __name__=="__main__":
    args = work.worker_args("read what every clutter slot of the saved autoencoders responds to on the squares of the scenes its fold edits")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer = config.FROZEN["layer"]
    acts = load_acts(ACTS/args.model/args.dataset,layer)
    names = [str(v) for v in acts["versions"][0]]
    assert names[0]=="clean" and all(config.SLOT_VERSIONS.count(v)==1 for v in config.SLOT_VERSIONS) and set(config.SLOT_VERSIONS)<=set(names)
    fold_of = folds()
    ids = np.array([int(s) for s in acts["scene_id"]])
    kinds = [("full","crossfit"),("lovo","lovo")]
    out = {"versions":np.array(names),"folds":np.array(config.SLOT_FOLDS)}
    base = [names.index(v) for v in config.SLOT_VERSIONS]
    for variant,folder in kinds:
        for fold in config.SLOT_FOLDS:
            where = EDITORS/args.model/args.dataset/folder/f"fold{fold}"
            fit = json.loads((where/"partitioned.json").read_text(encoding="utf-8"))
            sae,state = autoencoder.load(where/"sae.pt")
            sae.to(device)
            mean = state["mean"].to(device)
            scale = state["scale"]
            edit = autoencoder.SlotEdit(sae,mean,scale,autoencoder.clutter_slots(sae),config.FROZEN["alpha"])
            test = np.flatnonzero([fold_of[int(s)]==fold for s in ids])
            tag = f"{variant}_f{fold}"
            # an autoencoder must be read only on scenes it never trained on and the leave out one never saw a held out version
            out[f"overlap_{tag}"] = np.array(len(set(ids[test].tolist())&set(fit["train_scenes"])))
            out[f"held_out_seen_{tag}"] = np.array(len(set(fit["versions"])&set(config.HELD_OUT)))
            columns = sae.decoder[:,sae.task:].detach().float()
            out[f"decoder_{tag}"] = columns.cpu().numpy()
            out[f"decoder_norm_{tag}"] = columns.norm(dim=0).cpu().numpy()
            cats = categories(len(names))
            act_sum = np.zeros((sae.clutter,cats))
            fire = np.zeros((sae.clutter,cats))
            count = np.zeros(cats)
            l1 = np.zeros(cats)
            base_sum = np.zeros((len(names),len(TYPE_NAMES)))
            left_sum = np.zeros((len(names),len(TYPE_NAMES)))
            squares = np.zeros((len(names),len(TYPE_NAMES)))
            best_val = np.full((TOP,sae.clutter),-1.0)
            best_info = np.zeros((TOP,sae.clutter,3),np.int64)
            nonfinite = 0
            for p in test:
                scene = int(ids[p])
                h = torch.from_numpy(acts["h"][p]).to(device)
                types = torch.from_numpy(acts["types"][p].astype(np.int64)).to(device)
                with torch.no_grad():
                    x = (h.float().reshape(-1,h.shape[-1])-mean)*scale
                    _,code,_ = sae.codes(x)
                    code = code.reshape(len(names),h.shape[1],-1)
                    nonfinite += int((~torch.isfinite(code)).sum())
                    # the clean picture counts every square and a cluttered one its clutter squares and untouched squares apart
                    groups = [(0,torch.ones_like(types[0],dtype=torch.bool))]
                    for v in range(1,len(names)):
                        groups += [(1+2*(v-1),types[v]==CLUTTER),(2+2*(v-1),types[v]!=CLUTTER)]
                    for cat,mask in groups:
                        v = 0 if cat==0 else (cat-1)//2+1
                        picked = code[v][mask].cpu().numpy().astype(np.float64)
                        act_sum[:,cat] += picked.sum(0)
                        fire[:,cat] += (picked>0).sum(0)
                        count[cat] += len(picked)
                        l1[cat] += picked.sum()
                    clean = h[0]
                    for v in range(len(names)):
                        edited = edit(h[v],clean)
                        before = one_minus_cos(h[v],clean).cpu().numpy()
                        after = one_minus_cos(edited,clean).cpu().numpy()
                        kind = types[v].cpu().numpy()
                        for t in range(len(TYPE_NAMES)):
                            pick = kind==t
                            base_sum[v,t] += before[pick].sum()
                            left_sum[v,t] += after[pick].sum()
                            squares[v,t] += pick.sum()
                    # the squares of the base versions that activate each slot most
                    stack = torch.stack([code[v].masked_fill((types[v]!=CLUTTER).unsqueeze(1),-1.0) for v in base]).reshape(-1,sae.clutter)
                    top = stack.topk(TOP,dim=0)
                    value = np.concatenate([best_val,top.values.cpu().numpy()])
                    info = np.concatenate([best_info,np.stack([np.full(top.indices.shape,scene),np.array(base)[(top.indices//h.shape[1]).cpu().numpy()],(top.indices%h.shape[1]).cpu().numpy()],-1)])
                    keep = np.argsort(-value,axis=0)[:TOP]
                    best_val = np.take_along_axis(value,keep,0)
                    best_info = np.take_along_axis(info,keep[...,None],0)
            out[f"act_sum_{tag}"] = act_sum
            out[f"fire_{tag}"] = fire
            out[f"count_{tag}"] = count
            out[f"l1_{tag}"] = l1
            out[f"base_sum_{tag}"] = base_sum
            out[f"left_sum_{tag}"] = left_sum
            out[f"squares_{tag}"] = squares
            out[f"best_val_{tag}"] = best_val
            out[f"best_info_{tag}"] = best_info
            out[f"nonfinite_{tag}"] = np.array(nonfinite)
            print(f"slots {variant} fold {fold}: {len(test)} scenes read ({(time.time()-started)/60:.1f} min)")
    records.write_npz(SLOTS/args.model/args.dataset/"slots.npz",out)
    print(f"slots {args.model} {args.dataset}: done in {(time.time()-started)/60:.1f} min")
