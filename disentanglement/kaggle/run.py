import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kaggle_secrets import UserSecretsClient

# a probe runs one stage on two scenes and a full mode runs it on every scene
# MODEL is qwen4b for the main study and gemma4e4b for the replication, which starts with layersweepprobe and layersweep
MODEL = "qwen4b"
MODE = "slotsprobe"
COMMIT = "8871f012d42c2658799e252f0ceb7c69c1e46bff"
REPO = "https://github.com/Mohidali2005/ATML_Final_project.git"
INSTALL = ["transformers==5.22.1"]
CODE = Path("/tmp/code")
RESULTS = Path("/kaggle/working/results")
MODELS = Path("/tmp/tangle_models")
DATA = Path("/tmp/tangle_data")
# the activations are too large to download so they stay in the session
ACTS = Path("/tmp/untangle_acts")
# a results folder of an earlier run attached as a dataset makes this run continue from it
RESUME = Path("/kaggle/input/untangle-partial/results")
MODES = {
    # gemma's layer sweep runs on validation scenes only and the first four scenes hold one of them
    "layersweepprobe":{"scenes":"4","chunk":"1","stages":["layersweep"]},
    "layersweep":{"scenes":"0","chunk":"20","stages":["layersweep"]},
    "ceilingprobe":{"scenes":"2","chunk":"1","stages":["ceiling"]},
    "ceiling":{"scenes":"0","chunk":"20","stages":["ceiling"]},
    # four scenes so the probe has training scenes and one validation scene
    "editorsprobe":{"scenes":"4","chunk":"1","stages":["acts","fit","evaluate"]},
    "editors":{"scenes":"0","chunk":"20","stages":["acts","fit","evaluate"]},
    "saeprobe":{"scenes":"4","chunk":"1","stages":["acts","fitsae","choose","attrib","rank","ablate","sweep"]},
    "sae":{"scenes":"0","chunk":"20","stages":["acts","fitsae","choose","attrib","rank","ablate","sweep"]},
    # six scenes give every fold one scene to edit and four to train on with one validation scene
    "testprobe":{"scenes":"6","chunk":"1","stages":["acts","crossfit","mechanism","test"]},
    "test":{"scenes":"0","chunk":"20","stages":["acts","crossfit","mechanism","test"]},
    # the leave out run of RULES section 13 with the same six scene probe as the test
    "lovoprobe":{"scenes":"6","chunk":"1","stages":["acts","lovofit","lovo"]},
    "lovo":{"scenes":"0","chunk":"20","stages":["acts","lovofit","lovo"]},
    # the slot analysis of RULES section 14 with a six scene probe that gives each of the two folds one scene to read
    "slotsprobe":{"scenes":"6","chunk":"1","stages":["acts","slotfit","slotfitlovo","slots"]},
    "slots":{"scenes":"0","chunk":"20","stages":["acts","slotfit","slotfitlovo","slots"]},
}


def shell(command):
    """Run a shell command and return its output as text"""
    return subprocess.run(command,shell=True,capture_output=True,text=True,executable="/bin/bash").stdout.strip()


hf_token = UserSecretsClient().get_secret("HF_TOKEN")
# the repo is public so it is cloned without a github token
subprocess.run(["git","clone","--quiet",REPO,str(CODE)],check=True)
subprocess.run(["git","-C",str(CODE),"checkout","--quiet","--detach",COMMIT],check=True)
head = subprocess.run(["git","-C",str(CODE),"rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip()
assert head==COMMIT,f"checked out {head} instead of {COMMIT}"
print(f"code at commit {head}")

start = time.time()
subprocess.run([sys.executable,"-m","pip","install","--quiet",*INSTALL],check=True)
print(f"installed packages in {(time.time()-start)/60:.1f} min")

RESULTS.mkdir(parents=True,exist_ok=True)
if RESUME.exists():
    shutil.copytree(RESUME,RESULTS,dirs_exist_ok=True)
    print(f"continuing from {RESUME}")
(RESULTS/"environment.json").write_text(json.dumps({
    "model":MODEL,
    "mode":MODE,
    "commit":COMMIT,
    "started":time.strftime("%Y-%m-%d %H:%M:%S"),
    "gpus":shell("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
    "packages":shell("pip list 2>/dev/null | grep -i -E '^(torch|torchvision|transformers|tokenizers|huggingface.hub|accelerate|safetensors|numpy|pillow) '"),
    "python":sys.version,
},indent=1),encoding="utf-8")

mode = MODES[MODE]
env = dict(os.environ,
    PYTHONPATH=f"{CODE/'entanglement'/'src'}:{CODE/'datasets'}:{CODE/'disentanglement'/'src'}",
    TANGLE_RESULTS=str(RESULTS),TANGLE_MODELS=str(MODELS),TANGLE_DATA=str(DATA),UNTANGLE_ACTS=str(ACTS),
    TANGLE_SCENES=mode["scenes"],TANGLE_CHUNK=mode["chunk"],HF_TOKEN=hf_token,UNTANGLE_MODEL=MODEL)
subprocess.run([sys.executable,"-m","untangle.run_all","--model",MODEL,"--stages",*mode["stages"]],env=env,check=True)
