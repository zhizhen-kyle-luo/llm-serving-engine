# behaviour error: replay (fp32 logs) counts vs live (bf16) counts for the persistent rules, same prompts and order
# usage: uv run python scripts/pilot_behaviour.py [wallclock dir] [log root]
import json, sys, numpy as np, torch
from pathlib import Path
from llm_serving_engine.cost import fit
from llm_serving_engine.summary import clean_rows
from llm_serving_engine.gate import totals
from llm_serving_engine.policies import CostAware, HFRefit
from llm_serving_engine.replay import replay, StaticThreshold
for path in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "data/pilot").glob("wallclock_*.json")):
    d = json.load(open(path)); n = len(d["prompts"])
    setup = path.stem[10:]
    cost = fit(clean_rows(json.load(open(path.with_name(path.name.replace("wallclock_", "cost_"))))["rows"]))
    c, p = cost["per_draft"] / cost["per_round"], cost["plain_per_token"] / cost["per_round"]
    by = {l["prompt"]: l for l in [torch.load(f, weights_only=True) for f in sorted(Path(sys.argv[2] if len(sys.argv) > 2 else "data/cluster/logs", setup.split("_",1)[1]).glob("*.pt"))]}
    logs = [by[q] for q in d["prompts"]]
    thr = [k for k in d["raw"] if k.startswith("threshold")][0]
    rules = {"cost-aware + skip": CostAware(c, full_info=False, plain_ratio=p, explore=0.02), "cost-aware": CostAware(c, full_info=False),
             thr: StaticThreshold(float(thr.split()[1])), "hf refit, persistent": HFRefit()}
    print("==", setup, "tokens logged", sum(len(l["gen"]) for l in logs), "live last pass", np.array(d["lengths"]["plain"]).reshape(-1, n)[-1].sum())
    for name, rule in rules.items():
        # persistent rules learn in the last pass's order (pilot files list prompts in that order already)
        order = d.get("orders", [list(range(n))])[-1]
        st = np.array([totals(replay(logs[i], 256, rule)) for i in order])
        live = [c for row in d["counts"][name] for c in (row if isinstance(row, list) else [row])][-n:]
        R = sum(x["rounds"] - x.get("skipped", 0) for x in live); D = sum(x["drafted"] for x in live); S = sum(x.get("skipped", 0) for x in live)
        Lr = np.array(d["lengths"][name]).reshape(-1, n)[-1].sum()
        print(f"  {name:22s} replay R {st[:,0].sum():5.0f} D {st[:,1].sum():5.0f} plain {st[:,3].sum():5.0f} | live R {R:5d} D {D:5d} skip {S:5d} len {Lr}")
