"""Build the held-out test prompt set (40 per domain) from public datasets, with a fixed seed.

Sources: HumanEval (MIT) for code, GSM8K test split (MIT) for math, Dolly 15k (CC-BY-SA 3.0)
open_qa and general_qa for chat and creative_writing for creative. None of these were seen while
designing the rules, which were tuned only on prompts/gate.json.
"""

import json
import random
import urllib.request

from huggingface_hub import hf_hub_download

PER_DOMAIN = 40


def rows(dataset, config, split, total):
    out = []
    for offset in range(0, total, 100):
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100"
        out += [r["row"] for r in json.load(urllib.request.urlopen(url, timeout=60))["rows"]]
    return out


def main():
    rng = random.Random(1234)
    code = rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
    math = rows("openai/gsm8k", "main", "test", 1319)
    dolly = [json.loads(line) for line in open(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset"))]
    # instructions that depend on a reference passage are left out so every prompt stands alone
    chat = [d for d in dolly if d["category"] in ("open_qa", "general_qa") and not d["context"].strip()]
    creative = [d for d in dolly if d["category"] == "creative_writing" and not d["context"].strip()]
    prompts = {
        "code": ["Complete this Python function.\n\n" + r["prompt"] for r in rng.sample(code, PER_DOMAIN)],
        "math": ["Solve this problem step by step.\n\n" + r["question"] for r in rng.sample(math, PER_DOMAIN)],
        "chat": [d["instruction"] for d in rng.sample(chat, PER_DOMAIN)],
        "creative": [d["instruction"] for d in rng.sample(creative, PER_DOMAIN)],
    }
    json.dump(prompts, open("prompts/test.json", "w"), indent=1)
    print({k: len(v) for k, v in prompts.items()})


if __name__ == "__main__":
    main()
