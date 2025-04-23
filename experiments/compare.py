# compare.py
import json, pandas as pd

# load yours
xk = json.load(open("compare_results/xk/benchmark_results.json"))
# load theirs
zk = json.load(open("compare_results/zkcnn/results.json"))

def fix_xk(m):
    a = xk[m]["average"]
    return {
      "model": f"ZK‑MONet‑{m.capitalize()}",
      "inf":   a.get("inference_time", None),
      "r1cs":  a.get("r1cs_generation_time", None),
      "prove": a.get("proving_time", None),
      "verify":a.get("verification_time", None),
    }

# adjust their keys to match your JSON structure:
def fix_zk(m):
    a = zk[m]["average"]
    return {
      "model": m,
      "inf":    a.get("inference_time", None),
      "r1cs":   a.get("r1cs_generation_time", None),
      "prove":  a.get("proving_time", None),
      "verify": a.get("verification_time", None),
    }

rows = []
for m in ("tiny","small"):
    rows.append(fix_xk(m))

for m in zk:
    rows.append(fix_zk(m))

df = pd.DataFrame(rows)
print(df.to_markdown(index=False, floatfmt=".4f"))