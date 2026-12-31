"""Write the four workflows to compare. All come from the pull request's ltx-2.5-extend.json, with fixed
seeds that bloomery-swap leaves alone, because they come from nodes 90 and 91."""
import copy, json, os
here = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(here + "/../crates/bloomery-swap/workflows/ltx-2.5-extend.json"))

def node(kind, title, **inputs): return {"inputs": inputs, "class_type": kind, "_meta": {"title": title}}

both = copy.deepcopy(base)  # as guided, but only the last 0.5 s of old sound is held
both["58"] = node("ComfyMathExpression", "Pin 0.5 seconds of the old sound", expression="min(a, max(1, round(a * 0.5 / b)))",
                  **{"values.a": ["30", 1], "values.b": ["24", 0]})
both["59"] = node("ComfyMathExpression", "The sound before that is made anew and cut off", expression="a - b",
                  **{"values.a": ["30", 1], "values.b": ["58", 1]})
both["60"] = node("SolidMask", "1: make anew", value=1, width=1, height=["30", 1])
both["32"] = node("SolidMask", "0: keep", value=0, width=1, height=["58", 1])
both["61"] = node("MaskComposite", "Anew, then keep up to the joint", destination=["60", 0], source=["32", 0], x=0,
                  y=["59", 1], operation="multiply")
both["33"]["inputs"]["mask"] = ["61", 0]

for seed in (101, 202):
    for name, d in (("guided", base), ("both", both)):
        d = copy.deepcopy(d)
        for number, passes, value in (("90", "37", seed), ("91", "46", seed + 1)):
            d[number] = node("PrimitiveInt", "Fixed seed", value=value)
            d[passes]["inputs"]["noise_seed"] = [number, 0]
        json.dump(d, open(f"{here}/{name}-{seed}.json", "w"), indent=2)
        print(f"{here}/{name}-{seed}.json")
