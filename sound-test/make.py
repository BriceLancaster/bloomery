"""Write the workflows to compare. All come from the pull request's ltx-2.5-extend.json, with fixed
seeds that bloomery-swap leaves alone, because they come from nodes 90 and 91."""
import copy, json, os
here = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(here + "/../crates/bloomery-swap/workflows/ltx-2.5-extend.json"))
OLD_NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"

def variant(seconds, guided, colors=False):
    d = copy.deepcopy(base)
    d["58"]["inputs"]["expression"] = d["58"]["inputs"]["expression"].replace("0.5", str(seconds))
    if not guided:  # one plain guider for both passes, and the second pass works on the sound again
        d["39"]["inputs"]["guider"] = ["35", 0]
        d["44"]["inputs"]["audio_latent"] = ["40", 1]
        d["7"]["inputs"]["text"] = OLD_NEGATIVE
        del d["62"], d["63"]
    if colors:  # the last old frame as the model gives it back shows how far the colors moved
        d["51"]["inputs"].update(batch_index=48, length=121)
        d["80"] = {"class_type": "ColorTransfer", "_meta": {"title": "Undo the color change that the last old frame shows"},
                   "inputs": {"image_target": ["51", 0], "image_ref": ["12", 0], "method": "reinhard_lab",
                              "source_stats": "target_frame", "source_stats.target_index": 0, "strength": 1}}
        d["81"] = {"class_type": "ImageFromBatch", "_meta": {"title": "The 120 new frames"},
                   "inputs": {"image": ["80", 0], "batch_index": 1, "length": 120}}
        d["52"]["inputs"]["input"] = ["81", 0]
    return d

VARIANTS = {"now": variant(9, False), "pin1": variant(1.0, False), "pin05": variant(0.5, False),
            "guided": variant(9, True), "both": variant(0.5, True), "colors": variant(0.5, True, True)}
for seed in (101, 202, 303):
    for name, d in VARIANTS.items():
        d = copy.deepcopy(d)
        for node, passes, value in (("90", "37", seed), ("91", "46", seed + 1)):
            d[node] = {"class_type": "PrimitiveInt", "inputs": {"value": value}, "_meta": {"title": "Fixed seed"}}
            d[passes]["inputs"]["noise_seed"] = [node, 0]
        json.dump(d, open(f"{here}/{name}-{seed}.json", "w"), indent=2)
print(sorted(VARIANTS))
