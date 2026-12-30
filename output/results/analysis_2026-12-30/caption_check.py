"""New against old captions after training: python caption_check.py [NEW_RUN] (from the project root).

Two-stage SigLIP 2 on Corel-10K, same photo side, seed 0, validation images. Written before the
result. Rule: if the old captions are ahead with the 95% interval above zero, all datasets are
captioned again with prompt v5; otherwise the new captions stay. "Similarities added" decides.
"""

import sys

import numpy as np

new_run = sys.argv[1] if len(sys.argv) > 1 else "twostage_siglip2_qwen"
sys.argv = ["shared_space.py", "Corel-10K"]
sys.path.insert(0, "output/results/analysis_2026-12-30")
import contextlib  # noqa: E402
import io  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, fit, load, show, sim

photo = load("classid_siglip2", "img")
text = {"old": load("twostage_siglip2", "txt"), "new": load(new_run, "txt")}
same = float((load(new_run, "img") * photo).sum(1).min())
assert same > 0.999, f"the photo sides differ: {same}"
S = sim(photo)
alone = (ap(S), [1.0])
late = {k: fit({(1 - w, w): (1 - w) * S + w * sim(t) for w in W}) for k, t in text.items()}
shared = {k: fit({(1 - w, w): sim((1 - w) * photo + w * t) for w in W}) for k, t in text.items()}
show("captions only, new against old", (ap(sim(text["new"])), []), (ap(sim(text["old"])), []))
for k in text:
    show(f"{k} captions, similarities added, against photos only", late[k], alone)
    show(f"{k} captions, vectors added, against photos only", shared[k], alone)
show("DECIDES: similarities added, new against old", late["new"], late["old"])
show("vectors added, new against old", shared["new"], shared["old"])
