"""Print environment + check that CLIP, data and cache are ready (run before a demo)."""
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ok = True
print(f"python      {sys.version.split()[0]} on {platform.platform()}")
try:
    import torch
    import torchvision
    from fsclip.utils import git_commit, pick_device

    dev = pick_device()
    print(f"torch       {torch.__version__} | torchvision {torchvision.__version__} | device {dev}")
    print(f"git commit  {git_commit()}")
except Exception as e:  # noqa
    ok = False
    print(f"[X] torch/torchvision: {e}")
try:
    import clip

    print(f"clip        ok, models: {clip.available_models()}")
except Exception as e:  # noqa
    ok = False
    print(f"[X] clip: {e}  ->  pip install git+https://github.com/openai/CLIP.git")
for name, marker in (("flowers102", "data/flowers-102/imagelabels.mat"),
                     ("pets", "data/oxford-iiit-pet/annotations/test.txt")):
    zhou = {"flowers102": "data/flowers-102/split_zhou_OxfordFlowers.json",
            "pets": "data/oxford-iiit-pet/split_zhou_OxfordPets.json"}[name]
    print(f"data/{name:<11} {'present' if os.path.exists(marker) else 'missing (auto-download on first run)'}"
          f" | CoOp split: {'yes' if os.path.exists(zhou) else 'no -> official Oxford split'}")
cache = [f for f in os.listdir("cache")] if os.path.isdir("cache") else []
print(f"feature cache files: {len(cache)}")
sys.exit(0 if ok else 1)
