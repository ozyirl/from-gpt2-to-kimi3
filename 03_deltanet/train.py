"""Run from the repository root: python3 03_deltanet/train.py.

Trains DeltaGPT on Tiny Shakespeare with exactly the loop and defaults of
01_gpt2/train.py, so validation losses are directly comparable.
Accepts the same flags. Saves to 03_deltanet/out/.
"""

import importlib.util
from pathlib import Path

from deltanet import DeltaGPT

HERE = Path(__file__).resolve().parent
# Load 01_gpt2/train.py by path: this file is also named train.py.
spec = importlib.util.spec_from_file_location("gpt2_train", HERE.parent / "01_gpt2" / "train.py")
gpt2_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt2_train)

if __name__ == "__main__":
    gpt2_train.main(model_class=DeltaGPT, default_out=HERE / "out")
