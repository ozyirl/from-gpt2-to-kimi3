"""Run from the repository root: python3 05_gated_deltanet/train.py.

Trains GatedDeltaGPT with exactly the loop and defaults of 01_gpt2/train.py.
Defaults to CPU for the same reason as chapter 4: the chunked form uses a
triangular solve, which is very slow on Apple's MPS backend.
Saves to 05_gated_deltanet/out/.
"""

import importlib.util
from pathlib import Path

from gated_deltanet import GatedDeltaGPT

HERE = Path(__file__).resolve().parent
# Load 01_gpt2/train.py by path: this file is also named train.py.
spec = importlib.util.spec_from_file_location("gpt2_train", HERE.parent / "01_gpt2" / "train.py")
gpt2_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt2_train)

if __name__ == "__main__":
    gpt2_train.main(model_class=GatedDeltaGPT, default_out=HERE / "out", default_device="cpu")
