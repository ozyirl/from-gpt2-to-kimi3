"""Run from the repository root: python3 04_chunked_deltanet/train.py.

Trains ChunkedDeltaGPT with exactly the loop and defaults of 01_gpt2/train.py.
Defaults to CPU: PyTorch's triangular solve is very slow on Apple's MPS
backend, while on CPU the chunked form is many times faster than chapter 3's
loop. Pass --device mps to compare. Saves to 04_chunked_deltanet/out/.
"""

import importlib.util
from pathlib import Path

from chunked_deltanet import ChunkedDeltaGPT

HERE = Path(__file__).resolve().parent
# Load 01_gpt2/train.py by path: this file is also named train.py.
spec = importlib.util.spec_from_file_location("gpt2_train", HERE.parent / "01_gpt2" / "train.py")
gpt2_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt2_train)

if __name__ == "__main__":
    gpt2_train.main(model_class=ChunkedDeltaGPT, default_out=HERE / "out", default_device="cpu")
