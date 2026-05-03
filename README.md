# Setup
First, make sure `uv` is installed (run `uv` in terminal). If it's not, [install it](https://docs.astral.sh/uv/getting-started/installation/).

Then, run `uv sync` from the repo root to pull all the necessary dependencies.

Run `source .venv/bin/activate` to activate the virtual environment.

Set up wandb (for nice cloud logging + graphs) and accelerate (for training on multiple GPUs):
```
wandb login
accelerate config
```

# TODO: revamp train.py to accept the new data format (passage + embedding)


# If running with different CUDA version, change `uv.lock` tool sources and index!