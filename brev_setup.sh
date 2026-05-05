curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env && source $HOME/.local/bin/env.fish
cd model
uv sync --extra cu126
source .venv/bin/activate