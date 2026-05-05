export UV_CACHE_DIR=/tmp/uv-cache-$USER

sudo apt-get update
sudo apt-get install cuda-nvrtc-12-6
sudo ldconfig

# install and set up libnvrtc
echo /usr/local/cuda-12.6/targets/x86_64-linux/lib | sudo tee /etc/ld.so.conf.d/cuda-12-6.conf
sudo ldconfig
ldconfig -p | grep libnvrtc

# create robosuite macros file
python /home/shadeform/mimic-video/model/.venv/lib/python3.10/site-packages/robosuite/scripts/setup_macros.py

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env && source $HOME/.local/bin/env.fish
cd model
uv sync --extra cu126
source .venv/bin/activate
