#!/bin/bash
#export PYTHONPATH=$(pwd)
source .venv/bin/activate
python simple_coding_agent.py --model qwen2.5-7b-q6k --reasoning-model qwen3.5-9b
