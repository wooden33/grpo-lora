#!/bin/bash

CUDA_VISIBLE_DEVICES=2 ACCELERATE_LOG_LEVEL=info \
    accelerate launch --config_file recipes/accelerate_configs/zero2.yaml \
    src/open_r1/grpo.py  --config recipes/DeepSeek-R1-Distill-Qwen-1.5B/grpo/config_lora_dapomath17k.yaml \
    --vllm_mode colocate