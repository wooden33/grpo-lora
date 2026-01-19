import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# 1. 指向你的本地适配器路径
adapter_model_path = "data/DeepSeek-R1-Distill-Qwen-1.5B-GRPO-DAPO-Math-17k"

# 2. 指向原始基座模型路径 (根据你的模型名，基座应该是 DeepSeek 的这个 distill 版本)
base_model_path = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

# 3. 合并后的保存路径
save_path = "data/merged_model_1.5B"

print(f"正在加载基座模型: {base_model_path}")
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto", # 如果显存够就用 auto，不够就写 "cpu"
    trust_remote_code=True
)

print(f"正在加载适配器: {adapter_model_path}")
model = PeftModel.from_pretrained(model, adapter_model_path)

print("正在进行权重合并 (merge_and_unload)...")
model = model.merge_and_unload()

print(f"正在保存完整模型至: {save_path}")
model.save_pretrained(save_path, safe_serialization=True)

# 保存分词器，确保评估脚本能正常使用
tokenizer = AutoTokenizer.from_pretrained(adapter_model_path)
tokenizer.save_pretrained(save_path)

print("合并成功！")