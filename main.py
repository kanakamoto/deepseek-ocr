# import os

import os

import torch
from transformers import AutoModel, AutoTokenizer

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# device_type = "cpu"
device_type = "mps" if torch.backends.mps.is_available() else "cpu"
device = torch.device(device_type)
print("Using device:", device)

model_name = "deepseek-ai/DeepSeek-OCR"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    # _attn_implementation="flash_attention_2",
    trust_remote_code=True,
    use_safetensors=True,
)
# model = model.eval().cuda().to(torch.bfloat16)
model = model.eval().to(device).to(torch.bfloat16)

torch.set_autocast_enabled(False)

# prompt = "<image>\nFree OCR. "
prompt = "<image>\n<|grounding|>Convert the document to markdown. "
# prompt = """<image>
# <|grounding|>
# Convert the document into an HTML table.
# Do not use rowspan or colspan attributes.
# If a cell spans multiple rows or columns in the original image, repeat the same content in each affected cell instead of merging them.
# Ensure all table rows have the same number of columns.
# Preserve all visible text content and table structure faithfully."""
image_file = "rw1.png"
output_path = "output"

# infer(self, tokenizer, prompt='', image_file='', output_path = ' ', base_size = 1024, image_size = 640, crop_mode = True, test_compress = False, save_results = False):

# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False

# Gundam: base_size = 1024, image_size = 640, crop_mode = True

# res = model.infer(
#     tokenizer,
#     prompt=prompt,
#     image_file=image_file,
#     output_path=output_path,
#     base_size=1024,
#     image_size=640,
#     crop_mode=True,
#     save_results=True,
#     test_compress=True,
# )
