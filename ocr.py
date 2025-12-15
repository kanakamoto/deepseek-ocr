import time

import torch
from transformers import AutoModel, AutoTokenizer

# Use the local model directory
model_path = "./models/DeepSeek-OCR-mps"

print("Loading tokenizer and model...")
load_start = time.time()

tokenizer = AutoTokenizer.from_pretrained(
    model_path, trust_remote_code=True, local_files_only=True
)

# Determine device
if torch.backends.mps.is_available():
    device = "mps"
    print("Using MPS device")
else:
    device = "cpu"
    print("Using CPU device")

# Load model WITHOUT torch_dtype (load in original dtype from safetensors)
model = AutoModel.from_pretrained(
    model_path,
    _attn_implementation="eager",
    trust_remote_code=True,
    local_files_only=True,
    use_safetensors=True,
)

# Convert to bfloat16 and move to device (following README pattern)
model = model.eval().to(device).to(torch.bfloat16)

# Limit generation length
# model.generation_config.max_new_tokens = 1024

load_end = time.time()
load_time = load_end - load_start
print(f"✅ Model loaded in {load_time:.2f} seconds")

# Customize
prompt = "<image>\n<|grounding|>Convert the document to markdown."  # Using grounding mode as in README
image_file = "rw2.png"  # Absolute path to your image
output_path = "output"

print(f"\n{'=' * 50}")
print("Starting OCR inference...")
print(f"{'=' * 50}")
print(f"Image: {image_file}")
print(f"Device: {device}")
print("-" * 50)

# Run inference with timing (INFERENCE ONLY - not including model loading)
inference_start = time.time()

res = model.infer(
    tokenizer,
    prompt=prompt,
    image_file=image_file,
    output_path=output_path,
    base_size=512,
    image_size=512,
    crop_mode=False,
    save_results=True,
    test_compress=True,
)

inference_end = time.time()
inference_time = inference_end - inference_start

print("\n" + "=" * 50)
print("OCR COMPLETED!")
print("=" * 50)
print(f"⏱️  Model loading time: {load_time:.2f} seconds")
print(
    f"⚡ Inference time: {inference_time:.2f} seconds ({inference_time / 60:.2f} minutes)"
)
print(
    f"📊 Total time: {load_time + inference_time:.2f} seconds ({(load_time + inference_time) / 60:.2f} minutes)"
)
print(f"\n📁 Output saved to: {output_path}/")
print("   - result.mmd (Markdown)")
print("   - result_with_boxes.jpg (Annotated image)")
print("=" * 50)
