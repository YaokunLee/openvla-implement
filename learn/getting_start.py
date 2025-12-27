import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import os

def main():
    # 1. 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # 2. 加载 Processor
    print("[INFO] Loading processor...")
    processor = AutoProcessor.from_pretrained(
        "openvla/openvla-7b",
        trust_remote_code=True,
    )

    # 3. 加载模型
    print("[INFO] Loading model (this may take a while the first time)...")
    vla = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b",
        attn_implementation="flash_attention_2",   # 如果报错，可以先删掉这一行再试
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)

    vla.eval()

    ROOT = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(ROOT, "..", "image", "desktop.png")
    image_path = os.path.abspath(image_path)

    # 4. 准备图片和文本 prompt
    image = Image.open(image_path).convert("RGB")
    print(f"[INFO] Loaded image: {image_path}, size={image.size}")

    # 这个 prompt 内容其实无所谓，只是走一遍 pipeline
    prompt = "In: The robot should push the red block to the right.\nOut:"


    # 5. 用 processor 处理输入
    inputs = processor(
        prompt,
        image,
        return_tensors="pt",
    )

    # 先把所有 tensor 移到 GPU
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 保证 pixel_values 的 dtype 和模型一致（bfloat16）
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=vla.dtype)
        # 也可以写死：.to(dtype=torch.bfloat16)

    # 现在 inputs 就可以安全地送进模型了
    with torch.no_grad():
        print("[INFO] Running forward pass...")
        action = vla.predict_action(
            **inputs,
            unnorm_key="bridge_orig",
            do_sample=False,
        )

    print("[INFO] Predicted action:")
    print(action)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
