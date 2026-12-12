import threading
from pathlib import Path

import gradio as gr
import numpy as np
import requests
import torch
from PIL import Image, ImageOps

from models.network_swinir import SwinIR


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model_zoo" / "swinir"
MODEL_BASE_URL = "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0"
MODEL_FILES = {
    15: "005_colorDN_DFWB_s128w8_SwinIR-M_noise15.pth",
    25: "005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth",
    50: "005_colorDN_DFWB_s128w8_SwinIR-M_noise50.pth",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model_lock = threading.Lock()
_loaded_noise = None
_loaded_model = None


def _model_path(noise_level):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / MODEL_FILES[noise_level]
    if path.exists():
        return path

    temporary_path = path.with_suffix(path.suffix + ".download")
    try:
        with requests.get(
            f"{MODEL_BASE_URL}/{path.name}", stream=True, timeout=(15, 120)
        ) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as model_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        model_file.write(chunk)
        temporary_path.replace(path)
    except requests.RequestException as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"下载预训练模型失败：{error}") from error
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def _load_model(noise_level):
    global _loaded_model, _loaded_noise
    with _model_lock:
        if _loaded_model is not None and _loaded_noise == noise_level:
            return _loaded_model

        if _loaded_model is not None:
            _loaded_model.to("cpu")
            _loaded_model = None
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        model = SwinIR(
            upscale=1,
            in_chans=3,
            img_size=128,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="",
            resi_connection="1conv",
        )
        checkpoint = torch.load(_model_path(noise_level), map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint.get("params", checkpoint), strict=True)
        model.eval().to(DEVICE)

        _loaded_model = model
        _loaded_noise = noise_level
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return model


def _tile_positions(length, tile_size, stride):
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size, stride))
    positions.append(length - tile_size)
    return positions


def _run_tiled(model, image_tensor):
    _, _, height, width = image_tensor.shape
    tile_size = max(8, min(256, height, width) // 8 * 8)
    if height <= tile_size and width <= tile_size:
        return model(image_tensor)

    overlap = min(32, tile_size - 8)
    stride = tile_size - overlap
    output = torch.zeros_like(image_tensor)
    weights = torch.zeros_like(image_tensor)
    for top in _tile_positions(height, tile_size, stride):
        for left in _tile_positions(width, tile_size, stride):
            tile = image_tensor[:, :, top : top + tile_size, left : left + tile_size]
            restored = model(tile)
            output[:, :, top : top + tile_size, left : left + tile_size] += restored
            weights[:, :, top : top + tile_size, left : left + tile_size] += 1
    return output / weights.clamp_min(1)


def denoise(image, noise_level):
    if image is None:
        raise gr.Error("请先选择一张图片。")
    if noise_level not in MODEL_FILES:
        raise gr.Error("请选择有效的降噪强度。")

    image = ImageOps.exif_transpose(image).convert("RGB")
    input_array = np.asarray(image, dtype=np.float32) / 255.0
    input_tensor = torch.from_numpy(input_array.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    model = _load_model(noise_level)
    _, _, height, width = input_tensor.shape
    pad_height = (height // 8 + 1) * 8 - height
    pad_width = (width // 8 + 1) * 8 - width
    input_tensor = torch.cat(
        [input_tensor, torch.flip(input_tensor, [2])], dim=2
    )[:, :, : height + pad_height, :]
    input_tensor = torch.cat(
        [input_tensor, torch.flip(input_tensor, [3])], dim=3
    )[:, :, :, : width + pad_width]

    with torch.inference_mode():
        output = _run_tiled(model, input_tensor)[:, :, :height, :width]

    output_array = output.squeeze(0).permute(1, 2, 0).cpu().clamp_(0, 1).numpy()
    return Image.fromarray(np.rint(output_array * 255).astype(np.uint8))


with gr.Blocks(title="SwinIR 图片降噪") as demo:
    gr.Markdown(
        "# SwinIR 图片降噪\n"
        "选择照片和降噪强度，点击处理。首次使用会自动下载对应模型文件。"
    )
    with gr.Row():
        input_image = gr.Image(type="pil", label="原图")
        output_image = gr.Image(type="pil", label="降噪结果")
    noise_level = gr.Radio(
        choices=[15, 25, 50],
        value=25,
        label="降噪强度",
        info="先试 25；噪点较轻可选 15，较重可选 50。",
    )
    run_button = gr.Button("开始降噪", variant="primary")
    gr.Markdown(
        "提示：模型按合成高斯噪声训练，实拍照片的噪点类型可能不同；"
        "请对比原图和结果，并保留原片。"
    )
    run_button.click(
        fn=denoise,
        inputs=[input_image, noise_level],
        outputs=output_image,
        concurrency_limit=1,
    )


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True, share=False)
