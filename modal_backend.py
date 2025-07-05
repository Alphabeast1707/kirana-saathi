import modal
import os

# Define the image and download models during build
def download_models():
    import torch
    from transformers import pipeline, Qwen2VLForConditionalGeneration, AutoProcessor
    print("Downloading ASR model...")
    pipeline("automatic-speech-recognition", model="openai/whisper-small")
    print("Downloading Vision model...")
    Qwen2VLForConditionalGeneration.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")

image = (
    modal.Image.debian_slim()
    .pip_install("torch", "transformers", "accelerate", "librosa", "soundfile", "Pillow", "qwen-vl-utils", "torchvision", "fastapi[standard]")
    .run_function(download_models)
)

app = modal.App("kirana-saathi-backend")

@app.cls(gpu="T4", image=image, timeout=600, min_containers=1)
class HackathonBackend:
    @modal.enter()
    def setup(self):
        import torch
        from transformers import pipeline, Qwen2VLForConditionalGeneration, AutoProcessor
        
        self.asr_pipeline = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0)
        
        self.vl_model = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-2B-Instruct", torch_dtype=torch.float16, device_map="auto"
        )
        self.vl_processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")

    @modal.fastapi_endpoint(method="POST")
    def transcribe(self, data: dict):
        import base64
        import tempfile
        import os
        
        audio_bytes = base64.b64decode(data["audio_base64"])
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(audio_bytes)
            tmp_path = f.name
            
        result = self.asr_pipeline(tmp_path, generate_kwargs={"language": "gujarati"})
        os.remove(tmp_path)
        return {"text": result["text"]}

    @modal.fastapi_endpoint(method="POST")
    def ocr(self, data: dict):
        import base64
        import io
        from PIL import Image
        
        image_bytes = base64.b64decode(data["image_base64"])
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract all grocery items and prices from this bill. Return ONLY a valid JSON list format like: [{'name_en': 'sugar', 'quantity': '1kg', 'price': 50}] without markdown backticks."}
                ]
            }
        ]
        
        text_prompt = self.vl_processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.vl_processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt").to("cuda")
        
        generated_ids = self.vl_model.generate(**inputs, max_new_tokens=256)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.vl_processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        
        return {"extracted_json_string": output_text}
