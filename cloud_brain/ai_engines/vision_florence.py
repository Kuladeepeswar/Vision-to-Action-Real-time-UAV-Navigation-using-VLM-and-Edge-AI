import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image

class FlorenceVision:
    def __init__(self, model_id="microsoft/Florence-2-large"):
        print(f" Loading Vision Model: {model_id}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load with trust_remote_code as required by Florence-2
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.bfloat16, 
            trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        print(" Florence-2 Vision Ready!")

    def locate_target(self, image: Image.Image, target_text: str) -> dict:
        # Task for grounding a specific text phrase to bounding boxes
        task_prompt = "<CAPTION_TO_PHRASE_GROUNDING>"
        prompt = task_prompt + target_text

        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device, torch.bfloat16)

        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                early_stopping=False,
                do_sample=False,
                num_beams=3,
            )
            
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        
        # Parse the output into pixel coordinates based on the image size
        parsed_answer = self.processor.post_process_generation(
            generated_text, 
            task=task_prompt, 
            image_size=(image.width, image.height)
        )
        
        return parsed_answer[task_prompt]