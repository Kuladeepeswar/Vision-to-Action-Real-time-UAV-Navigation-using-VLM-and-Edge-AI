import torch
from transformers import pipeline
import json
import re

class NLPParser:
    def __init__(self, model_id="microsoft/Phi-3-mini-4k-instruct"):
        print(f" Loading NLP Model: {model_id}...")
         
        self.pipe = pipeline(
            "text-generation",
            model=model_id,
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto",
        )
        print(" NLP Model Ready!")

    def parse_command(self, command: str) -> dict:
        system_prompt = """
        You are an intelligent command parser for an autonomous UAV.
        Extract the intent, target, location, and priority from the command.
        Return ONLY a valid JSON object. No explanations.
        Valid intents: ["find", "follow", "patrol", "return", "stop"]
        Valid priorities: ["high", "normal", "low"]
        """
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Command: {command}"},
        ]

        try:
            outputs = self.pipe(
                messages,
                max_new_tokens=128,
                temperature=0.1,
                do_sample=False
            )
            
            # Extract raw text from the model output
            raw_output = outputs[0]["generated_text"][-1]["content"]
            
            # Use regex to safely pull out the JSON block
            match = re.search(r"\{.*?\}", raw_output, re.DOTALL)
            if match:
                parsed_json = json.loads(match.group(0))
                return parsed_json
            else:
                return {"error": "Could not extract JSON", "raw": raw_output}
                
        except Exception as e:
            return {"error": str(e)}