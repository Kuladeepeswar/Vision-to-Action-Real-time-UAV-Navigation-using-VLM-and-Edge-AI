from fastapi import FastAPI, Form, File, UploadFile
from pydantic import BaseModel
from io import BytesIO
from PIL import Image
import base64

# Import our custom engines
from ai_engines.nlp_parser import NLPParser
from ai_engines.vision_florence import FlorenceVision

app = FastAPI(title="UAV Cloud Brain - IIT Patna Capstone")

# Global variables to hold models so they only load once
nlp = None
vision = None

@app.on_event("startup")
async def startup_event():
    global nlp, vision
    print(" Initializing Cloud Brain Servers...")
    nlp = NLPParser()
    vision = FlorenceVision()

class CommandRequest(BaseModel):
    command: str

@app.post("/parse_command")
async def parse_command(request: CommandRequest):
    """Takes an English string and returns structured JSON intent."""
    result = nlp.parse_command(request.command)
    return {"status": "success", "data": result}

@app.post("/locate_target")
async def locate_target(
    target_text: str = Form(...),
    image_file: UploadFile = File(...)
):
    """Takes an image upload and a target description, returns bounding boxes."""
    try:
        # Read the image bytes from the upload
        image_bytes = await image_file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        
        # Run Florence-2
        result = vision.locate_target(image, target_text)
        
        return {"status": "success", "target": target_text, "boxes": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/health")
async def health_check():
    return {"status": "online", "gpu_available": torch.cuda.is_available()}