import requests
import cv2
import io
from PIL import Image

class CloudBrainClient:
    def __init__(self, host_url="http://localhost:8000"):
        self.host_url = host_url
        self.is_connected = False

    def ping_server(self):
        """Check if the SSH tunnel to PARAM Rudra is active."""
        try:
            res = requests.get(f"{self.host_url}/health", timeout=2)
            self.is_connected = res.status_code == 200
            return self.is_connected
        except requests.exceptions.RequestException:
            self.is_connected = False
            return False

    def get_mission_intent(self, user_command: str) -> dict:
        """Sends English text, expects JSON intent back."""
        if not self.is_connected:
            print(" Server offline. Using fallback intent.")
            return {"intent": "find", "target": "car", "location": None, "priority": "normal"}

        try:
            response = requests.post(
                f"{self.host_url}/parse_command",
                json={"command": user_command},
                timeout=60  # INCREASED TO 60s FOR COLD START
            )
            response.raise_for_status()
            return response.json().get("data", {})
        except Exception as e:
            print(f" NLP Error: {e}")
            return None

    def verify_target(self, image_bgr, target_desc: str):
        """Sends full frame to Florence-2 for bounding boxes."""
        if not self.is_connected:
            return None

        try:
            # Convert OpenCV BGR to JPEG bytes for fast transmission
            is_success, buffer = cv2.imencode(".jpg", image_bgr)
            if not is_success:
                return None
            
            io_buf = io.BytesIO(buffer)
            
            files = {"image_file": ("frame.jpg", io_buf, "image/jpeg")}
            data = {"target_text": target_desc}
            
            response = requests.post(
                f"{self.host_url}/locate_target",
                files=files,
                data=data,
                timeout=60  # INCREASED TO 60s FOR COLD START
            )
            return response.json()
        except Exception as e:
            print(f" Vision Error: {e}")
            return None