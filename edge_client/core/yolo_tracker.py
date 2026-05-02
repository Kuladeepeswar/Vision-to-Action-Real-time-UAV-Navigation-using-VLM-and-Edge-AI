from ultralytics import YOLO
import cv2
import numpy as np

class FastTracker:
    def __init__(self, model_path="yolov8n.pt", confidence=0.3):
        print(f" Loading Edge Tracker ({model_path})...")
        self.yolo = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame_bgr, target_class="person"):
        """
        Runs YOLO on the frame. Returns a list of detections:
        [{'bbox': (x1,y1,x2,y2), 'center': (cx, cy), 'width': w, 'conf': conf}]
        """
        results = self.yolo(frame_bgr, conf=self.confidence, verbose=False)
        detections = []
        
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            cls_name = self.yolo.names[cls_id]
            
            # Note: We will use a mapper in main to convert NLP targets (like "crowd") to YOLO classes
            if cls_name != target_class:
                continue
                
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, x2 = int(x1), int(x2)
            y1, y2 = int(y1), int(y2)
            
            w = x2 - x1
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            detections.append({
                'bbox': (x1, y1, x2, y2),
                'center': (cx, cy),
                'width': w,
                'conf': float(box.conf[0])
            })
            
        return detections

    def draw_hud(self, frame, detections, status_text):
        """Draws clean bounding boxes and status for your capstone demo."""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        cv2.putText(frame, status_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        return frame