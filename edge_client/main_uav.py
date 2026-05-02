"""
main_uav.py — IIT Patna Capstone | v3.3 (Multi-Target Edition)
"""
import cv2
import time
import threading
import numpy as np
import re
from enum import Enum, auto

from core.airsim_bridge import UAVFlightController
from core.yolo_tracker import FastTracker
from core.pid_controller import PIDController
from utils.server_client import CloudBrainClient

# ── CONFIGURATION ─────────────────────────────────────────
CLOUD_URL      = "http://localhost:8000"  
YOLO_MODEL     = "yolov8n.pt"             
HOLD_ALTITUDE  = -5.0       
VLM_CROP_SIZE  = 55         
CMD_ALPHA      = 0.3        
YAW_ALPHA      = 0.5        
# ──────────────────────────────────────────────────────────

class State(Enum):
    SEARCH, APPROACH, STABILIZE, VERIFYING, TRACKING, REJECTED = range(6)

vlm_lock = threading.Lock()
vlm_result = None  

def vlm_verification_thread(cloud_client, frame, target_desc):
    global vlm_result
    print(f"\n [CLOUD] Asking Florence-2: Is this the '{target_desc}'?")
    result = cloud_client.verify_target(frame, target_desc)
    
    with vlm_lock:
        if result and result.get("status") == "success":
            boxes = result.get("boxes", {})
            if len(boxes) > 0:
                print(f" [CLOUD] Target CONFIRMED!")
                vlm_result = 'success'
            else:
                print(f" [CLOUD] Target REJECTED.")
                vlm_result = 'reject'
        else:
            print(f" [CLOUD] Timeout/Error. Resuming search.")
            vlm_result = 'reject'

def get_yolo_class(target_desc: str) -> str:
    """Maps descriptions to YOLO COCO classes (person, car, bus, etc.)"""
    desc = target_desc.lower()
    if any(k in desc for k in ["person", "man", "woman", "people"]):
        return "person"
    if any(k in desc for k in ["bus", "school bus"]):
        return "bus"
    if any(k in desc for k in ["car", "vehicle", "truck"]):
        return "car"
    return "car"

def local_parse(command: str) -> dict:
    """Simple keyword extraction if Cloud is offline."""
    command = command.lower()
    target = "car" # default
    if "person" in command: target = "person"
    elif "bus" in command: target = "bus"
    
    intent = "find"
    if "follow" in command: intent = "follow"
    
    return {"intent": intent, "target": target}

def ema(current, target, alpha):
    return current + alpha * (target - current)

def main():
    global vlm_result
    
    

    cloud = CloudBrainClient(host_url=CLOUD_URL)
    is_online = cloud.ping_server()
    if is_online:
        print(" Cloud Brain (PARAM Rudra) is ONLINE.")
    else:
        print(" Cloud Brain OFFLINE. Using Local Keyword Parser.")

    user_cmd = input("\n Enter Mission Command: ").strip()
    
    # Logic: Try Cloud first, if offline or fails, use local parser
    if is_online:
        mission = cloud.get_mission_intent(user_cmd)
    else:
        mission = local_parse(user_cmd)
        
    target_desc = mission.get('target', 'car')
    yolo_class = get_yolo_class(target_desc)
    
    print(f"\n MISSION BRIEFING:")
    print(f"   Intent: {mission.get('intent', 'find').upper()}")
    print(f"   Target: '{target_desc}' -> YOLO [{yolo_class}]\n")

    drone = UAVFlightController(hold_altitude=HOLD_ALTITUDE)
    tracker = FastTracker(model_path=YOLO_MODEL, confidence=0.30)
    
    pid_yaw = PIDController(kp=0.15, ki=0.0, kd=0.05, max_out=25.0, min_out=-25.0)
    pid_vel = PIDController(kp=0.8, ki=0.01, kd=0.1, max_out=1.8, min_out=-1.0) 

    drone.takeoff()
    state = State.SEARCH
    cmd_vx, cmd_yaw = 0.0, 0.0
    raw_vx, raw_yaw = 0.0, 0.0
    stab_frames, target_lost_count = 0, 0

    try:
        while True:
            frame, w, h = drone.get_camera_frame()
            center_x = w // 2

            detections = tracker.detect(frame, target_class=yolo_class)
            tgt = None
            
            if detections:
                tgt = max(detections, key=lambda x: x['width'])
                target_lost_count = 0 
            else:
                target_lost_count += 1

            if tgt:
                obj_cx = tgt['center'][0]
                obj_w  = tgt['width']

            # --- STATE MACHINE ---
            if state == State.SEARCH:
                status_text = f"SEARCHING FOR {yolo_class.upper()}"
                raw_vx, raw_yaw = 0.0, 15.0
                if tgt:
                    print(f"  ↳ FOUND {yolo_class.upper()}: {obj_w:.0f}px. Approaching...")
                    state = State.APPROACH
                    pid_yaw.reset()
                    pid_vel.reset()

            elif state == State.APPROACH:
                status_text = f"APPROACHING {yolo_class.upper()}"
                if target_lost_count > 30: 
                    state = State.SEARCH
                    continue
                
                if tgt:
                    err_x = center_x - obj_cx
                    raw_yaw = pid_yaw.update(setpoint=0, measured_value=err_x)
                    if obj_w < VLM_CROP_SIZE:
                        raw_vx = pid_vel.update(setpoint=VLM_CROP_SIZE, measured_value=obj_w)
                    else:
                        print("  ↳ POSITION REACHED. Stabilizing...")
                        state = State.STABILIZE
                        stab_frames = 0
                        pid_vel.reset()

            elif state == State.STABILIZE:
                status_text = "STABILIZING FOR CLOUD AI"
                raw_vx, raw_yaw = 0.0, 0.0
                stab_frames += 1
                if stab_frames > 25: 
                    state = State.VERIFYING
                    with vlm_lock: vlm_result = None
                    threading.Thread(target=vlm_verification_thread, args=(cloud, frame.copy(), target_desc), daemon=True).start()


            elif state == State.VERIFYING:
                status_text = "PARAM RUDRA VERIFYING..."
                raw_vx, raw_yaw = 0.0, 0.0
                with vlm_lock: res = vlm_result
                if res == 'success': state = State.TRACKING
                elif res == 'reject': state = State.REJECTED

            elif state == State.TRACKING:
                status_text = f"LOCKED: {target_desc.upper()}"
                if tgt:
                    err_x = center_x - obj_cx
                    raw_yaw = pid_yaw.update(0, err_x)
                    raw_vx = np.clip(pid_vel.update(VLM_CROP_SIZE, obj_w), -1.0, 1.2)
                else:
                    raw_vx, raw_yaw = 0.0, 0.0

            elif state == State.REJECTED:
                status_text = "WRONG TARGET - SEARCHING NEW..."
                raw_vx, raw_yaw = 0.0, 25.0 
                if target_lost_count > 80: state = State.SEARCH

            cmd_vx = ema(cmd_vx, raw_vx, CMD_ALPHA)
            cmd_yaw = ema(cmd_yaw, raw_yaw, YAW_ALPHA)
            drone.move_smooth(cmd_vx, cmd_yaw)
            
            frame = tracker.draw_hud(frame, detections, status_text)
            cv2.imshow("IIT Patna UAV HUD", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    except KeyboardInterrupt:
        print("\n Aborting.")
    finally:
        # Safe Landing Fix: Avoid join() on Tornado loop
        try:
            drone.client.landAsync()
            time.sleep(2)
        except:
            pass
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()