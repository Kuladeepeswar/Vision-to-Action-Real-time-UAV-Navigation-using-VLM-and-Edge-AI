# Vision-to-Action: Real-time UAV Navigation using VLM and Edge AI

**Vision-to-Action** is an advanced autonomous drone navigation system. It uses a **Hybrid Edge-Cloud Architecture** to allow lightweight drones to perform complex, high-intelligence tasks—like finding a specific person or a colored vehicle—using natural language commands.

## 🚀 The Problem & Solution
Standard drones lack the onboard compute to run massive AI models. This project solves that using a **Split-Brain Architecture**:
*   **The Edge (Local Laptop):** Runs **YOLOv8n** for "fast reflexes." It handles real-time object detection and tracking at 30+ FPS.
*   **The Cloud (PARAM Rudra Cluster):** Runs **Florence-2** (Vision-Language Model). It handles "deep thinking" by verifying if the target matches the user's specific text description (e.g., "red car" vs just "car").

## ✨ Key Features
*   **Natural Language Missions**: Human commands are parsed into structured JSON missions using the **Phi-3** LLM.
*   **Semantic Target Verification**: Uses Florence-2 for zero-shot grounding, allowing the drone to identify objects it wasn't specifically trained on.
*   **Stable Flight Control**: Implemented **PID Controllers** and **EMA Smoothing** for buttery-smooth movement in the AirSim environment.
*   **Dynamic Braking**: Intelligent logic that prevents "overshooting" by slowing the drone down as it reaches the target.
*   **Hardware Agnostic**: Includes a **MAVLink** layer, making the system ready for deployment on real PX4/ArduPilot-based drones.

## 🏗️ System Architecture
1. **User Command**: "Find the red car and follow it."
2. **Edge Detection**: YOLOv8 scans for the general class (`car`) and steers the drone toward it.
3. **The Handshake**: Once close, the drone enters a **STABILIZE** state to take a high-quality, blur-free photo.
4. **Cloud Reasoning**: The photo is sent to the **PARAM Rudra** cluster via an SSH tunnel. Florence-2 confirms the identity.
5. **Action**: If confirmed, the drone "Locks" the target (Red HUD) and begins following.

## 📂 Project Structure
```text
├── edge_client/          # Local Flight Controller
│   ├── core/             # AirSim bridge, PID math, and MAVLink logic
│   ├── utils/            # SSH Tunneling & Cloud API client
│   ├── configs/          # Flight thresholds and mission parameters
│   └── main_uav.py       # Main autonomous flight loop
│
└── cloud_brain/          # Server-side (HPC Cluster)
    ├── ai_engines/       # Phi-3 (NLP) and Florence-2 (Vision) integration
    ├── main_server.py    # FastAPI endpoints
    └── submit_job.slurm  # SLURM script for GPU cluster deployment