#!/bin/bash
#SBATCH --job-name=uav_brain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1      # Requesting 1 A100 GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00        # 4 hours of server time
#SBATCH --output=/scratch/dundikm_iitp/logs/server_out.%j.txt
#SBATCH --error=/scratch/dundikm_iitp/logs/server_err.%j.txt

echo "===== UAV CLOUD BRAIN STARTING ====="
date

# Activate your environment
source ~/miniconda3/bin/activate cloud_env

# Move to the server directory
cd /scratch/dundikm_iitp/capstone_ai/cloud_brain

# Get the internal IP/Hostname of the compute node we landed on
NODE_HOSTNAME=$(hostname)
PORT=8000

echo "------------------------------------------------------"
echo " SERVER IS BOOTING ON NODE: $NODE_HOSTNAME"
echo ""
echo " TO CONNECT YOUR LAPTOP (AIRSIM), OPEN A NEW CMD/TERMINAL ON YOUR WINDOWS PC AND RUN:"
echo "ssh -L ${PORT}:localhost:${PORT} dundikm@<param_rudra_login_ip>"
echo ""
echo "After running that SSH command, your AirSim scripts can ping: http://localhost:8000"
echo "------------------------------------------------------"

# Start the FastAPI server using Uvicorn
uvicorn main_server:app --host 0.0.0.0 --port $PORT

echo "===== SERVER SHUTDOWN ====="
date