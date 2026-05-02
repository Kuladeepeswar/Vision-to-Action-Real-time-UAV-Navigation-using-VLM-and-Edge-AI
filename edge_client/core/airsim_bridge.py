import airsim
import numpy as np
import math

class UAVFlightController:
    def __init__(self, hold_altitude=-6.0):
        print(" Connecting to AirSim...")
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        self.hold_altitude = hold_altitude

    def takeoff(self):
        print(" Taking off...")
        self.client.takeoffAsync().join()
        self.client.moveToZAsync(self.hold_altitude, 3).join()

    def get_camera_frame(self):
        """Fetches the scene camera and returns a BGR numpy array for OpenCV."""
        resp = self.client.simGetImages([
            airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
        ])[0]
        
        img1d = np.frombuffer(resp.image_data_uint8, dtype=np.uint8)
        img_bgr = img1d.reshape(resp.height, resp.width, 3).copy()
        return img_bgr, resp.width, resp.height

    def move_smooth(self, local_vx, yaw_rate):
        """
        Translates local velocities into world coordinates based on current yaw.
        STRICT ALTITUDE HOLD using AirSim's built-in Z-lock.
        """
        state = self.client.getMultirotorState()
        pitch, roll, yaw = airsim.to_eularian_angles(state.kinematics_estimated.orientation)
        
        # Convert local X forward to global X/Y (Strafing/vy is 0)
        vx_world = local_vx * math.cos(yaw)
        vy_world = local_vx * math.sin(yaw)
        
        # moveByVelocityZAsync perfectly locks the altitude, preventing all vertical drift
        self.client.moveByVelocityZAsync(
            vx=vx_world, 
            vy=vy_world, 
            z=self.hold_altitude, # Automatically holds this exact height
            duration=0.1,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)
        )

    def stop(self):
        self.client.moveByVelocityAsync(0, 0, 0, 1).join()

    def land(self):
        print(" Landing...")
        self.client.landAsync().join()