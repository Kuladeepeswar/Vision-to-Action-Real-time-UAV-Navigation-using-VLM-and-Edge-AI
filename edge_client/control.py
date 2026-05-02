import airsim
import keyboard
import time

client = airsim.MultirotorClient()
client.confirmConnection()

client.enableApiControl(True)
client.armDisarm(True)

print("Taking off...")
client.takeoffAsync().join()
time.sleep(2)

print("""
Controls:
W - Forward
S - Backward
A - Left
D - Right
UP - Go up
DOWN - Go down
Q - Rotate left
E - Rotate right
ESC - Exit
""")

while True:
    vx, vy, vz = 0, 0, 0

    if keyboard.is_pressed('w'):
        vx = 2
    if keyboard.is_pressed('s'):
        vx = -2
    if keyboard.is_pressed('a'):
        vy = -2
    if keyboard.is_pressed('d'):
        vy = 2
    if keyboard.is_pressed('up'):
        vz = -2
    if keyboard.is_pressed('down'):
        vz = 2

    # rotation
    if keyboard.is_pressed('q'):
        client.rotateByYawRateAsync(-30, 0.1)
    if keyboard.is_pressed('e'):
        client.rotateByYawRateAsync(30, 0.1)

    client.moveByVelocityAsync(vx, vy, vz, 0.1)

    if keyboard.is_pressed('esc'):
        break

    time.sleep(0.05)

print("Landing...")
client.landAsync().join()
client.armDisarm(False)
client.enableApiControl(False)
