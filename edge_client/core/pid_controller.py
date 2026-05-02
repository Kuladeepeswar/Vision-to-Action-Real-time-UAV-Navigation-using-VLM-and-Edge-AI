import time

class PIDController:
    def __init__(self, kp, ki, kd, max_out=1.0, min_out=-1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        self.min_out = min_out

        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def reset(self):
        """Clears the PID memory to prevent jerky movements on state change."""
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def update(self, setpoint, measured_value):
        current_time = time.time()
        dt = current_time - self.last_time
        if dt <= 0.0:
            dt = 1e-4 

        error = setpoint - measured_value

        self.integral += error * dt
        derivative = (error - self.prev_error) / dt

        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        # Anti-windup clamping
        output = max(self.min_out, min(self.max_out, output))

        self.prev_error = error
        self.last_time = current_time

        return output