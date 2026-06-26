from controller import Robot
import sys
import random
import optparse
try:
    import numpy as np
    from numpy import NaN, nan
except ImportError:
    sys.exit("Warning: 'numpy' module not found.")
try:
    import cv2
except ImportError:
    sys.exit("Warning: 'cv2' module not found.")

# Drone behavior states
STATE_PATROL = "PATROL"
STATE_APPROACH = "APPROACH"
STATE_EXTINGUISH = "EXTINGUISH"
STATE_RETURN = "RETURN"

def clamp(value, value_min, value_max):
    return min(max(value, value_min), value_max)



class Mavic (Robot):
    # Constants, empirically found.
    K_VERTICAL_THRUST = 68.5  # with this thrust, the drone lifts.
    # Vertical offset where the robot actually targets to stabilize itself.
    K_VERTICAL_OFFSET = 0.6
    K_VERTICAL_P = 3.0        # P constant of the vertical PID.
    K_ROLL_P = 50.0           # P constant of the roll PID.
    K_PITCH_P = 30.0          # P constant of the pitch PID.

    MAX_YAW_DISTURBANCE = 0.4
    MAX_PITCH_DISTURBANCE = -1
    # Precision between the target position and the robot position in meters
    target_precision = 0.5

    def __init__(self):
        Robot.__init__(self)

        self.time_step = int(self.getBasicTimeStep())

        self.water_to_drop = 0
        self.state = STATE_PATROL
        self.base_position = None  # will be set on first GPS read
        self.known_fires = []  # list of coordinates of detected unextinguished fires

        # Get and enable devices.
        self.camera = self.getDevice("camera")
        self.camera.enable(self.time_step)
        self.imu = self.getDevice("inertial unit")
        self.imu.enable(self.time_step)
        self.gps = self.getDevice("gps")
        self.gps.enable(self.time_step)
        self.gyro = self.getDevice("gyro")
        self.gyro.enable(self.time_step)

        self.front_left_motor = self.getDevice("front left propeller")
        self.front_right_motor = self.getDevice("front right propeller")
        self.rear_left_motor = self.getDevice("rear left propeller")
        self.rear_right_motor = self.getDevice("rear right propeller")
        self.camera_pitch_motor = self.getDevice("camera pitch")
        self.camera_pitch_motor.setPosition(1.55)  # vertical PoV
        motors = [self.front_left_motor, self.front_right_motor,
                  self.rear_left_motor, self.rear_right_motor]
        for motor in motors:
            motor.setPosition(float('inf'))
            motor.setVelocity(1)

        self.current_pose = 6*[0]  # X,Y,Z, yaw, pitch, roll
        self.target_position = [0, 0, 0]
        self.target_index = 0

        self.world_fire_quadrants = [0, 0]
        self.img_coord_fire = []
        self.WaterDropStatus = False

    def get_image_from_camera(self):
        """
        Take an image from the camera and prepare it for OpenCV processing:
        - convert data type,
        - convert to RGB format (from BGRA), and
        - rotate & flip to match the actual image.
        Returns:
            image of the camera
        """
        img = self.camera.getImageArray()
        img = np.asarray(img, dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return cv2.flip(img, 1)

    def set_position(self, pos):
        """
        Set a new absolut position of the robot
        Parameters:
            pos (list): [X,Y,Z,yaw,pitch,roll] current absolut position and angles
        """
        self.current_pose = pos

    def move_to_target(self, waypoints, verbose_movement=False, verbose_target=True):
        """
        Move the robot to the given coordinates
        Parameters:
            waypoints (list): list of X,Y coordinates
            verbose_movement (bool): whether to print remaning angle and distance or not
            verbose_target (bool): whether to print targets or not
        Returns:
            yaw_disturbance (float): yaw disturbance (negative value to go on the right)
            pitch_disturbance (float): pitch disturbance (negative value to go forward)
        """
        #Waypoint-based coverage path planning: the drone visits each patrol coordinate in sequence to ensure full are coverage and is also used for the return to base navigation.
        if self.target_position[0:2] == [0, 0]:  # Initialisation
            self.target_position[0:2] = waypoints[0]
            if verbose_target:
                print("First target: ", self.target_position[0:2])

        # if the robot is at the position with a precision of target_precision
        if all([abs(x1 - x2) < self.target_precision for (x1, x2) in zip(self.target_position, self.current_pose[0:2])]):

            self.target_index += 1
            if self.target_index > len(waypoints)-1:
                self.target_index = 0
            self.target_position[0:2] = waypoints[self.target_index]
            if verbose_target:
                print("Target reached! New target: ",
                      self.target_position[0:2])

        # This will be in ]-pi;pi]
        self.target_position[2] = np.arctan2(
            self.target_position[1] - self.current_pose[1], self.target_position[0] - self.current_pose[0])
        # This is now in ]-2pi;2pi[
        angle_left = self.target_position[2] - self.current_pose[5]
        # Normalize turn angle to ]-pi;pi]
        angle_left = (angle_left + 2*np.pi) % (2*np.pi)
        if (angle_left > np.pi):
            angle_left -= 2*np.pi

        # Turn the robot to the left or to the right according the value and the sign of angle_left
        yaw_disturbance = self.MAX_YAW_DISTURBANCE*angle_left/(2*np.pi)
        # non proportional and decruising function
        pitch_disturbance = clamp(
            np.log10(abs(angle_left)), self.MAX_PITCH_DISTURBANCE, 0.1)
        #log bit scales down the the forward movement if the drone is facing directly away from the target.

        if verbose_movement:  #optional debugging output to show remaining angle and distance to target
            distance_left = np.sqrt(((self.target_position[0] - self.current_pose[0]) ** 2) + (
                (self.target_position[1] - self.current_pose[1]) ** 2))
            print("remaning angle: {:.4f}, remaning distance: {:.4f}".format(
                angle_left, distance_left))
        return yaw_disturbance, pitch_disturbance

    def naive_approach(self, verbose=True):
        """
        Visual servoing: moves the drone toward the fire using image-space
        error between fire centroid and image centre as control signal.
        Greedy nearest-fire targeting used for multi-fire re-planning.

        Parameters:
            verbose (bool): whether to print status messages or not
        Returns:
            yaw_disturbance (float): yaw disturbance (negative value to go on the right)
            pitch_disturbance (float): pitch disturbance (negative value to go forward)
        """
        resolutionX, resolutionY = self.camera.getWidth(), self.camera.getHeight()
        if not self.img_coord_fire: #the absolute pixel location of the flame centre
            return 0, 0
        x_img, y_img = self.img_coord_fire 
        yaw = (self.current_pose[5] + 2*np.pi) % (2*np.pi)
        self.world_fire_quadrants = [0, 0]

        if abs(x_img-resolutionX/2) > 20:
            self.world_fire_quadrants[0] = np.sign(x_img-resolutionX/2)
        if abs(y_img-resolutionY/2) > 20:
            self.world_fire_quadrants[1] = np.sign(y_img-resolutionY/2)
        self.world_fire_quadrants[1] *= np.sign(yaw)
        self.world_fire_quadrants[0] *= -np.sign(yaw)

        yaw_disturbance = self.world_fire_quadrants[0]*clamp(
            abs(x_img-resolutionX/2), 0, self.MAX_YAW_DISTURBANCE)
        #to fly laft or right
        pitch_disturbance = self.world_fire_quadrants[1]*clamp(
            abs(y_img-resolutionY/2), 0, abs(self.MAX_PITCH_DISTURBANCE)) # to fly forward or backward

        if self.world_fire_quadrants == [0, 0]:
            self.water_to_drop = 15
            if verbose:
                print("Water dropped on fire target: {} at position {}".format(
                    self.target_position[0:2], self.current_pose[0:2]))
            self.img_coord_fire = []
            # Remove the fire we just extinguished from known_fires
            current_pos = self.current_pose[0:2]
            self.known_fires = [f for f in self.known_fires
                                if not (abs(f[0] - current_pos[0]) < 5.0
                                        and abs(f[1] - current_pos[1]) < 5.0)]
            # If more fires are known, go to the nearest one; otherwise return to patrol
            if self.known_fires:
                nearest = min(self.known_fires,
                              key=lambda f: (f[0] - current_pos[0])**2 + (f[1] - current_pos[1])**2)
                print("Re-targeting nearest known fire at: {}".format(nearest))
                self.state = STATE_APPROACH
            else:
                print("All known fires extinguished. Returning to patrol.")
                self.state = STATE_RETURN
            

        return yaw_disturbance, pitch_disturbance

    def fire_detection(self, verbose=True):
        """
        Detects fire and smoke using dual HSV color segmentation:
        - Smoke mask: isolates bright white/grey colors
        - Fire core mask: isolates intense orange/red flame bases
        Both masks are combined and contour detection finds the largest
        fire region. Returns the centroid of the largest detected contour.
        Parameters:
            verbose (bool): whether to print detection status or not
        Returns:
            coord_fire (tuple): (x, y) image coordinates of the largest
            fire centroid, or None if no fire detected
        """
        img = self.get_image_from_camera()
        # Segment the image by color in HSV color space
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Smoke perception where we isolate the bright white/ gray colors
        smoke_lower = np.array([0, 0, 168])
        smoke_upper = np.array([172, 111, 255])
        mask_smoke = cv2.inRange(hsv, smoke_lower, smoke_upper)

        # 2. Fire Core Threshold (Isolates intense orange/red flame bases)
        fire_lower = np.array([0, 100, 150])
        fire_upper = np.array([25, 255, 255])
        mask_fire_core = cv2.inRange(hsv, fire_lower, fire_upper)

        #combining the two masks to get a more comprehensive fire detection
        mask_fire = cv2.bitwise_or(mask_smoke, mask_fire_core)

        fire_ratio = np.round(
            (cv2.countNonZero(mask_fire))/(img.size/3)*100, 2)
        if fire_ratio > 0.15:  # Higher the fire ratio, higher the number of fire in the image

            # Detect the contours on the binary image using cv2.CHAIN_APPROX_NONE
            contours, _ = cv2.findContours(
                image=mask_fire, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_NONE)

            # Approximate contours to polygons + get circles
            contours_poly = [None]*len(contours)
            centers = [None]*len(contours)
            radius = [None]*len(contours)
            radius_max = 0
            for i, c in enumerate(contours):
                contours_poly[i] = cv2.approxPolyDP(c, 3, True)
                centers[i], radius[i] = cv2.minEnclosingCircle(contours_poly[i])
                 # get the center and radius of the minimum enclosing circle for each contour
                if radius[i] > 3 and radius[i] > radius_max:  #3 is the minimum radius threshold
                    coord_fire = centers[i]
                    radius_max = radius[i]
                    if verbose:
                        print(
                            "fire detected, coordinates {}".format(centers[i]))

            if verbose:  # Draw polygonal contour + circles and save the image
                drawing = img.copy()
                for i in range(len(contours)):
                    color = (random.randint(0, 256), random.randint(
                        0, 256), random.randint(0, 256))
                    cv2.drawContours(drawing, contours_poly, i, color)
                    cv2.circle(drawing, (int(centers[i][0]), int(
                        centers[i][1])), int(radius[i]), color, 2)
                #cv2.imwrite("fire_detection.jpg", drawing)
            return coord_fire

    def run(self):
        t1 = self.getTime()
        t2 = self.getTime()
        t3 = self.getTime()

        roll_disturbance = 0
        pitch_disturbance = 0
        yaw_disturbance = 0

        # We add controller args to waypoints and target_altitude variables
        opt_parser = optparse.OptionParser()
        opt_parser.add_option("--patrol_coords", default="11 11, 11 21, 21 21,21 11",
                              help="Specify the patrol coordinates in the format [x1 y1, x2 y2, ...]")
        opt_parser.add_option("--target_altitude", default=42,
                              type=float, help="target altitude of the robot in meters")
        options, _ = opt_parser.parse_args()

        point_list = options.patrol_coords.split(',')
        number_of_waypoints = len(point_list)
        waypoints = []
        for i in range(0, number_of_waypoints):
            waypoints.append([])
            waypoints[i].append(float(point_list[i].split()[0]))
            waypoints[i].append(float(point_list[i].split()[1]))

        target_altitude = options.target_altitude

        while self.step(self.time_step) != -1:

            # Read sensors
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            # GPS-based localization: provides absolute world-frame position used for waypoint navigation and fire world-coordinate estimation
            Xpos, Ypos, altitude = self.gps.getValues()
            roll_acceleration, pitch_acceleration, _ = self.gyro.getValues()
            self.set_position([Xpos, Ypos, altitude, roll, pitch, yaw])

            if self.base_position is None:
                self.base_position = [Xpos, Ypos, altitude]

            # Drop the water from the drone
            if self.water_to_drop > 0:
                self.WaterDropStatus = True
                self.setCustomData(str(self.water_to_drop))
                self.water_to_drop = 0
            else:
                self.setCustomData(str(0))

            if altitude > target_altitude - 1:
                # Motion
                if self.getTime() - t1 > 0.1:
                    if self.state == STATE_PATROL: 
                    
                        #if we already have known fires, we will not patrol 
                        if self.known_fires:
                            self.state = STATE_APPROACH
                        else:
                         yaw_disturbance, pitch_disturbance = self.move_to_target(waypoints)
                    elif self.state == STATE_APPROACH:
                        yaw_disturbance, pitch_disturbance = self.naive_approach()
                    elif self.state == STATE_RETURN:
                        yaw_disturbance, pitch_disturbance = self.move_to_target(
                            [self.base_position[0:2]], verbose_target=False)#verbose_target=False to avoid spamming the console with target reached during the return journey
                        # Check if we've reached base
                        dist_to_base = ((self.current_pose[0] - self.base_position[0])**2 +
                                        (self.current_pose[1] - self.base_position[1])**2)**0.5
                        if dist_to_base < 1.5:
                            print("Returned to base. Resuming patrol.")
                            self.state = STATE_PATROL
                    else:
                        yaw_disturbance, pitch_disturbance = 0, 0
                    t1 = self.getTime()

                # Fire detection
                if self.getTime() - t2 > 1:
                    if not self.WaterDropStatus:
                        detected = self.fire_detection() #storing the result in a temporary variable
                        if detected:
                            self.img_coord_fire = detected
                            # Rough world-coordinate estimate: assume fire is near
                            # the drone's current XY position
                            fire_world_pos = [self.current_pose[0], self.current_pose[1]]
                            is_known = False
                            for f in self.known_fires:
                                if abs(f[0] - fire_world_pos[0]) < 5.0 and abs(f[1] - fire_world_pos[1]) < 5.0:
                                    is_known = True
                                    break
                            if not is_known:
                                self.known_fires.append(fire_world_pos)
                                print("New fire registered at: {}".format(fire_world_pos))
                            if self.state == STATE_PATROL or self.state == STATE_RETURN:
                                self.state = STATE_APPROACH
                    t2 = self.getTime()

                if not self.WaterDropStatus:
                    t3 = self.getTime()
                if self.getTime() - t3 > 15:  # Wait 15 times to avoid detection of the dropping water as smoke
                    self.WaterDropStatus = False

            roll_input = self.K_ROLL_P * \
                clamp(roll, -1, 1) + roll_acceleration + roll_disturbance
            pitch_input = self.K_PITCH_P * \
                clamp(pitch, -1, 1) + pitch_acceleration + pitch_disturbance
            yaw_input = yaw_disturbance
            clamped_difference_altitude = clamp(
                target_altitude - altitude + self.K_VERTICAL_OFFSET, -1, 1)
            vertical_input = self.K_VERTICAL_P * \
                pow(clamped_difference_altitude, 3.0)

            front_left_motor_input = self.K_VERTICAL_THRUST + \
                vertical_input - yaw_input + pitch_input - roll_input
            front_right_motor_input = self.K_VERTICAL_THRUST + \
                vertical_input + yaw_input + pitch_input + roll_input
            rear_left_motor_input = self.K_VERTICAL_THRUST + \
                vertical_input + yaw_input - pitch_input - roll_input
            rear_right_motor_input = self.K_VERTICAL_THRUST + \
                vertical_input - yaw_input - pitch_input + roll_input
            '''
            to go forward (pitch forward), the front motors slightly slow down and the rear motors speed up
            To roll right, the left motors speed up and the right motors slow down
            To yaw, one diagonal pair speeds up while the other slows down
            Altitude: all four motors adjust together
            '''

            self.front_left_motor.setVelocity(front_left_motor_input)
            self.front_right_motor.setVelocity(-front_right_motor_input) #opposite spinning direction for the front right motor
            self.rear_left_motor.setVelocity(-rear_left_motor_input)#opposite spinning direction for the rear left motor
            self.rear_right_motor.setVelocity(rear_right_motor_input)


robot = Mavic()
robot.run()
