from agent.Base_Agent import Base_Agent
from math_ops.Math_Ops import Math_Ops as M
import math
import numpy as np

from strategy.Assignment import role_assignment 
from strategy.Strategy import Strategy 

from formation.Formation import GenerateFormation


class Agent(Base_Agent):
    def __init__(self, host:str, agent_port:int, monitor_port:int, unum:int,
                 team_name:str, enable_log, enable_draw, wait_for_server=True, is_fat_proxy=False) -> None:
        
        # define robot type
        robot_type = (0,1,1,1,2,3,3,3,4,4,4)[unum-1]

        # Initialize base agent
        # Args: Server IP, Agent Port, Monitor Port, Uniform No., Robot Type, Team Name, Enable Log, Enable Draw, play mode correction, Wait for Server, Hear Callback
        super().__init__(host, agent_port, monitor_port, unum, robot_type, team_name, enable_log, enable_draw, True, wait_for_server, None)

        self.global_counter_looper = 0

        self.enable_draw = enable_draw
        self.state = 0  # 0-Normal, 1-Getting up, 2-Kicking
        self.kick_direction = 0
        self.kick_distance = 0
        self.fat_proxy_cmd = "" if is_fat_proxy else None
        self.fat_proxy_walk = np.zeros(3) # filtered walk parameters for fat proxy

        self.init_pos = ([-14,0],[-9,-5],[-9,0],[-9,5],[-5,-5],[-5,0],[-5,5],[-1,-6],[-1,-2.5],[-1,2.5],[-1,6])[unum-1] # initial formation


    def beam(self, avoid_center_circle=False):
        r = self.world.robot
        pos = self.init_pos[:] # copy position list 
        self.state = 0

        # Avoid center circle by moving the player back 
        if avoid_center_circle and np.linalg.norm(self.init_pos) < 2.5:
            pos[0] = -2.3 

        if np.linalg.norm(pos - r.loc_head_position[:2]) > 0.1 or self.behavior.is_ready("Get_Up"):
            self.scom.commit_beam(pos, M.vector_angle((-pos[0],-pos[1]))) # beam to initial position, face coordinate (0,0)
        else:
            if self.fat_proxy_cmd is None: # normal behavior
                self.behavior.execute("Zero_Bent_Knees_Auto_Head")
            else: # fat proxy behavior
                self.fat_proxy_cmd += "(proxy dash 0 0 0)"
                self.fat_proxy_walk = np.zeros(3) # reset fat proxy walk


    def move(self, target_2d=(0,0), orientation=None, is_orientation_absolute=True,
             avoid_obstacles=True, priority_unums=[], is_aggressive=False, timeout=3000):
        '''
        Walk to target position

        Parameters
        ----------
        target_2d : array_like
            2D target in absolute coordinates
        orientation : float
            absolute or relative orientation of torso, in degrees
            set to None to go towards the target (is_orientation_absolute is ignored)
        is_orientation_absolute : bool
            True if orientation is relative to the field, False if relative to the robot's torso
        avoid_obstacles : bool
            True to avoid obstacles using path planning (maybe reduce timeout arg if this function is called multiple times per simulation cycle)
        priority_unums : list
            list of teammates to avoid (since their role is more important)
        is_aggressive : bool
            if True, safety margins are reduced for opponents
        timeout : float
            restrict path planning to a maximum duration (in microseconds)    
        '''
        r = self.world.robot

        if self.fat_proxy_cmd is not None: # fat proxy behavior
            self.fat_proxy_move(target_2d, orientation, is_orientation_absolute) # ignore obstacles
            return

        if avoid_obstacles:
            target_2d, _, distance_to_final_target = self.path_manager.get_path_to_target(
                target_2d, priority_unums=priority_unums, is_aggressive=is_aggressive, timeout=timeout)
        else:
            distance_to_final_target = np.linalg.norm(target_2d - r.loc_head_position[:2])

        self.behavior.execute("Walk", target_2d, True, orientation, is_orientation_absolute, distance_to_final_target) # Args: target, is_target_abs, ori, is_ori_abs, distance





    def kick(self, kick_direction=None, kick_distance=None, abort=False, enable_pass_command=False):
        '''
        Walk to ball and kick

        Parameters
        ----------
        kick_direction : float
            kick direction, in degrees, relative to the field
        kick_distance : float
            kick distance in meters
        abort : bool
            True to abort.
            The method returns True upon successful abortion, which is immediate while the robot is aligning itself. 
            However, if the abortion is requested during the kick, it is delayed until the kick is completed.
        avoid_pass_command : bool
            When False, the pass command will be used when at least one opponent is near the ball
            
        Returns
        -------
        finished : bool
            Returns True if the behavior finished or was successfully aborted.
        '''
        return self.behavior.execute("Dribble",None,None)

        if self.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = self.kick_direction if kick_direction is None else kick_direction
        self.kick_distance = self.kick_distance if kick_distance is None else kick_distance

        if self.fat_proxy_cmd is None: # normal behavior
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort) # Basic_Kick has no kick distance control
        else: # fat proxy behavior
            return self.fat_proxy_kick()


    def kickTarget(self, strategyData, mypos_2d=(0,0),target_2d=(0,0), abort=False, enable_pass_command=False):
        '''
        Walk to ball and kick

        Parameters
        ----------
        kick_direction : float
            kick direction, in degrees, relative to the field
        kick_distance : float
            kick distance in meters
        abort : bool
            True to abort.
            The method returns True upon successful abortion, which is immediate while the robot is aligning itself. 
            However, if the abortion is requested during the kick, it is delayed until the kick is completed.
        avoid_pass_command : bool
            When False, the pass command will be used when at least one opponent is near the ball
            
        Returns
        -------
        finished : bool
            Returns True if the behavior finished or was successfully aborted.
        '''

        # Calculate the vector from the current position to the target position
        vector_to_target = np.array(target_2d) - np.array(mypos_2d)
        
        # Calculate the distance (magnitude of the vector)
        kick_distance = np.linalg.norm(vector_to_target)
        
        # Calculate the direction (angle) in radians
        direction_radians = np.arctan2(vector_to_target[1], vector_to_target[0])
        
        # Convert direction to degrees for easier interpretation (optional)
        kick_direction = np.degrees(direction_radians)


        if strategyData.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = self.kick_direction if kick_direction is None else kick_direction
        self.kick_distance = self.kick_distance if kick_distance is None else kick_distance

        if self.fat_proxy_cmd is None: # normal behavior
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort) # Basic_Kick has no kick distance control
        else: # fat proxy behavior
            return self.fat_proxy_kick()

    def think_and_send(self):
        
        behavior = self.behavior
        strategyData = Strategy(self.world)
        d = self.world.draw

        if strategyData.play_mode == self.world.M_GAME_OVER:
            pass
        elif strategyData.PM_GROUP == self.world.MG_ACTIVE_BEAM:
            self.beam()
        elif strategyData.PM_GROUP == self.world.MG_PASSIVE_BEAM:
            self.beam(True) # avoid center circle
        elif self.state == 1 or (behavior.is_ready("Get_Up") and self.fat_proxy_cmd is None):
            self.state = 0 if behavior.execute("Get_Up") else 1
        else:
            if strategyData.play_mode != self.world.M_BEFORE_KICKOFF:
                self.select_skill(strategyData)
            else:
                pass


        #--------------------------------------- 3. Broadcast
        self.radio.broadcast()

        #--------------------------------------- 4. Send to server
        if self.fat_proxy_cmd is None: # normal behavior
            self.scom.commit_and_send( strategyData.robot_model.get_command() )
        else: # fat proxy behavior
            self.scom.commit_and_send( self.fat_proxy_cmd.encode() ) 
            self.fat_proxy_cmd = ""


    def players_by_distance(self, point_preferences, ball_pos):
        distances = []

        for player_num, pos in point_preferences.items():
            distance = ((pos[0] - ball_pos[0])**2 + (pos[1] - ball_pos[1])**2) ** 0.5
            distances.append((distance, player_num))  # Store (distance, player_num) for sorting

        distances.sort()  # Sorts by distance (first item in tuple)
        
        sorted_players = [player_num for _, player_num in distances]

        return sorted_players



    def get_angle_to_players(self,ball_carrier, teammate_positions, enemy_positions):
        teammate_angles = {}
        enemy_angles = {}

        for player_id, pos in teammate_positions.items():
            dx = pos[0] - ball_carrier[0]
            dy = pos[1] - ball_carrier[1]
            angle = math.atan2(dy, dx)  
            teammate_angles[player_id] = angle

        for idx, pos in enumerate(enemy_positions):
            dx = pos[0] - ball_carrier[0]
            dy = pos[1] - ball_carrier[1]
            angle = math.atan2(dy, dx)  
            enemy_angles[idx] = angle

    
        return teammate_angles, enemy_angles



    def get_distance(self, p1, p2):
        p1_rounded = [round(p1[0], 1), round(p1[1], 1)]
        p2_rounded = [round(p2[0], 1), round(p2[1], 1)]
        return math.hypot(p1_rounded[0] - p2_rounded[0], p1_rounded[1] - p2_rounded[1])

    def find_pass_target(self, ball_carrier_pos, teammate_positions, enemy_positions,
                    initial_angle_margin=30, min_angle_margin=0, step=-5,
                    max_enemy_pass_distance=3.0):
        """
        Find the nearest open player to pass to, considering enemy positions.
        Returns: (player_id, position) or (None, None) if no target found
        """
        drawer = self.world.draw

        drawer.clear("pass_debug")
        drawer.clear("blocked_players")
        drawer.clear("open_players")
        

        ball_carrier_pos_rounded = [round(ball_carrier_pos[0], 1), round(ball_carrier_pos[1], 1)]

        

        ball_carrier_id = None
        min_dist = float('inf')
        
        for pid, pos in teammate_positions.items():
            if pos is not None:

                pos_rounded = [round(pos[0], 1), round(pos[1], 1)]
                dist = np.linalg.norm(np.array(pos_rounded) - np.array(ball_carrier_pos_rounded))
                if dist < min_dist:
                    min_dist = dist
                    ball_carrier_id = pid

        

        available_teammates = {}
        for pid, pos in teammate_positions.items():
            if pid != ball_carrier_id and pos is not None:

                pos_rounded = [round(pos[0], 1), round(pos[1], 1)]
                available_teammates[pid] = pos_rounded
        

        
        if not available_teammates:

            return None, None
        

        teammate_angles, enemy_angles_dict = self.get_angle_to_players(ball_carrier_pos_rounded, available_teammates, enemy_positions)
        

        enemy_data = []
        for enemy_pos in enemy_positions:
            if enemy_pos is None:
                continue
                
            # Round enemy position
            enemy_pos_rounded = [round(enemy_pos[0], 1), round(enemy_pos[1], 1)]
            dx = enemy_pos_rounded[0] - ball_carrier_pos_rounded[0]
            dy = enemy_pos_rounded[1] - ball_carrier_pos_rounded[1]
            distance = math.hypot(dx, dy)
            angle = math.atan2(dy, dx)
            

            angle_diff = abs(math.degrees(angle))  
            if angle_diff <= 90 and distance <= 10:  
                enemy_data.append({
                    'pos': enemy_pos_rounded,
                    'angle': angle,
                    'distance': distance
                })
        

        

        for enemy in enemy_data:
            drawer.circle(enemy['pos'], 0.3, 2, drawer.Color.red, "pass_debug")
            drawer.annotation(enemy['pos'], f"Threat", drawer.Color.red, "pass_debug")
        

        teammate_distances = {
            pid: self.get_distance(ball_carrier_pos_rounded, pos)
            for pid, pos in available_teammates.items()
        }
        
        angle_margin = initial_angle_margin
        while angle_margin >= min_angle_margin:
            valid_targets = []
            

            
            for pid, teammate_angle in teammate_angles.items():
                teammate_pos = available_teammates[pid]
                is_blocked = False
                blocking_enemy = None
                

                for enemy in enemy_data:
                    enemy_angle = enemy['angle']
                    enemy_pos = enemy['pos']
                    
                    angle_diff = abs((math.degrees(teammate_angle - enemy_angle) + 180) % 360 - 180)
                    if angle_diff <= angle_margin:

                        distance_to_pass_line = self.distance_to_line(ball_carrier_pos_rounded, teammate_pos, enemy_pos)
                        
                        if distance_to_pass_line <= max_enemy_pass_distance:
                            is_blocked = True
                            blocking_enemy = enemy_pos
                            break
                
                if is_blocked:

                    drawer.line(ball_carrier_pos_rounded, teammate_pos, 1, drawer.Color.red, "blocked_players")
                    drawer.annotation(teammate_pos, f"Player {pid} Blocked", drawer.Color.red, "blocked_players")
                    if blocking_enemy:

                        closest_point = self.get_closest_point_on_line(ball_carrier_pos_rounded, teammate_pos, blocking_enemy)
                        drawer.line(blocking_enemy, closest_point, 1, drawer.Color.orange, "blocked_players")
                else:
                    valid_targets.append(pid)

                    drawer.line(ball_carrier_pos_rounded, teammate_pos, 1, drawer.Color.light_green, "open_players")
                    drawer.annotation(teammate_pos, f"Player {pid} Open", drawer.Color.light_green, "open_players")
            
            if valid_targets:

                closest_pid = min(valid_targets, key=lambda pid: teammate_distances[pid])
                closest_pos = available_teammates[closest_pid]

                drawer.circle(closest_pos, 0.6, 3, drawer.Color.green, "pass_debug")
                drawer.annotation(closest_pos, f"PASS TO Player {closest_pid}", drawer.Color.green, "pass_debug")
                
                return closest_pid, closest_pos
            
            angle_margin += step 
        
        return None, None  

    def distance_to_line(self, line_start, line_end, point):
        """
        Calculate the shortest distance from a point to a line segment.
        
        Parameters:
        - line_start: start point of line [x, y]
        - line_end: end point of line [x, y] 
        - point: point to calculate distance from [x, y]
        
        Returns:
        - distance: shortest distance from point to line
        """
        x0, y0 = point
        x1, y1 = line_start
        x2, y2 = line_end
        

        line_vec = [x2 - x1, y2 - y1]
        

        point_vec = [x0 - x1, y0 - y1]

        line_length_sq = line_vec[0]**2 + line_vec[1]**2
        
        if line_length_sq == 0:
            return math.hypot(point_vec[0], point_vec[1])
        

        t = max(0, min(1, (point_vec[0]*line_vec[0] + point_vec[1]*line_vec[1]) / line_length_sq))
        

        closest_point = [x1 + t * line_vec[0], y1 + t * line_vec[1]]
        

        return math.hypot(closest_point[0] - x0, closest_point[1] - y0)

    def get_enemy_distances(self,ball_carrier, enemy_positions):
        distances = []
        for pos in enemy_positions:
            dx = pos[0] - ball_carrier[0]
            dy = pos[1] - ball_carrier[1]
            distance = math.hypot(dx, dy)
            distances.append(distance)

        distances.sort()    
        return distances
    
    import math

    def move_toward_goal(self, ball_position, goal_position, distance=0.5):
        dx = goal_position[0] - ball_position[0]
        dy = goal_position[1] - ball_position[1]
        length = math.hypot(dx, dy)

        if length == 0:
            return ball_position 
        
        unit_dx = dx / length
        unit_dy = dy / length

        new_x = ball_position[0] + unit_dx * distance
        new_y = ball_position[1] + unit_dy * distance

        return [new_x, new_y]

    def calculate_orientation(self, ballPos, EndPos):
        angle_rad = math.atan2(ballPos[1] - EndPos[1], ballPos[0] - ballPos[1])
        angle_deg = math.degrees(angle_rad)
        return angle_deg

    def select_skill(self, strategyData):
        drawer = self.world.draw
        path_draw_options = self.path_manager.draw_options

        # Role Assignment
        if strategyData.active_player_unum == strategyData.robot_model.unum:
            drawer.annotation((0, 10.5), "Role Assignment Phase", drawer.Color.yellow, "status")
        else:
            drawer.clear("status")

        # Formation logic
        formation_positions = GenerateFormation(strategyData.play_mode, self.world.ball_abs_pos[:2], self.world)
        point_preferences, formation_number = role_assignment(strategyData.teammate_positions, formation_positions)
        strategyData.my_desired_position = point_preferences[strategyData.player_unum]
        strategyData.my_desired_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)

        drawer.line(strategyData.mypos, strategyData.my_desired_position, 2, drawer.Color.blue, "target line")

        if (not strategyData.IsFormationReady(point_preferences) and strategyData.ball_dist > 1):
            return self.move(strategyData.my_desired_position, orientation=strategyData.my_desired_orientation)

        # Game is playing
        if strategyData.play_mode == self.world.M_PLAY_ON:
            ball_pos = self.world.ball_abs_pos[:2]
            my_number = strategyData.player_unum
            teammate_positions = strategyData.teammate_positions
            teammate_positions = [x if x is not None else [-16, 0] for x in teammate_positions]
            opponent_positions = strategyData.opponent_positions
            opponent_positions = [x if x is not None else [25, 0] for x in opponent_positions]

            # Convert teammate_positions list to dict for your existing functions
            teammate_positions_dict = {i+1: pos for i, pos in enumerate(teammate_positions) if pos is not None}
            
            closest_players_to_ball = self.players_by_distance(point_preferences, ball_pos)
            ball_carrier = closest_players_to_ball[0]

            if my_number == ball_carrier:
                goal_pos = [15.5, 0]  


                enemy_distances = self.get_enemy_distances(ball_pos, opponent_positions)
                closest_enemy_distance = enemy_distances[0] if enemy_distances else float('inf')
                

                if closest_enemy_distance <= 5.0:
                    print(f"Enemy within 5m ({closest_enemy_distance:.2f}m)! Looking for pass target...")
                    

                    pass_target_id, pass_target_pos = self.find_pass_target(ball_pos, teammate_positions_dict, opponent_positions)
                    
                    if pass_target_pos is not None:

                        print(f"PASSING to Player {pass_target_id} at {pass_target_pos} - enemy pressure detected")
                        
                        drawer.line(ball_pos, pass_target_pos, 3, drawer.Color.green, "pass target")
                        drawer.annotation(pass_target_pos, f"PASS TO Player {pass_target_id}", drawer.Color.green, "pass target label")
                        

                        drawer.circle(pass_target_pos, 0.5, 2, drawer.Color.green, "pass target circle")
                        
                        return self.kickTarget(strategyData, strategyData.mypos, pass_target_pos, enable_pass_command=True)
                    else:

                        print("No open pass target found! Moving toward goal under pressure")
                        
                        target_pos = self.move_toward_goal(ball_pos, goal_pos, distance=0)
                        orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(goal_pos)
                        

                        drawer.line(strategyData.mypos, target_pos, 2, drawer.Color.yellow, "dribble under pressure")
                        drawer.annotation(target_pos, "DRIBBLE (NO PASS)", drawer.Color.yellow, "dribble label")
                        
                        return self.move(target_pos, orientation)

                distance_to_goal = self.get_distance(ball_pos, goal_pos)
                has_clear_shot = (closest_enemy_distance > 3) and (distance_to_goal < 5)

                if has_clear_shot:
                    return self.kickTarget(strategyData, strategyData.mypos, goal_pos)

                target_pos = self.move_toward_goal(ball_pos, goal_pos, distance=0)
                orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(goal_pos)
                return self.move(target_pos, orientation)

            else:
                strategyData.my_desired_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(
                    point_preferences[ball_carrier]
                )
                return self.move(strategyData.my_desired_position, strategyData.my_desired_orientation)

        orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)
        return self.move(strategyData.mypos, orientation)

    
    def getPositionOnLine(self ,pos1, pos2, percentage):
        """
        Calculate a position on the line between pos1 and pos2
        
        Args:
            pos1: tuple (x1, y1) - starting point
            pos2: tuple (x2, y2) - ending point  
            percentage: float - percentage from pos1 toward pos2 (0-100)
        
        Returns:
            tuple (x, y) - the calculated position
        """
        # Convert percentage to decimal (0.0 to 1.0)
        t = percentage / 100.0
        
        # Calculate the position using linear interpolation
        x = pos1[0] + t * (pos2[0] - pos1[0])
        y = pos1[1] + t * (pos2[1] - pos1[1])
        
        return (x, y) 

    #--------------------------------------- Fat proxy auxiliary methods


    def fat_proxy_kick(self):
        w = self.world
        r = self.world.robot 
        ball_2d = w.ball_abs_pos[:2]
        my_head_pos_2d = r.loc_head_position[:2]

        if np.linalg.norm(ball_2d - my_head_pos_2d) < 0.25:
            # fat proxy kick arguments: power [0,10]; relative horizontal angle [-180,180]; vertical angle [0,70]
            self.fat_proxy_cmd += f"(proxy kick 10 {M.normalize_deg( self.kick_direction  - r.imu_torso_orientation ):.2f} 20)" 
            self.fat_proxy_walk = np.zeros(3) # reset fat proxy walk
            return True
        else:
            self.fat_proxy_move(ball_2d-(-0.1,0), None, True) # ignore obstacles
            return False


    def fat_proxy_move(self, target_2d, orientation, is_orientation_absolute):
        r = self.world.robot

        target_dist = np.linalg.norm(target_2d - r.loc_head_position[:2])
        target_dir = M.target_rel_angle(r.loc_head_position[:2], r.imu_torso_orientation, target_2d)

        if target_dist > 0.1 and abs(target_dir) < 8:
            self.fat_proxy_cmd += (f"(proxy dash {100} {0} {0})")
            return

        if target_dist < 0.1:
            if is_orientation_absolute:
                orientation = M.normalize_deg( orientation - r.imu_torso_orientation )
            target_dir = np.clip(orientation, -60, 60)
            self.fat_proxy_cmd += (f"(proxy dash {0} {0} {target_dir:.1f})")
        else:
            self.fat_proxy_cmd += (f"(proxy dash {20} {0} {target_dir:.1f})")