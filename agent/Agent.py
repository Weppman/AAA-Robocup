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



    def get_distance(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def find_pass_target(self, ball_carrier, teammate_positions, enemy_positions,
                        initial_angle_margin=30, min_angle_margin=0, step=-5):

        # Use your existing function to get angles
        teammate_angles, enemy_angles = self.get_angle_to_players(ball_carrier, teammate_positions, enemy_positions)

        # Convert enemy_angles dict to a list of just angle values (we don't care about enemy IDs here)
        enemy_angles = list(enemy_angles.values())

        # Compute distances to teammates once
        teammate_distances = {
            pid: self.get_distance(ball_carrier, pos)
            for pid, pos in teammate_positions.items()
        }

        angle_margin = initial_angle_margin
        while angle_margin >= min_angle_margin:
            valid_targets = []

            for pid, teammate_angle in teammate_angles.items():
                # Check if any enemy is within ±angle_margin degrees
                is_blocked = any(
                    abs((math.degrees(teammate_angle - enemy_angle) + 180) % 360 - 180) <= angle_margin
                    for enemy_angle in enemy_angles
                )
                if not is_blocked:
                    valid_targets.append(pid)

            if valid_targets:
                # Return the coordinates of the closest valid teammate
                closest_pid = min(valid_targets, key=lambda pid: teammate_distances[pid])
                return teammate_positions[closest_pid]

            angle_margin += step  # Relax the constraint

        return None  # No valid pass target found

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

    def move_toward_goal(self, ball_position, goal_position, distance=2):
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


    def select_skill(self,strategyData):
        #--------------------------------------- 2. Decide action
        drawer = self.world.draw
        path_draw_options = self.path_manager.draw_options


        #------------------------------------------------------
        #Role Assignment
        if strategyData.active_player_unum == strategyData.robot_model.unum: # I am the active player 
            drawer.annotation((0,10.5), "Role Assignment Phase" , drawer.Color.yellow, "status")
        else:
            drawer.clear("status")

        formation_positions = GenerateFormation(strategyData.play_mode, self.world.ball_abs_pos[:2], self.world)
        point_preferences, formation_number = role_assignment(strategyData.teammate_positions, formation_positions)
        strategyData.my_desired_position = point_preferences[strategyData.player_unum]
        strategyData.my_desried_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)


        drawer.line(strategyData.mypos, strategyData.my_desired_position, 2,drawer.Color.blue,"target line")

        if not strategyData.IsFormationReady(point_preferences):
            return self.move(strategyData.my_desired_position, orientation=strategyData.my_desried_orientation)

        ball_pos = self.world.ball_abs_pos[:2]
        my_number = strategyData.player_unum
        teammate_positions = strategyData.teammate_positions
        teammate_positions = [x if x is not None else [-16,0] for x in teammate_positions]
        opponent_positions = strategyData.opponent_positions
        opponent_positions = [x if x is not None else [16,0] for x in teammate_positions]

        if(strategyData.play_mode == self.world.M_PLAY_ON):
            if(formation_number[my_number] == 0):
                orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(ball_pos)
                position = self.getPositionOnLine([-14.5,0], ball_pos, 10)
                return self.move(position, orientation)
            closest_player_too_ball = self.players_by_distance(point_preferences, ball_pos)
            ball_carrier = closest_player_too_ball[0]
            if(formation_number[my_number] == ball_carrier):
                enenmy_distances = self.get_enemy_distances(ball_pos,opponent_positions)
                if(enenmy_distances[0] < 5 ):
                    pass_target = self.find_pass_target(ball_carrier, point_preferences, opponent_positions)
                    orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(pass_target)

                    return self.kick(pass_target)



                else:
                    kick_target = self.move_toward_goal(ball_pos, [15,0])
                    orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget([15,0])

                    return self.kick(kick_target,orientation)





            else:
                strategyData.my_desired_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(point_preferences[closest_player_too_ball[0]])
                return self.move(strategyData.my_desired_position, strategyData.my_desired_orientation)
            
            


            
        # elif(strategyData.play_mode == self.world.M_OUR_FREE_KICK):
        #     if():

        






























        print("Doing end of run move")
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