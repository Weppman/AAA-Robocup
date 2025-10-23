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
        super().__init__(host, agent_port, monitor_port, unum, robot_type, team_name, enable_log, enable_draw, True, wait_for_server, None)

        self.global_counter_looper = 0
        self.enable_draw = enable_draw
        self.state = 0  # 0-Normal, 1-Getting up, 2-Kicking
        self.kick_direction = 0
        self.kick_distance = 0
        self.fat_proxy_cmd = "" if is_fat_proxy else None

        self.fat_proxy_walk = np.zeros(3) # filtered walk parameters for fat proxy

        self.init_pos = ([-14,0],[-9,-5],[-9,0],[-9,6],[-5,-5],[-5,0],[-5,5],[-1,-6],[-1,-2.5],[-1,2.5],[-1,6])[unum-1] # initial formation

        self.current_waypoint = None
        self.final_target = None
        self.using_waypoint = False
        self.previous_position = None     
        
        # Ball possession and communication system
        self.is_ball_carrier = False
        self.pass_in_progress = False
        self.pass_target_id = None
        self.pass_sender_id = None
        self.waiting_for_pass = False
        self.last_ball_carrier_id = None
        self.pass_start_time = 0
        self.PASS_TIMEOUT = 3.0  # seconds
        self.BALL_CARRIER_DISTANCE = 0.5  # meters to be considered ball carrier

        # Dribbling alignment parameters
        self.dribble_alignment_angle = 15.0  # degrees tolerance for alignment
        self.dribble_behind_distance = 0.3  # distance behind ball for dribbling

        # Shooting parameters
        self.SHOOTING_DISTANCE = 6.0  # meters from goal to consider shooting
        self.MAX_SHOOTING_ANGLE = 30.0  # degrees from goal center to consider shooting
        self.last_shoot_time = 0
        self.shot_attempts = 0


    def beam(self, avoid_center_circle=False):
        r = self.world.robot
        pos = self.init_pos[:]
        self.state = 0

        # Reset ball possession state
        self.is_ball_carrier = False
        self.pass_in_progress = False
        self.waiting_for_pass = False
        self.pass_target_id = None
        self.pass_sender_id = None

        if avoid_center_circle and np.linalg.norm(self.init_pos) < 2.5:
            pos[0] = -2.3 

        if np.linalg.norm(pos - r.loc_head_position[:2]) > 0.1 or self.behavior.is_ready("Get_Up"):
            self.scom.commit_beam(pos, M.vector_angle((-pos[0],-pos[1])))
        else:
            if self.fat_proxy_cmd is None:
                self.behavior.execute("Zero_Bent_Knees_Auto_Head")
            else:
                self.fat_proxy_cmd += "(proxy dash 0 0 0)"
                self.fat_proxy_walk = np.zeros(3)

    def move(self, target_2d=(0,0), orientation=None, is_orientation_absolute=True,
             avoid_obstacles=True, priority_unums=[], is_aggressive=False, timeout=3000):
        r = self.world.robot

        if self.fat_proxy_cmd is not None:
            self.fat_proxy_move(target_2d, orientation, is_orientation_absolute)
            return

        if avoid_obstacles:
            target_2d, _, distance_to_final_target = self.path_manager.get_path_to_target(
                target_2d, priority_unums=priority_unums, is_aggressive=is_aggressive, timeout=timeout)
        else:
            distance_to_final_target = np.linalg.norm(target_2d - r.loc_head_position[:2])

        self.behavior.execute("Walk", target_2d, True, orientation, is_orientation_absolute, distance_to_final_target)

    def avoid_ball_while_moving(self, target_2d, strategyData, safe_distance=1.2):
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        
        self.world.draw.clear("ball_avoidance")
        self.world.draw.clear("safe_path")
        
        self.world.draw.circle(ball_pos, safe_distance, 1, self.world.draw.Color.orange, "ball_avoidance")
        self.world.draw.annotation(ball_pos, "BALL SAFE ZONE", self.world.draw.Color.orange, "ball_avoidance")
        
        if self.is_path_safe(my_pos, target_2d, ball_pos, safe_distance):
            self.world.draw.line(my_pos, target_2d, 2, self.world.draw.Color.green, "safe_path")
            self.world.draw.annotation(target_2d, "SAFE PATH", self.world.draw.Color.green, "safe_path")
            return target_2d
        
        waypoint = self.calculate_avoidance_waypoint(my_pos, target_2d, ball_pos, safe_distance)
        
        self.world.draw.line(my_pos, waypoint, 2, self.world.draw.Color.yellow, "safe_path")
        self.world.draw.line(waypoint, target_2d, 2, self.world.draw.Color.yellow, "safe_path")
        self.world.draw.circle(waypoint, 0.3, 2, self.world.draw.Color.yellow, "ball_avoidance")
        self.world.draw.annotation(waypoint, "AVOIDANCE WAYPOINT", self.world.draw.Color.yellow, "ball_avoidance")
        
        return waypoint

    def is_path_safe(self, start_pos, end_pos, ball_pos, safe_distance):
        path_vector = np.array(end_pos) - np.array(start_pos)
        path_length = np.linalg.norm(path_vector)
        
        if path_length == 0:
            return True
        
        path_direction = path_vector / path_length
        to_ball = np.array(ball_pos) - np.array(start_pos)
        t = np.dot(to_ball, path_direction) / path_length
        t = max(0, min(1, t))
        
        closest_point = np.array(start_pos) + t * path_vector
        distance_to_ball = np.linalg.norm(closest_point - np.array(ball_pos))
        
        return distance_to_ball >= safe_distance

    def calculate_avoidance_waypoint(self, start_pos, end_pos, ball_pos, safe_distance):
        start_pos = np.array(start_pos)
        end_pos = np.array(end_pos)
        ball_pos = np.array(ball_pos)
        
        current_distance_to_ball = np.linalg.norm(start_pos - ball_pos)
        
        if current_distance_to_ball < safe_distance:
            away_from_ball = start_pos - ball_pos
            if np.linalg.norm(away_from_ball) < 0.1:
                away_from_ball = np.array([1.0, 0.0])
            else:
                away_from_ball = away_from_ball / np.linalg.norm(away_from_ball)
            
            escape_point = ball_pos + away_from_ball * (safe_distance + 2.0)
            return escape_point
        
        ball_to_target = end_pos - ball_pos
        if np.linalg.norm(ball_to_target) > 0:
            ball_to_target = ball_to_target / np.linalg.norm(ball_to_target)
        
        perp = np.array([-ball_to_target[1], ball_to_target[0]])
        
        waypoint1 = ball_pos + (ball_to_target * safe_distance) + (perp * (safe_distance + 1.0))
        waypoint2 = ball_pos + (ball_to_target * safe_distance) - (perp * (safe_distance + 1.0))
        
        dist1 = np.linalg.norm(waypoint1 - start_pos)
        dist2 = np.linalg.norm(waypoint2 - start_pos)
        
        return waypoint1 if dist1 < dist2 else waypoint2
        
    def careful_move_near_ball(self, target_2d, ball_pos, min_safe_distance=0.3):
        current_pos = self.world.robot.loc_head_position[:2]
        distance_to_ball = np.linalg.norm(np.array(current_pos) - np.array(ball_pos))
        
        if distance_to_ball < 0.5:
            to_target = np.array(target_2d) - np.array(current_pos)
            if np.linalg.norm(to_target) > 0:
                to_target_dir = to_target / np.linalg.norm(to_target)
                safe_target = np.array(current_pos) + to_target_dir * 0.1
                return safe_target
        
        return target_2d

    def is_player_stuck(self, current_pos, previous_pos, threshold=0.1):
        if not hasattr(self, 'previous_position'):
            self.previous_position = current_pos
            return False
        
        distance_moved = np.linalg.norm(np.array(current_pos) - np.array(self.previous_position))
        self.previous_position = current_pos
        
        return distance_moved < threshold

    def is_ball_in_path(self, start_pos, end_pos, ball_pos, proximity_threshold=2.0):
        path_vector = np.array(end_pos) - np.array(start_pos)
        path_length = np.linalg.norm(path_vector)
        
        if path_length == 0:
            return False
        
        path_direction = path_vector / path_length
        to_ball = np.array(ball_pos) - np.array(start_pos)
        t = np.dot(to_ball, path_direction) / path_length
        t = max(0, min(1, t))
        
        closest_point = np.array(start_pos) + t * path_vector
        distance_to_path = np.linalg.norm(closest_point - np.array(ball_pos))
        
        return distance_to_path < proximity_threshold and t > 0.1 and t < 0.9

    def kick(self, kick_direction=None, kick_distance=None, abort=False, enable_pass_command=False):
        return self.behavior.execute("Dribble",None,None)

    def kickTarget(self, strategyData, mypos_2d=(0,0), target_2d=(0,0), abort=False, enable_pass_command=False):
        vector_to_target = np.array(target_2d) - np.array(mypos_2d)
        kick_distance = np.linalg.norm(vector_to_target)
        direction_radians = np.arctan2(vector_to_target[1], vector_to_target[0])
        kick_direction = np.degrees(direction_radians)

        if strategyData.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = self.kick_direction if kick_direction is None else kick_direction
        self.kick_distance = self.kick_distance if kick_distance is None else kick_distance

        if self.fat_proxy_cmd is None:
            if kick_distance < 1.0:
                return self.behavior.execute("Dribble", self.kick_direction, abort)
            else:
                print("KICK TARGET DISTANCE:", kick_distance)
                return self.behavior.execute("Basic_Kick", self.kick_direction, abort)
        else:
            return self.fat_proxy_kick()

    def think_and_send(self):
        behavior = self.behavior
        strategyData = Strategy(self.world)
        d = self.world.draw

        strategyData.opponent_positions = [x if x is not None else [-16,0] for x in strategyData.opponent_positions]
        strategyData.teammate_positions = [x if x is not None else [-16,0] for x in strategyData.teammate_positions]

        if strategyData.play_mode == self.world.M_GAME_OVER:
            pass
        elif strategyData.PM_GROUP == self.world.MG_ACTIVE_BEAM:
            self.beam()
        elif strategyData.PM_GROUP == self.world.MG_PASSIVE_BEAM:
            self.beam(True)
        elif self.state == 1 or (behavior.is_ready("Get_Up") and self.fat_proxy_cmd is None):
            self.state = 0 if behavior.execute("Get_Up") else 1
        else:
            if strategyData.play_mode != self.world.M_BEFORE_KICKOFF:
                self.select_skill(strategyData)
            else:
                pass

        self.update_ball_possession_state(strategyData)
        self.radio.broadcast()

        if self.fat_proxy_cmd is None:
            self.scom.commit_and_send(strategyData.robot_model.get_command())
        else:
            self.scom.commit_and_send(self.fat_proxy_cmd.encode())
            self.fat_proxy_cmd = ""

    # ==================== SHOOTING SYSTEM ====================

    def should_shoot_at_goal(self, strategyData, ball_pos, my_pos):
        """Enhanced shooting conditions with better positioning awareness"""
        goal_pos = [15.5, 0]
        
        # Calculate distances and angles
        distance_to_goal = np.linalg.norm(np.array(ball_pos) - np.array(goal_pos))
        distance_to_ball = np.linalg.norm(np.array(my_pos) - np.array(ball_pos))
        
        ball_to_goal_vector = np.array(goal_pos) - np.array(ball_pos)
        ball_to_goal_angle = np.degrees(np.arctan2(ball_to_goal_vector[1], ball_to_goal_vector[0]))
        
        # Calculate angle from ball to goal center
        goal_angle_from_ball = abs(ball_to_goal_angle)
        
        # Check if we're behind the ball for shooting
        ball_to_goal = np.array(goal_pos) - np.array(ball_pos)
        ball_to_player = np.array(my_pos) - np.array(ball_pos)
        is_behind_ball = np.dot(ball_to_goal, ball_to_player) < 0
        
        # Enhanced shooting conditions
        within_shooting_distance = distance_to_goal <= self.SHOOTING_DISTANCE
        good_shooting_angle = goal_angle_from_ball <= self.MAX_SHOOTING_ANGLE
        is_ball_carrier = self.is_ball_carrier or strategyData.player_unum == self.get_closest_player_to_ball(strategyData)
        good_kicking_position = distance_to_ball <= 0.5 and is_behind_ball
        
        # Debug visualization
        if self.enable_draw:
            self.world.draw.clear("shooting_debug")
            
            # Show shooting zone
            if within_shooting_distance:
                self.world.draw.circle(goal_pos, self.SHOOTING_DISTANCE, 1, self.world.draw.Color.yellow, "shooting_debug")
                self.world.draw.annotation([goal_pos[0], goal_pos[1] - self.SHOOTING_DISTANCE - 1], 
                                        f"SHOOT RANGE: {distance_to_goal:.1f}m", 
                                        self.world.draw.Color.yellow, "shooting_debug")
            
            # Show position status
            pos_color = self.world.draw.Color.green if is_behind_ball else self.world.draw.Color.red
            pos_text = "GOOD POSITION" if is_behind_ball else "NEED BETTER POSITION"
            self.world.draw.annotation([my_pos[0], my_pos[1] + 0.8], pos_text, pos_color, "shooting_debug")
            
            # Show shooting readiness
            if within_shooting_distance and good_shooting_angle and is_ball_carrier and good_kicking_position:
                self.world.draw.annotation(my_pos, "READY TO SHOOT!", self.world.draw.Color.red, "shooting_debug")
                self.world.draw.line(ball_pos, goal_pos, 3, self.world.draw.Color.red, "shooting_debug")
        
        return (within_shooting_distance and 
                good_shooting_angle and 
                is_ball_carrier and 
                good_kicking_position)

    def execute_shooting_behavior(self, strategyData):
        """Execute shooting behavior when conditions are favorable"""
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        goal_pos = [15.5, 0]
        
        if self.should_shoot_at_goal(strategyData, ball_pos, my_pos):
            current_time = self.world.time_local_ms / 1000.0
            
            # Prevent rapid consecutive shots
            if current_time - self.last_shoot_time < 1.0:
                return False
                
            distance_to_ball = np.linalg.norm(np.array(my_pos) - np.array(ball_pos))
            
            # IMPROVED: Better shooting preparation - get to optimal position quickly
            if distance_to_ball > 0.25:  # Need to be closer to ball for good kick
                if self.enable_draw:
                    self.world.draw.annotation(my_pos, f"PREPARING SHOT: {distance_to_ball:.2f}m", 
                                            self.world.draw.Color.yellow, "shooting_prep")
                
                # Calculate optimal shooting position - behind the ball relative to goal
                ball_to_goal = np.array(goal_pos) - np.array(ball_pos)
                ball_to_goal_length = np.linalg.norm(ball_to_goal)
                
                if ball_to_goal_length > 0:
                    behind_direction = -ball_to_goal / ball_to_goal_length
                else:
                    behind_direction = np.array([-1.0, 0.0])
                
                # Position 0.2m behind ball for optimal shooting
                shooting_position = np.array(ball_pos) + behind_direction * 0.2
                
                # Face the goal while approaching
                orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(goal_pos)
                
                # Use direct movement to get into position quickly
                return self.move(shooting_position, orientation=orientation, avoid_obstacles=False)
            
            # Now we're in perfect position - execute the shot immediately
            self.shot_attempts += 1
            self.last_shoot_time = current_time
            
            if self.enable_draw:
                self.world.draw.annotation(my_pos, f"SHOOTING! #{self.shot_attempts}", 
                                        self.world.draw.Color.red, "shot_attempt")
                self.world.draw.line(ball_pos, goal_pos, 3, self.world.draw.Color.red, "shot_line")
                self.world.draw.circle(my_pos, 0.1, 2, self.world.draw.Color.red, "shoot_position")
            
            # Shoot directly at goal with maximum power
            return self.kickTarget(strategyData, my_pos, goal_pos, enable_pass_command=False)
        
        return False

    # ==================== PASSING SYSTEM ====================
    
    def should_wait_for_pass(self):
        return self.waiting_for_pass

    def should_initiate_pass(self, strategyData):
        if not (self.is_ball_carrier or strategyData.player_unum == self.get_closest_player_to_ball(strategyData)):
            return False
            
        ball_pos = self.world.ball_abs_pos[:2]
        enemy_distances = self.get_enemy_distances(ball_pos, strategyData.opponent_positions)
        closest_enemy_distance = enemy_distances[0] if enemy_distances else float('inf')
        
        return closest_enemy_distance >= 5.0

    def execute_pass_behavior(self, strategyData):
        if not (self.is_ball_carrier or strategyData.player_unum == self.get_closest_player_to_ball(strategyData)):
            return False
            
        ball_pos = self.world.ball_abs_pos[:2]
        enemy_distances = self.get_enemy_distances(ball_pos, strategyData.opponent_positions)
        closest_enemy_distance = enemy_distances[0] if enemy_distances else float('inf')
        
        should_consider_passing = closest_enemy_distance <= 1.5
        
        if not should_consider_passing:
            self.execute_dribble_behavior(strategyData)
            return True
        
        teammate_positions_dict = self.get_teammate_positions_dict(strategyData)
        
        pass_target_id, pass_target_pos = self.find_pass_target(ball_pos, teammate_positions_dict, 
                                                            strategyData.opponent_positions,
                                                            min_pass_distance=1.5)
        
        if pass_target_id is not None and pass_target_id != self.world.robot.unum:
            self.initiate_pass_to_player(pass_target_id, pass_target_pos, strategyData)
            return True
        else:
            if self.enable_draw:
                self.world.draw.annotation(strategyData.mypos, "NO PASS TARGETS - DRIBBLING", 
                                        self.world.draw.Color.orange, "dribble_fallback")
            self.execute_dribble_behavior(strategyData)
            return True

    def update_ball_possession_state(self, strategyData):
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        ball_dist = np.linalg.norm(np.array(ball_pos) - np.array(my_pos))
        
        was_ball_carrier = self.is_ball_carrier
        self.is_ball_carrier = ball_dist < self.BALL_CARRIER_DISTANCE
        
        if self.is_ball_carrier and not was_ball_carrier:
            self.broadcast_ball_possession(True)
            self.pass_in_progress = False
            self.waiting_for_pass = False
        elif was_ball_carrier and not self.is_ball_carrier:
            self.broadcast_ball_possession(False)
        
        current_time = self.world.time_local_ms / 1000.0
        if self.waiting_for_pass and current_time - self.pass_start_time > self.PASS_TIMEOUT:
            self.waiting_for_pass = False
            self.pass_sender_id = None

    # ==================== DRIBBLING SYSTEM ====================

    def execute_dribble_behavior(self, strategyData):
        """Execute dribbling with proper orientation toward goal"""
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        goal_pos = [15.5, 0]
        
        # First check if we should shoot instead of dribbling
        if self.execute_shooting_behavior(strategyData):
            return True
        
        distance_to_ball = np.linalg.norm(np.array(my_pos) - np.array(ball_pos))
        
        # CRITICAL FIX: Always ensure we're close enough to the ball
        if distance_to_ball > 0.4:
            if self.enable_draw:
                self.world.draw.annotation(my_pos, f"APPROACHING BALL: {distance_to_ball:.2f}m", 
                                        self.world.draw.Color.cyan, "approach")
            
            # Move to ideal dribbling position behind the ball
            ideal_position = self.calculate_proper_dribble_position(ball_pos, goal_pos)
            
            # Face the ball while approaching
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(ball_pos)
            
            return self.move(ideal_position, orientation=orientation, avoid_obstacles=False)
        
        # Calculate the ideal position behind the ball relative to goal
        ideal_position = self.calculate_proper_dribble_position(ball_pos, goal_pos)
        
        # Check if we're properly aligned for dribbling
        is_properly_aligned = self.is_properly_aligned_for_dribble(my_pos, ball_pos, goal_pos)
        
        if distance_to_ball < 0.4 and is_properly_aligned:
            # We're close and properly aligned - push toward goal
            if self.enable_draw:
                self.world.draw.clear("dribble")
                self.world.draw.line(ball_pos, goal_pos, 3, self.world.draw.Color.red, "dribble")
                self.world.draw.annotation(ball_pos, "ALIGNED - PUSHING TO GOAL", self.world.draw.Color.red, "dribble")
                self.world.draw.annotation(my_pos, f"PROPERLY ALIGNED", self.world.draw.Color.green, "orientation")
            
            # Face toward the goal when pushing
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(goal_pos)
            
            # Calculate push target slightly past the ball toward goal
            push_target = self.calculate_push_target(ball_pos, goal_pos)
            return self.move(push_target, orientation=orientation, avoid_obstacles=False)
        else:
            # Need to reposition to get properly aligned behind the ball
            reposition_target = ideal_position
            
            # Face the ball while approaching for better alignment
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(ball_pos)
            
            if self.enable_draw:
                self.world.draw.clear("dribble")
                self.world.draw.line(my_pos, reposition_target, 2, self.world.draw.Color.cyan, "dribble")
                self.world.draw.circle(ideal_position, 0.2, 2, self.world.draw.Color.blue, "ideal_position")
                status = f"REPOSITIONING TO ALIGN (dist: {distance_to_ball:.2f}, aligned: {is_properly_aligned})"
                self.world.draw.annotation(reposition_target, status, self.world.draw.Color.cyan, "dribble")
                self.world.draw.line(ball_pos, goal_pos, 1, self.world.draw.Color.yellow, "dribble")
                self.world.draw.annotation(goal_pos, "GOAL", self.world.draw.Color.yellow, "dribble")
            
            return self.move(reposition_target, orientation=orientation, avoid_obstacles=False)
        
    def calculate_proper_dribble_position(self, ball_pos, goal_pos):
        ball_to_goal = np.array(goal_pos) - np.array(ball_pos)
        ball_to_goal_length = np.linalg.norm(ball_to_goal)
        
        if ball_to_goal_length > 0:
            behind_direction = -ball_to_goal / ball_to_goal_length
        else:
            behind_direction = np.array([-1.0, 0.0])
        
        behind_pos = np.array(ball_pos) + behind_direction * self.dribble_behind_distance
        return behind_pos

    def is_properly_aligned_for_dribble(self, my_pos, ball_pos, goal_pos):
        """Check if player is properly aligned behind the ball for dribbling"""
        distance_to_ball = np.linalg.norm(np.array(my_pos) - np.array(ball_pos))
        
        # More lenient distance check - just need to be close to ball
        if distance_to_ball > 0.5:
            return False
        
        # Vector from ball to goal
        ball_to_goal = np.array(goal_pos) - np.array(ball_pos)
        # Vector from ball to player
        ball_to_player = np.array(my_pos) - np.array(ball_pos)
        
        # Calculate angle between the two vectors
        dot_product = np.dot(ball_to_goal, ball_to_player)
        magnitudes = np.linalg.norm(ball_to_goal) * np.linalg.norm(ball_to_player)
        
        if magnitudes < 0.001:
            return False
        
        cosine_angle = dot_product / magnitudes
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine_angle))
        
        # More lenient alignment - just need to be generally behind the ball
        return angle > 120  # Instead of 165, now 120 degrees is enough

    def calculate_push_target(self, ball_pos, goal_pos, push_distance=0.15):
        ball_to_goal = np.array(goal_pos) - np.array(ball_pos)
        ball_to_goal_length = np.linalg.norm(ball_to_goal)
        
        if ball_to_goal_length > 0:
            push_direction = ball_to_goal / ball_to_goal_length
        else:
            push_direction = np.array([1.0, 0.0])
        
        return np.array(ball_pos) + push_direction * push_distance

    def execute_wait_behavior(self, strategyData):
        if not self.should_wait_for_pass():
            return False
            
        drawer = self.world.draw
        wait_pos = strategyData.mypos
        
        if self.enable_draw:
            drawer.circle(wait_pos, 0.4, 2, drawer.Color.cyan, "waiting_position")
            drawer.annotation(wait_pos, "WAITING FOR PASS", drawer.Color.cyan, "waiting_label")
        
        teammate_positions_dict = self.get_teammate_positions_dict(strategyData)
        if self.pass_sender_id in teammate_positions_dict:
            sender_pos = teammate_positions_dict[self.pass_sender_id]
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(sender_pos)
        else:
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(self.world.ball_abs_pos[:2])
            
        self.move(wait_pos, orientation)
        return True

    def initiate_pass_to_player(self, target_id, target_pos, strategyData):
        ball_pos = self.world.ball_abs_pos[:2]
        distance_to_target = np.linalg.norm(np.array(target_pos) - np.array(ball_pos))
        
        if distance_to_target < 4.0 and distance_to_target > 1.5:
            if self.enable_draw:
                self.world.draw.annotation(strategyData.mypos, "TARGET TOO CLOSE - DRIBBLING", 
                                        self.world.draw.Color.orange, "pass_cancelled")
            self.execute_dribble_behavior(strategyData)
            return True
        
        self.broadcast_pass_intent(target_id, target_pos)
        
        if self.enable_draw:
            drawer = self.world.draw
            ball_pos = self.world.ball_abs_pos[:2]
            drawer.line(ball_pos, target_pos, 3, drawer.Color.green, "pass_target")
            drawer.annotation(target_pos, f"PASS TO {target_id} ({distance_to_target:.1f}m)", drawer.Color.green, "pass_label")
            drawer.circle(target_pos, 0.5, 2, drawer.Color.green, "pass_target_circle")
        
        return self.kickTarget(strategyData, strategyData.mypos, target_pos, enable_pass_command=True)

    # ==================== CORE PASSING METHODS ====================

    def broadcast_ball_possession(self, has_ball):
        message = f"BALL_{'HAS' if has_ball else 'LOST'}_{self.world.robot.unum}"
        self.radio.commit_announcement(message.encode('utf-8'))

    def broadcast_pass_intent(self, target_player_id, target_position):
        try:
            x_int = int(target_position[0] * 10)
            y_int = int(target_position[1] * 10)
            message = f"P{self.world.robot.unum}2{target_player_id}_{x_int}_{y_int}"
            
            message_bytes = message.encode('utf-8')
            if len(message_bytes) > 20:
                message = f"P{self.world.robot.unum}T{target_player_id}"
                message_bytes = message.encode('utf-8')
            
            self.radio.commit_announcement(message_bytes)
            self.pass_in_progress = True
            self.pass_target_id = target_player_id
            
        except Exception as e:
            pass

    def receive_custom_message(self, message, sender_id):
        if message.startswith("BALL_HAS"):
            try:
                carrier_id = int(message.split('_')[2])
                if carrier_id != self.world.robot.unum:
                    self.last_ball_carrier_id = carrier_id
                    if self.waiting_for_pass and carrier_id != self.pass_sender_id:
                        self.waiting_for_pass = False
            except (ValueError, IndexError):
                pass
                    
        elif message.startswith("BALL_LOST"):
            try:
                lost_carrier_id = int(message.split('_')[2])
                if lost_carrier_id == self.last_ball_carrier_id:
                    self.last_ball_carrier_id = None
            except (ValueError, IndexError):
                pass
                    
        elif message.startswith("P"):
            try:
                if '2' in message and '_' in message:
                    sender_part = message[1:message.index('2')]
                    target_part = message[message.index('2')+1:message.index('_')]
                    
                    if sender_part.isdigit() and target_part.isdigit():
                        sender_id = int(sender_part)
                        target_id = int(target_part)
                        
                        coord_part = message[message.index('_')+1:]
                        coords = coord_part.split('_')
                        if len(coords) >= 2 and coords[0] and coords[1]:
                            target_x = float(coords[0]) / 10.0
                            target_y = float(coords[1]) / 10.0
                            self.handle_pass_message(sender_id, target_id, [target_x, target_y])
                        else:
                            self.handle_pass_message(sender_id, target_id, None)
                elif 'T' in message:
                    sender_part = message[1:message.index('T')]
                    target_part = message[message.index('T')+1:]
                    if sender_part.isdigit() and target_part.isdigit():
                        sender_id = int(sender_part)
                        target_id = int(target_part)
                        self.handle_pass_message(sender_id, target_id, None)
            except (ValueError, IndexError, AttributeError):
                pass

    def handle_pass_message(self, sender_id, target_id, target_position):
        if sender_id == self.world.robot.unum:
            return
            
        if (target_id == self.world.robot.unum and 
            sender_id != self.world.robot.unum and
            sender_id > 0 and sender_id <= 11):
            
            ball_pos = self.world.ball_abs_pos[:2]
            teammate_positions_dict = self.get_teammate_positions_dict(Strategy(self.world))
            
            if sender_id in teammate_positions_dict:
                sender_pos = teammate_positions_dict[sender_id]
                sender_ball_dist = np.linalg.norm(np.array(sender_pos) - np.array(ball_pos))
                
                if sender_ball_dist < 3.0:
                    self.waiting_for_pass = True
                    self.pass_sender_id = sender_id
                    self.pass_start_time = self.world.time_local_ms / 1000.0
                    
                    if self.enable_draw:
                        self.world.draw.annotation(self.world.robot.loc_head_position[:2], 
                                                f"PASS FROM {sender_id}", 
                                                self.world.draw.Color.cyan, "pass_reception")
                else:
                    self.waiting_for_pass = False
            else:
                self.waiting_for_pass = False
        else:
            self.waiting_for_pass = False

    def hear_message(self, msg: bytearray, direction, timestamp: float) -> None:
        try:
            if isinstance(msg, (bytes, bytearray)):
                message_str = msg.decode('utf-8', errors='ignore').strip()
            else:
                message_str = str(msg)
                
            if message_str.startswith("BALL_") or message_str.startswith("PASS_") or message_str.startswith("P"):
                sender_id = self.extract_sender_id(message_str)
                self.receive_custom_message(message_str, sender_id)
                return
                
        except Exception:
            pass
        
        if direction != "self" and self.radio is not None:
            self.radio.receive(msg)

    def extract_sender_id(self, message):
        try:
            if message.startswith("BALL_"):
                parts = message.split('_')
                if len(parts) >= 3:
                    return int(parts[2])
            elif message.startswith("PASS_"):
                parts = message.split('_')
                if len(parts) >= 2:
                    return int(parts[1])
            elif message.startswith("P"):
                if '2' in message:
                    sender_part = message[1:message.index('2')]
                    if sender_part.isdigit():
                        return int(sender_part)
                elif 'T' in message:
                    sender_part = message[1:message.index('T')]
                    if sender_part.isdigit():
                        return int(sender_part)
        except (ValueError, IndexError):
            pass
        return 0

    # ==================== UTILITY METHODS ====================

    def get_closest_player_to_ball(self, strategyData):
        point_preferences, _ = role_assignment(strategyData.teammate_positions, 
                                             GenerateFormation(strategyData.play_mode, 
                                                             self.world.ball_abs_pos[:2], self.world))
        closest_players = self.players_by_distance(point_preferences, self.world.ball_abs_pos[:2])
        return closest_players[0] if closest_players else None

    def get_teammate_positions_dict(self, strategyData):
        return {i+1: pos for i, pos in enumerate(strategyData.teammate_positions) if pos is not None}

    def players_by_distance(self, point_preferences, ball_pos):
        distances = []
        for player_num, pos in point_preferences.items():
            distance = ((pos[0] - ball_pos[0])**2 + (pos[1] - ball_pos[1])**2) ** 0.5
            distances.append((distance, player_num))
        distances.sort()
        return [player_num for _, player_num in distances]

    def get_angle_to_players(self, ball_carrier, teammate_positions, enemy_positions):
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
                    max_enemy_pass_distance=3.0, min_pass_distance=4.0):
    
        if self.enable_draw:
            drawer = self.world.draw
            drawer.clear("pass_debug")
            drawer.clear("blocked_players")
            drawer.clear("open_players")
            drawer.circle(ball_carrier_pos, min_pass_distance, 1, drawer.Color.cyan, "min_pass_distance")
            drawer.annotation([ball_carrier_pos[0], ball_carrier_pos[1] - min_pass_distance - 0.5], 
                            f"MIN PASS DIST: {min_pass_distance}m", 
                            drawer.Color.cyan, "min_pass_label")
        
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
                distance_to_teammate = np.linalg.norm(np.array(pos_rounded) - np.array(ball_carrier_pos_rounded))
                if distance_to_teammate >= min_pass_distance and distance_to_teammate <= 8.0:
                    available_teammates[pid] = pos_rounded
                elif self.enable_draw:
                    drawer.circle(pos_rounded, 0.4, 2, drawer.Color.orange, "too_close_teammates")
                    drawer.annotation(pos_rounded, f"Player {pid} Too Close ({distance_to_teammate:.1f}m)", 
                                    drawer.Color.orange, "too_close_label")
        
        if not available_teammates:
            if self.enable_draw:
                drawer.annotation(ball_carrier_pos_rounded, "NO VALID PASS TARGETS - DRIBBLE", 
                                drawer.Color.red, "no_pass_targets")
            return None, None

        teammate_angles, enemy_angles_dict = self.get_angle_to_players(ball_carrier_pos_rounded, available_teammates, enemy_positions)
        
        enemy_data = []
        for enemy_pos in enemy_positions:
            if enemy_pos is None:
                continue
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

        if self.enable_draw:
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
                if is_blocked and self.enable_draw:
                    drawer.line(ball_carrier_pos_rounded, teammate_pos, 1, drawer.Color.red, "blocked_players")
                    drawer.annotation(teammate_pos, f"Player {pid} Blocked", drawer.Color.red, "blocked_players")
                    if blocking_enemy:
                        closest_point = self.get_closest_point_on_line(ball_carrier_pos_rounded, teammate_pos, blocking_enemy)
                        drawer.line(blocking_enemy, closest_point, 1, drawer.Color.orange, "blocked_players")
                else:
                    valid_targets.append(pid)
                    if self.enable_draw:
                        drawer.line(ball_carrier_pos_rounded, teammate_pos, 1, drawer.Color.green_light, "open_players")
                        drawer.annotation(teammate_pos, f"Player {pid} Open", drawer.Color.green_light, "open_players")
            
            if valid_targets:
                closest_pid = min(valid_targets, key=lambda pid: teammate_distances[pid])
                closest_pos = available_teammates[closest_pid]
                if self.enable_draw:
                    drawer.circle(closest_pos, 0.6, 3, drawer.Color.green, "pass_debug")
                    drawer.annotation(closest_pos, f"PASS TO Player {closest_pid}", drawer.Color.green, "pass_debug")
                return closest_pid, closest_pos
            
            angle_margin += step 
        
        return None, None

    def distance_to_line(self, line_start, line_end, point):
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

    def get_closest_point_on_line(self, line_start, line_end, point):
        x0, y0 = point
        x1, y1 = line_start
        x2, y2 = line_end
        line_vec = [x2 - x1, y2 - y1]
        point_vec = [x0 - x1, y0 - y1]
        line_length_sq = line_vec[0]**2 + line_vec[1]**2
        if line_length_sq == 0:
            return [x1, y1]
        t = max(0, min(1, (point_vec[0]*line_vec[0] + point_vec[1]*line_vec[1]) / line_length_sq))
        return [x1 + t * line_vec[0], y1 + t * line_vec[1]]

    def get_enemy_distances(self, ball_carrier, enemy_positions):
        distances = []
        for pos in enemy_positions:
            dx = pos[0] - ball_carrier[0]
            dy = pos[1] - ball_carrier[1]
            distance = math.hypot(dx, dy)
            distances.append(distance)
        distances.sort()    
        return distances

    def select_skill(self, strategyData):
        # Handle waiting for pass - HIGHEST PRIORITY
        if self.execute_wait_behavior(strategyData):
            return

        # Handle pass initiation
        if self.execute_pass_behavior(strategyData):
            return

        # Default role assignment and formation logic
        if strategyData.active_player_unum == strategyData.robot_model.unum and self.enable_draw:
            self.world.draw.annotation((0, 10.5), "Role Assignment Phase", self.world.draw.Color.yellow, "status")

        formation_positions = GenerateFormation(strategyData.play_mode, self.world.ball_abs_pos[:2], self.world)
        point_preferences, formation_number = role_assignment(strategyData.teammate_positions, formation_positions)
        strategyData.my_desired_position = point_preferences[strategyData.player_unum]
        strategyData.my_desired_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)

        if self.enable_draw:
            self.world.draw.line(strategyData.mypos, strategyData.my_desired_position, 2, self.world.draw.Color.blue, "target line")

        # Formation positioning
        if (not strategyData.IsFormationReady(point_preferences) and strategyData.ball_dist > 1 and not self.waiting_for_pass): 
            final_target = strategyData.my_desired_position
            orientation = strategyData.my_desired_orientation
            current_pos = strategyData.mypos
            ball_pos = self.world.ball_abs_pos[:2]
            
            self.world.draw.circle(ball_pos, 1.2, 1, self.world.draw.Color.orange, "ball_safe_zone")
            
            closest_players_to_ball = self.players_by_distance(point_preferences, ball_pos)
            ball_carrier = closest_players_to_ball[0]
            
            target_to_ball_distance = np.linalg.norm(np.array(final_target) - np.array(ball_pos))
            
            is_ball_carrier = strategyData.player_unum == ball_carrier
            is_near_ball_target = target_to_ball_distance < 1.0
            
            if is_ball_carrier and is_near_ball_target:
                self.world.draw.annotation(current_pos, "BALL CARRIER: CAREFUL APPROACH", self.world.draw.Color.blue, "status")
                
                approach_distance = 0.3
                to_target_vector = np.array(final_target) - np.array(current_pos)
                to_target_distance = np.linalg.norm(to_target_vector)
                
                if to_target_distance > 0:
                    to_target_dir = to_target_vector / to_target_distance
                    if to_target_distance > approach_distance:
                        careful_target = np.array(final_target) - to_target_dir * approach_distance
                        target_to_use = careful_target
                        self.world.draw.annotation(careful_target, "CAREFUL TARGET", self.world.draw.Color.blue, "careful_target")
                        self.world.draw.circle(careful_target, 0.2, 2, self.world.draw.Color.blue, "careful_target")
                    else:
                        target_to_use = current_pos
                        self.world.draw.annotation(current_pos, "TOO CLOSE - STOPPING", self.world.draw.Color.red, "status")
                else:
                    target_to_use = final_target
                    
                self.using_waypoint = False
                self.current_waypoint = None
                self.world.draw.line(current_pos, target_to_use, 2, self.world.draw.Color.blue, "careful_path")
                
            elif not is_ball_carrier:
                current_distance_to_ball = np.linalg.norm(np.array(current_pos) - np.array(ball_pos))
                
                target_to_use = final_target
                
                ball_in_path = self.is_ball_in_path(current_pos, final_target, ball_pos, 2.0)
                
                should_consider_avoidance = current_distance_to_ball < 3.0 or ball_in_path
                
                needs_waypoint = False
                waypoint_reason = ""
                
                if should_consider_avoidance:
                    if current_distance_to_ball < 1.2:
                        needs_waypoint = True
                        waypoint_reason = "TOO CLOSE TO BALL"
                    elif ball_in_path and not self.is_path_safe(current_pos, final_target, ball_pos, 1.5):
                        needs_waypoint = True
                        waypoint_reason = "BALL IN PATH"
                    elif self.using_waypoint and self.current_waypoint is not None:
                        distance_to_waypoint = np.linalg.norm(np.array(current_pos) - np.array(self.current_waypoint))
                        if distance_to_waypoint > 0.5:
                            needs_waypoint = False
                            target_to_use = self.current_waypoint
                            self.world.draw.annotation(current_pos, f"MOVING TO WAYPOINT ({distance_to_waypoint:.1f}m)", self.world.draw.Color.yellow, "status")
                        else:
                            if self.is_path_safe(current_pos, final_target, ball_pos, 1.5):
                                self.using_waypoint = False
                                self.current_waypoint = None
                                target_to_use = final_target
                                self.world.draw.annotation(current_pos, "REACHED WAYPOINT", self.world.draw.Color.green, "status")
                            else:
                                needs_waypoint = True
                                waypoint_reason = "PATH STILL UNSAFE"
                
                if needs_waypoint:
                    self.current_waypoint = self.calculate_avoidance_waypoint(
                        current_pos, final_target, ball_pos, 1.2)
                    self.using_waypoint = True
                    target_to_use = self.current_waypoint
                    self.world.draw.annotation(current_pos, f"AVOIDING: {waypoint_reason}", self.world.draw.Color.orange, "status")
                
                if not needs_waypoint and not self.using_waypoint:
                    target_to_use = final_target
                    if should_consider_avoidance:
                        self.world.draw.annotation(current_pos, "SAFE PATH", self.world.draw.Color.green, "status")
                    else:
                        self.world.draw.annotation(current_pos, "FAR FROM BALL", self.world.draw.Color.red, "status")
                
                if self.using_waypoint and self.current_waypoint is not None:
                    self.world.draw.line(current_pos, self.current_waypoint, 2, self.world.draw.Color.yellow, "waypoint_path")
                    self.world.draw.circle(self.current_waypoint, 0.4, 2, self.world.draw.Color.yellow, "waypoint")
                    self.world.draw.line(self.current_waypoint, final_target, 1, self.world.draw.Color.yellow, "waypoint_to_target")
                else:
                    self.world.draw.line(current_pos, target_to_use, 2, self.world.draw.Color.green, "direct_path")
            else:
                target_to_use = final_target
                self.using_waypoint = False
                self.current_waypoint = None
                self.world.draw.annotation(current_pos, "BALL CARRIER: DIRECT TO TARGET", self.world.draw.Color.blue, "status")
                self.world.draw.line(current_pos, target_to_use, 2, self.world.draw.Color.blue, "direct_path")
            
            self.world.draw.circle(final_target, 0.3, 2, self.world.draw.Color.blue, "final_target")
            self.world.draw.annotation(final_target, "FINAL TARGET", self.world.draw.Color.blue, "final_target")
            
            if is_ball_carrier and is_near_ball_target:
                safe_target = self.careful_move_near_ball(target_to_use, ball_pos, 0.3)
                return self.move(safe_target, orientation=orientation, avoid_obstacles=False)
            else:
                return self.move(target_to_use, orientation=orientation)

        ball_pos = self.world.ball_abs_pos[:2]
        my_number = strategyData.player_unum
            
        closest_players_to_ball = self.players_by_distance(point_preferences, ball_pos)
        ball_carrier = closest_players_to_ball[0]

        # Game is playing - default behavior
        if strategyData.play_mode == self.world.M_PLAY_ON:
            ball_pos = self.world.ball_abs_pos[:2]
            my_number = strategyData.player_unum
            
            # Ball carrier logic - PRIORITIZE SHOOTING
            if my_number == self.get_closest_player_to_ball(strategyData) or self.is_ball_carrier:
                # First check if we should shoot
                if self.execute_shooting_behavior(strategyData):
                    return True
                
                # If not shooting, check for passing
                if self.execute_pass_behavior(strategyData):
                    return True
                
                # Default: use dribbling behavior
                return self.execute_dribble_behavior(strategyData)
            else:
                # Not ball carrier - move to formation position
                strategyData.my_desired_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(
                    point_preferences[self.get_closest_player_to_ball(strategyData)]
                )
                return self.move(strategyData.my_desired_position, strategyData.my_desired_orientation)

        orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)
        return self.move(strategyData.my_desired_position, orientation)

    def fat_proxy_kick(self):
        w = self.world
        r = self.world.robot 
        ball_2d = w.ball_abs_pos[:2]
        my_head_pos_2d = r.loc_head_position[:2]

        if np.linalg.norm(ball_2d - my_head_pos_2d) < 0.25:
            self.fat_proxy_cmd += f"(proxy kick 10 {M.normalize_deg(self.kick_direction - r.imu_torso_orientation):.2f} 20)" 
            self.fat_proxy_walk = np.zeros(3)
            return True
        else:
            self.fat_proxy_move(ball_2d-(-0.1,0), None, True)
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
                orientation = M.normalize_deg(orientation - r.imu_torso_orientation)
            target_dir = np.clip(orientation, -60, 60)
            self.fat_proxy_cmd += (f"(proxy dash {0} {0} {target_dir:.1f})")
        else:
            self.fat_proxy_cmd += (f"(proxy dash {20} {0} {target_dir:.1f})")