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


        self.behavior.execute("Walk", target_2d, True, orientation, is_orientation_absolute, distance_to_final_target) # Args: target, is_target_abs, ori, is_ori_abs, distance


    def avoid_ball_while_moving(self, target_2d, strategyData, safe_distance=1.2):
        """
        Calculate a path to target that avoids the ball, using waypoints if needed
        
        Parameters:
        - target_2d: original target position
        - strategyData: strategy data object
        - safe_distance: minimum distance to maintain from ball
        
        Returns:
        - waypoint: intermediate target that avoids the ball, or original target if no avoidance needed
        """
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        
        # Clear previous drawings
        self.world.draw.clear("ball_avoidance")
        self.world.draw.clear("safe_path")
        
        # Draw ball safe zone
        self.world.draw.circle(ball_pos, safe_distance, 1, self.world.draw.Color.orange, "ball_avoidance")
        self.world.draw.annotation(ball_pos, "BALL SAFE ZONE", self.world.draw.Color.orange, "ball_avoidance")
        
        # Check if direct path is safe
        if self.is_path_safe(my_pos, target_2d, ball_pos, safe_distance):
            # Direct path is safe, use original target
            self.world.draw.line(my_pos, target_2d, 2, self.world.draw.Color.green, "safe_path")
            self.world.draw.annotation(target_2d, "SAFE PATH", self.world.draw.Color.green, "safe_path")
            return target_2d
        
        # Path is not safe, calculate waypoint around the ball
        waypoint = self.calculate_avoidance_waypoint(my_pos, target_2d, ball_pos, safe_distance)
        
        # Draw the avoidance path
        self.world.draw.line(my_pos, waypoint, 2, self.world.draw.Color.yellow, "safe_path")
        self.world.draw.line(waypoint, target_2d, 2, self.world.draw.Color.yellow, "safe_path")
        self.world.draw.circle(waypoint, 0.3, 2, self.world.draw.Color.yellow, "ball_avoidance")
        self.world.draw.annotation(waypoint, "AVOIDANCE WAYPOINT", self.world.draw.Color.yellow, "ball_avoidance")
        
        return waypoint

    def is_path_safe(self, start_pos, end_pos, ball_pos, safe_distance):
        """
        Check if the straight path from start to end maintains safe distance from ball
        """
        path_vector = np.array(end_pos) - np.array(start_pos)
        path_length = np.linalg.norm(path_vector)
        
        if path_length == 0:
            return True
        
        path_direction = path_vector / path_length
        
        # Find closest point on path to ball
        to_ball = np.array(ball_pos) - np.array(start_pos)
        t = np.dot(to_ball, path_direction) / path_length
        t = max(0, min(1, t))  # Clamp to path segment
        
        closest_point = np.array(start_pos) + t * path_vector
        distance_to_ball = np.linalg.norm(closest_point - np.array(ball_pos))
        
        return distance_to_ball >= safe_distance

    def calculate_avoidance_waypoint(self, start_pos, end_pos, ball_pos, safe_distance):
        """
        Calculate a waypoint that goes around the ball while progressing toward target
        """
        start_pos = np.array(start_pos)
        end_pos = np.array(end_pos)
        ball_pos = np.array(ball_pos)
        
        current_distance_to_ball = np.linalg.norm(start_pos - ball_pos)
        
        # If we're inside the safe zone, move directly away from the ball
        if current_distance_to_ball < safe_distance:
            away_from_ball = start_pos - ball_pos
            if np.linalg.norm(away_from_ball) < 0.1:
                away_from_ball = np.array([1.0, 0.0])  # Default direction if at ball center
            else:
                away_from_ball = away_from_ball / np.linalg.norm(away_from_ball)
            
            # Move to a point well outside the safe zone
            escape_point = ball_pos + away_from_ball * (safe_distance + 2.0)
            return escape_point
        
        # Normal avoidance - find a point that goes around the ball
        # Vector from ball to target
        ball_to_target = end_pos - ball_pos
        if np.linalg.norm(ball_to_target) > 0:
            ball_to_target = ball_to_target / np.linalg.norm(ball_to_target)
        
        # Create a perpendicular direction (90 degrees)
        perp = np.array([-ball_to_target[1], ball_to_target[0]])
        
        # Choose the side that's closer to our current position
        waypoint1 = ball_pos + (ball_to_target * safe_distance) + (perp * (safe_distance + 1.0))
        waypoint2 = ball_pos + (ball_to_target * safe_distance) - (perp * (safe_distance + 1.0))
        
        # Pick the waypoint that's closer to our current position
        dist1 = np.linalg.norm(waypoint1 - start_pos)
        dist2 = np.linalg.norm(waypoint2 - start_pos)
        
        return waypoint1 if dist1 < dist2 else waypoint2
        
    def careful_move_near_ball(self, target_2d, ball_pos, min_safe_distance=0.3):
        """
        Move carefully when near the ball to avoid premature kicking
        Returns a safe target position
        """
        current_pos = self.world.robot.loc_head_position[:2]
        distance_to_ball = np.linalg.norm(np.array(current_pos) - np.array(ball_pos))
        distance_to_target = np.linalg.norm(np.array(target_2d) - np.array(ball_pos))
        
        # If target is very close to ball, adjust it to maintain safe distance
        if distance_to_target < min_safe_distance:
            # Calculate direction from ball to target
            ball_to_target = np.array(target_2d) - np.array(ball_pos)
            if np.linalg.norm(ball_to_target) > 0:
                ball_to_target_dir = ball_to_target / np.linalg.norm(ball_to_target)
                # Adjust target to be at safe distance from ball
                safe_target = np.array(ball_pos) + ball_to_target_dir * min_safe_distance
                return safe_target
        
        return target_2d

    def is_player_stuck(self, current_pos, previous_pos, threshold=0.1):
        """
        Check if player is stuck by comparing current and previous positions
        """
        if not hasattr(self, 'previous_position'):
            self.previous_position = current_pos
            return False
        
        distance_moved = np.linalg.norm(np.array(current_pos) - np.array(self.previous_position))
        self.previous_position = current_pos
        
        return distance_moved < threshold

    def is_ball_in_path(self, start_pos, end_pos, ball_pos, proximity_threshold=2.0):
        """
        Check if the ball is close enough to the player's path to warrant avoidance
        """
        path_vector = np.array(end_pos) - np.array(start_pos)
        path_length = np.linalg.norm(path_vector)
        
        if path_length == 0:
            return False
        
        path_direction = path_vector / path_length
        
        # Find closest point on path to ball
        to_ball = np.array(ball_pos) - np.array(start_pos)
        t = np.dot(to_ball, path_direction) / path_length
        t = max(0, min(1, t))  # Clamp to path segment
        
        closest_point = np.array(start_pos) + t * path_vector
        distance_to_path = np.linalg.norm(closest_point - np.array(ball_pos))
        
        # Only consider ball "in path" if it's close to our actual travel path
        # and not just somewhere in the general area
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

        # Update ball possession and communicate
        self.update_ball_possession_state(strategyData)
        
        self.radio.broadcast()

        if self.fat_proxy_cmd is None:
            self.scom.commit_and_send(strategyData.robot_model.get_command())
        else:
            self.scom.commit_and_send(self.fat_proxy_cmd.encode())
            self.fat_proxy_cmd = ""

    # ==================== PASSING SYSTEM ====================
    
    def should_wait_for_pass(self):
        """Single call to check if agent should wait for a pass"""
        return self.waiting_for_pass

    def should_initiate_pass(self, strategyData):
        """Single call to determine if agent should initiate a pass"""
        if not (self.is_ball_carrier or strategyData.player_unum == self.get_closest_player_to_ball(strategyData)):
            return False
            
        ball_pos = self.world.ball_abs_pos[:2]
        enemy_distances = self.get_enemy_distances(ball_pos, strategyData.opponent_positions)
        closest_enemy_distance = enemy_distances[0] if enemy_distances else float('inf')
        
        return closest_enemy_distance >= 5.0

    def execute_pass_behavior(self, strategyData):
        """Single call to execute pass behavior - returns True if passing was initiated, False if dribbling instead"""
        if not (self.is_ball_carrier or strategyData.player_unum == self.get_closest_player_to_ball(strategyData)):
            return False
            
        ball_pos = self.world.ball_abs_pos[:2]
        enemy_distances = self.get_enemy_distances(ball_pos, strategyData.opponent_positions)
        closest_enemy_distance = enemy_distances[0] if enemy_distances else float('inf')
        
        # Only consider passing if enemies are not too close
        should_consider_passing = closest_enemy_distance >= 3.0
        
        if not should_consider_passing:
            # Enemies too close, dribble instead
            self.execute_dribble_behavior(strategyData)
            return True
        
        teammate_positions_dict = self.get_teammate_positions_dict(strategyData)
        
        # Find pass target with minimum distance requirement
        pass_target_id, pass_target_pos = self.find_pass_target(ball_pos, teammate_positions_dict, 
                                                            strategyData.opponent_positions,
                                                            min_pass_distance=4.0)  # Enforce 4 unit minimum
        
        if pass_target_id is not None and pass_target_id != self.world.robot.unum:
            self.initiate_pass_to_player(pass_target_id, pass_target_pos, strategyData)
            return True
        else:
            # No valid pass targets found - resort to dribbling
            if self.enable_draw:
                self.world.draw.annotation(strategyData.mypos, "NO PASS TARGETS - DRIBBLING", 
                                        self.world.draw.Color.orange, "dribble_fallback")
            self.execute_dribble_behavior(strategyData)
            return True  # Still return True because we handled the situation

    def execute_dribble_behavior(self, strategyData):
        """Execute dribbling behavior when no pass targets are available"""
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        
        # Calculate dribble target - move toward opponent goal while maintaining ball control
        goal_pos = [15.5, 0]
        
        # Move toward goal but maintain a safe distance from the ball to avoid premature kicking
        dribble_target = self.calculate_dribble_target(my_pos, ball_pos, goal_pos)
        
        # Use careful movement near the ball
        safe_target = self.careful_move_near_ball(dribble_target, ball_pos, 0.4)
        orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(goal_pos)
        
        if self.enable_draw:
            self.world.draw.line(my_pos, safe_target, 2, self.world.draw.Color.pink, "dribble_path")
            self.world.draw.annotation(safe_target, "DRIBBLE TARGET", self.world.draw.Color.pink, "dribble_target")
            self.world.draw.circle(safe_target, 0.3, 2, self.world.draw.Color.pink, "dribble_target_circle")
        
        return self.move(safe_target, orientation=orientation, avoid_obstacles=False)

    def calculate_dribble_target(self, my_pos, ball_pos, goal_pos, advance_distance=2.0):
        """
        Calculate a dribble target that advances toward goal while maintaining ball control
        """
        # Vector from ball to goal
        ball_to_goal = np.array(goal_pos) - np.array(ball_pos)
        ball_to_goal_length = np.linalg.norm(ball_to_goal)
        
        if ball_to_goal_length > 0:
            ball_to_goal_dir = ball_to_goal / ball_to_goal_length
        else:
            ball_to_goal_dir = np.array([1.0, 0.0])  # Default direction
        
        # Target is a point ahead of the ball toward the goal
        dribble_target = np.array(ball_pos) + ball_to_goal_dir * advance_distance
        
        # If we're the ball carrier, our target should be slightly ahead of the ball
        # If we're approaching the ball, target a point near the ball but not too close
        distance_to_ball = np.linalg.norm(np.array(my_pos) - np.array(ball_pos))
        if distance_to_ball > 1.0:
            # Not yet at ball, aim for a point near the ball
            to_ball = np.array(ball_pos) - np.array(my_pos)
            if np.linalg.norm(to_ball) > 0:
                to_ball_dir = to_ball / np.linalg.norm(to_ball)
                dribble_target = np.array(ball_pos) - to_ball_dir * 0.3  # Stop short of the ball
        
        return dribble_target

    def execute_wait_behavior(self, strategyData):
        """Single call to execute waiting behavior for pass reception"""
        if not self.should_wait_for_pass():
            return False
            
        drawer = self.world.draw
        wait_pos = strategyData.mypos
        
        # Visual feedback for waiting state
        if self.enable_draw:
            drawer.circle(wait_pos, 0.4, 2, drawer.Color.cyan, "waiting_position")
            drawer.annotation(wait_pos, "WAITING FOR PASS", drawer.Color.cyan, "waiting_label")
        
        # Face the direction of the incoming pass
        teammate_positions_dict = self.get_teammate_positions_dict(strategyData)
        if self.pass_sender_id in teammate_positions_dict:
            sender_pos = teammate_positions_dict[self.pass_sender_id]
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(sender_pos)
        else:
            orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(self.world.ball_abs_pos[:2])
            
        self.move(wait_pos, orientation)
        return True

    def initiate_pass_to_player(self, target_id, target_pos, strategyData):
        """Initiate a pass to a specific player"""
        # Verify the target is still valid (at least 4 units away)
        ball_pos = self.world.ball_abs_pos[:2]
        distance_to_target = np.linalg.norm(np.array(target_pos) - np.array(ball_pos))
        
        if distance_to_target < 4.0:
            if self.enable_draw:
                self.world.draw.annotation(strategyData.mypos, "TARGET TOO CLOSE - DRIBBLING", 
                                        self.world.draw.Color.orange, "pass_cancelled")
            self.execute_dribble_behavior(strategyData)
            return True
        
        self.broadcast_pass_intent(target_id, target_pos)
        
        # Visual feedback
        if self.enable_draw:
            drawer = self.world.draw
            ball_pos = self.world.ball_abs_pos[:2]
            drawer.line(ball_pos, target_pos, 3, drawer.Color.green, "pass_target")
            drawer.annotation(target_pos, f"PASS TO {target_id} ({distance_to_target:.1f}m)", drawer.Color.green, "pass_label")
            drawer.circle(target_pos, 0.5, 2, drawer.Color.green, "pass_target_circle")
        
        return self.kickTarget(strategyData, strategyData.mypos, target_pos, enable_pass_command=True)

    # ==================== CORE PASSING METHODS ====================

    def update_ball_possession_state(self, strategyData):
        """Update ball possession state and communicate with teammates"""
        ball_pos = self.world.ball_abs_pos[:2]
        my_pos = strategyData.mypos
        ball_dist = np.linalg.norm(np.array(ball_pos) - np.array(my_pos))
        
        # Check if I'm close enough to the ball to be considered carrier
        was_ball_carrier = self.is_ball_carrier
        self.is_ball_carrier = ball_dist < self.BALL_CARRIER_DISTANCE
        
        # If I just became ball carrier, notify teammates
        if self.is_ball_carrier and not was_ball_carrier:
            self.broadcast_ball_possession(True)
            self.pass_in_progress = False
            self.waiting_for_pass = False
        
        # If I lost ball possession, update state
        elif was_ball_carrier and not self.is_ball_carrier:
            self.broadcast_ball_possession(False)
        
        # Handle pass timeout
        current_time = self.world.time_local_ms / 1000.0
        if self.waiting_for_pass and current_time - self.pass_start_time > self.PASS_TIMEOUT:
            self.waiting_for_pass = False
            self.pass_sender_id = None

    def broadcast_ball_possession(self, has_ball):
        """Broadcast ball possession status to teammates"""
        message = f"BALL_{'HAS' if has_ball else 'LOST'}_{self.world.robot.unum}"
        self.radio.commit_announcement(message.encode('utf-8'))

    def broadcast_pass_intent(self, target_player_id, target_position):
        """Broadcast pass intention to teammates"""
        try:
            # Create compact message format: "P{from}2{to}_{x}_{y}"
            x_int = int(target_position[0] * 10)
            y_int = int(target_position[1] * 10)
            message = f"P{self.world.robot.unum}2{target_player_id}_{x_int}_{y_int}"
            
            # Verify message length
            message_bytes = message.encode('utf-8')
            if len(message_bytes) > 20:
                # Fallback to compact format without coordinates
                message = f"P{self.world.robot.unum}T{target_player_id}"
                message_bytes = message.encode('utf-8')
            
            self.radio.commit_announcement(message_bytes)
            self.pass_in_progress = True
            self.pass_target_id = target_player_id
            
        except Exception as e:
            pass

    def receive_custom_message(self, message, sender_id):
        """Handle custom messages from teammates"""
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
                    
        elif message.startswith("P"):  # Compact pass format
            try:
                if '2' in message and '_' in message:
                    # Full format with coordinates: "P224_-7_66"
                    sender_part = message[1:message.index('2')]
                    target_part = message[message.index('2')+1:message.index('_')]
                    
                    if sender_part.isdigit() and target_part.isdigit():
                        sender_id = int(sender_part)
                        target_id = int(target_part)
                        
                        # Extract coordinates
                        coord_part = message[message.index('_')+1:]
                        coords = coord_part.split('_')
                        if len(coords) >= 2 and coords[0] and coords[1]:
                            target_x = float(coords[0]) / 10.0
                            target_y = float(coords[1]) / 10.0
                            self.handle_pass_message(sender_id, target_id, [target_x, target_y])
                        else:
                            self.handle_pass_message(sender_id, target_id, None)
                elif 'T' in message:
                    # Compact format without coordinates
                    sender_part = message[1:message.index('T')]
                    target_part = message[message.index('T')+1:]
                    if sender_part.isdigit() and target_part.isdigit():
                        sender_id = int(sender_part)
                        target_id = int(target_part)
                        self.handle_pass_message(sender_id, target_id, None)
            except (ValueError, IndexError, AttributeError):
                pass

    def handle_pass_message(self, sender_id, target_id, target_position):
        """Handle pass message processing with validation"""
        
        # Don't process messages from ourselves
        if sender_id == self.world.robot.unum:
            return
            
        # Validate the message
        if (target_id == self.world.robot.unum and 
            sender_id != self.world.robot.unum and
            sender_id > 0 and sender_id <= 11):  # Valid player numbers
            
            # Additional validation: check if sender is actually near the ball
            ball_pos = self.world.ball_abs_pos[:2]
            teammate_positions_dict = self.get_teammate_positions_dict(Strategy(self.world))
            
            if sender_id in teammate_positions_dict:
                sender_pos = teammate_positions_dict[sender_id]
                sender_ball_dist = np.linalg.norm(np.array(sender_pos) - np.array(ball_pos))
                
                # Only accept pass if sender is reasonably close to the ball
                if sender_ball_dist < 3.0:  # 3 meters from ball
                    self.waiting_for_pass = True
                    self.pass_sender_id = sender_id
                    self.pass_start_time = self.world.time_local_ms / 1000.0
                    
                    if self.enable_draw:
                        self.world.draw.annotation(self.world.robot.loc_head_position[:2], 
                                                f"PASS FROM {sender_id}", 
                                                self.world.draw.Color.cyan, "pass_reception")
                else:
                    # Sender too far from ball, ignore pass
                    self.waiting_for_pass = False
            else:
                # Don't know sender position, be conservative
                self.waiting_for_pass = False
        else:
            self.waiting_for_pass = False



    def hear_message(self, msg: bytearray, direction, timestamp: float) -> None:
        """Override hear_message to handle custom communication"""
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
        """Extract sender ID from custom message"""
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
        """Get the closest player to the ball"""
        point_preferences, _ = role_assignment(strategyData.teammate_positions, 
                                             GenerateFormation(strategyData.play_mode, 
                                                             self.world.ball_abs_pos[:2], self.world))
        closest_players = self.players_by_distance(point_preferences, self.world.ball_abs_pos[:2])
        return closest_players[0] if closest_players else None

    def get_teammate_positions_dict(self, strategyData):
        """Convert teammate positions to dict"""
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
            # Draw minimum pass distance circle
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
                # Check minimum pass distance
                distance_to_teammate = np.linalg.norm(np.array(pos_rounded) - np.array(ball_carrier_pos_rounded))
                if distance_to_teammate >= min_pass_distance:
                    available_teammates[pid] = pos_rounded
                elif self.enable_draw:
                    # Visualize teammates that are too close
                    drawer.circle(pos_rounded, 0.4, 2, drawer.Color.orange, "too_close_teammates")
                    drawer.annotation(pos_rounded, f"Player {pid} Too Close ({distance_to_teammate:.1f}m)", 
                                    drawer.Color.orange, "too_close_label")
        
        if not available_teammates:
            if self.enable_draw:
                drawer.annotation(ball_carrier_pos_rounded, "NO VALID PASS TARGETS - DRIBBLE", 
                                drawer.Color.red, "no_pass_targets")
            return None, None

        # ====== MISSING LOGIC - ADD THIS PART ======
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
        # ====== END OF MISSING LOGIC ======
    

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



        #Change that this only happens when doing role assignment
        if (not strategyData.IsFormationReady(point_preferences) and strategyData.ball_dist > 1 and not self.waiting_for_pass): 
            final_target = strategyData.my_desired_position
            orientation = strategyData.my_desired_orientation
            current_pos = strategyData.mypos
            ball_pos = self.world.ball_abs_pos[:2]
            
            # Draw ball safe zone
            self.world.draw.circle(ball_pos, 1.2, 1, self.world.draw.Color.orange, "ball_safe_zone")
            
            # Get the ball carrier (closest player to ball)
            closest_players_to_ball = self.players_by_distance(point_preferences, ball_pos)
            ball_carrier = closest_players_to_ball[0]
            
            # Calculate distance from final target to ball
            target_to_ball_distance = np.linalg.norm(np.array(final_target) - np.array(ball_pos))
            
            # Check if this player is the ball carrier AND their target is meant to be near the ball
            is_ball_carrier = strategyData.player_unum == ball_carrier
            is_near_ball_target = target_to_ball_distance < 1.0  # Target is within 1m of ball
            
            if is_ball_carrier and is_near_ball_target:
                # BALL CARRIER with target near ball - use careful approach to avoid premature kicking
                self.world.draw.annotation(current_pos, "BALL CARRIER: CAREFUL APPROACH", self.world.draw.Color.blue, "status")
                
                # Calculate approach point - stop a bit before the final target to avoid kicking
                approach_distance = 0.3  # Stop 0.3m before the target to be safe
                to_target_vector = np.array(final_target) - np.array(current_pos)
                to_target_distance = np.linalg.norm(to_target_vector)
                
                if to_target_distance > 0:
                    to_target_dir = to_target_vector / to_target_distance
                    # If we're getting close to the ball, slow down and be careful
                    if to_target_distance > approach_distance:
                        # Move to a point just before the final target
                        careful_target = np.array(final_target) - to_target_dir * approach_distance
                        target_to_use = careful_target
                        self.world.draw.annotation(careful_target, "CAREFUL TARGET", self.world.draw.Color.blue, "careful_target")
                        self.world.draw.circle(careful_target, 0.2, 2, self.world.draw.Color.blue, "careful_target")
                    else:
                        # We're very close, just stop to avoid kicking
                        target_to_use = current_pos  # Stay where we are
                        self.world.draw.annotation(current_pos, "TOO CLOSE - STOPPING", self.world.draw.Color.red, "status")
                else:
                    target_to_use = final_target
                    
                self.using_waypoint = False
                self.current_waypoint = None
                self.world.draw.line(current_pos, target_to_use, 2, self.world.draw.Color.blue, "careful_path")
                
            elif not is_ball_carrier:
                # NON-BALL-CARRIER - only avoid when actually near the ball
                current_distance_to_ball = np.linalg.norm(np.array(current_pos) - np.array(ball_pos))
                
                # Initialize target_to_use to final_target by default
                target_to_use = final_target
                
                # Calculate if the ball is between us and our target (only avoid if ball is in our path)
                ball_in_path = self.is_ball_in_path(current_pos, final_target, ball_pos, 2.0)
                
                # Only consider avoidance if we're relatively close to the ball OR ball is directly in our path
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
                        # We have an existing waypoint, check if we're close to it
                        distance_to_waypoint = np.linalg.norm(np.array(current_pos) - np.array(self.current_waypoint))
                        if distance_to_waypoint > 0.5:  # Not yet reached waypoint
                            needs_waypoint = False  # Keep using current waypoint
                            target_to_use = self.current_waypoint
                            self.world.draw.annotation(current_pos, f"MOVING TO WAYPOINT ({distance_to_waypoint:.1f}m)", self.world.draw.Color.yellow, "status")
                        else:
                            # Reached waypoint, check if we can go to final target
                            if self.is_path_safe(current_pos, final_target, ball_pos, 1.5):
                                self.using_waypoint = False
                                self.current_waypoint = None
                                target_to_use = final_target
                                self.world.draw.annotation(current_pos, "REACHED WAYPOINT", self.world.draw.Color.green, "status")
                            else:
                                # Still unsafe, calculate new waypoint
                                needs_waypoint = True
                                waypoint_reason = "PATH STILL UNSAFE"
                
                # Calculate new waypoint if needed
                if needs_waypoint:
                    self.current_waypoint = self.calculate_avoidance_waypoint(
                        current_pos, final_target, ball_pos, 1.2)
                    self.using_waypoint = True
                    target_to_use = self.current_waypoint
                    self.world.draw.annotation(current_pos, f"AVOIDING: {waypoint_reason}", self.world.draw.Color.orange, "status")
                
                # If no waypoint needed and we're not using one, go directly to target
                if not needs_waypoint and not self.using_waypoint:
                    target_to_use = final_target
                    if should_consider_avoidance:
                        self.world.draw.annotation(current_pos, "SAFE PATH", self.world.draw.Color.green, "status")
                    else:
                        self.world.draw.annotation(current_pos, "FAR FROM BALL", self.world.draw.Color.red, "status")
                
                # Visualize the current path
                if self.using_waypoint and self.current_waypoint is not None:
                    self.world.draw.line(current_pos, self.current_waypoint, 2, self.world.draw.Color.yellow, "waypoint_path")
                    self.world.draw.circle(self.current_waypoint, 0.4, 2, self.world.draw.Color.yellow, "waypoint")
                    self.world.draw.line(self.current_waypoint, final_target, 1, self.world.draw.Color.yellow, "waypoint_to_target")
                else:
                    self.world.draw.line(current_pos, target_to_use, 2, self.world.draw.Color.green, "direct_path")
            else:
                # Ball carrier but target is not near ball - go directly
                target_to_use = final_target
                self.using_waypoint = False
                self.current_waypoint = None
                self.world.draw.annotation(current_pos, "BALL CARRIER: DIRECT TO TARGET", self.world.draw.Color.blue, "status")
                self.world.draw.line(current_pos, target_to_use, 2, self.world.draw.Color.blue, "direct_path")
            
            # Always draw the final target
            self.world.draw.circle(final_target, 0.3, 2, self.world.draw.Color.blue, "final_target")
            self.world.draw.annotation(final_target, "FINAL TARGET", self.world.draw.Color.blue, "final_target")
            
            # Move to the calculated target with careful movement for ball carrier near ball
            if is_ball_carrier and is_near_ball_target:
                # Use careful movement when near ball
                safe_target = self.careful_move_near_ball(target_to_use, ball_pos, 0.3)
                return self.move(safe_target, orientation=orientation, avoid_obstacles=False)  # Turn off obstacles for more precise control
            else:
                return self.move(target_to_use, orientation=orientation)



        ball_pos = self.world.ball_abs_pos[:2]
        my_number = strategyData.player_unum
        teammate_positions = strategyData.teammate_positions
        teammate_positions = [x if x is not None else [-16, 0] for x in teammate_positions]
        opponent_positions = strategyData.opponent_positions
        opponent_positions = [x if x is not None else [25, 0] for x in opponent_positions]

        teammate_positions_dict = {i+1: pos for i, pos in enumerate(teammate_positions) if pos is not None}
            
        closest_players_to_ball = self.players_by_distance(point_preferences, ball_pos)
        ball_carrier = closest_players_to_ball[0]





        # Game is playing - default behavior
        if strategyData.play_mode == self.world.M_PLAY_ON:
            ball_pos = self.world.ball_abs_pos[:2]
            my_number = strategyData.player_unum
            
            # Ball carrier logic
            if my_number == self.get_closest_player_to_ball(strategyData) or self.is_ball_carrier:

                goal_pos = [15.5, 0]  
                
                # Check for shooting opportunity
                enemy_distances = self.get_enemy_distances(ball_pos, strategyData.opponent_positions)
                closest_enemy_distance = enemy_distances[0] if enemy_distances else float('inf')
                distance_to_goal = self.get_distance(ball_pos, goal_pos)
                has_clear_shot = (closest_enemy_distance > 3) and (distance_to_goal < 5)

                if has_clear_shot:
                    return self.kickTarget(strategyData, strategyData.mypos, goal_pos)

                # Default: move toward goal
                target_pos = self.move_toward_goal(ball_pos, goal_pos, distance=0)
                orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(goal_pos)
                return self.move(target_pos, orientation)
            else:
                # Not ball carrier - move to formation position
                strategyData.my_desired_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(
                    point_preferences[self.get_closest_player_to_ball(strategyData)]
                )
                return self.move(strategyData.my_desired_position, strategyData.my_desired_orientation)

        orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)
        return self.move(strategyData.my_desired_position, orientation)

    def getPositionOnLine(self, pos1, pos2, percentage):
        t = percentage / 100.0
        x = pos1[0] + t * (pos2[0] - pos1[0])
        y = pos1[1] + t * (pos2[1] - pos1[1])
        return (x, y)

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
    