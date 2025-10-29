import numpy as np
import math as Math

def role_assignment(teammate_positions, formation_positions, ball_position):
    point_preferences = {1: None, 2: None, 3: None, 4: None, 5: None}
    keys_preferences = {0: None, 1: None, 2: None, 3: None, 4: None}
    unmatched_players = [1, 2, 3, 4, 5]

    replacement_value_teammate = [-16, 0]
    teammate_positions = [x if x is not None else replacement_value_teammate for x in teammate_positions]

    # Step 1: Find the closest player to the ball
    ball_distances = []
    for i, player_pos in enumerate(teammate_positions):
        distance = ((player_pos[0] - ball_position[0]) ** 2 + (player_pos[1] - ball_position[1]) ** 2) ** 0.5
        ball_distances.append((distance, i + 1))  # Store (distance, player_index)
    
    # Sort by distance to ball and get the closest player
    ball_distances.sort(key=lambda x: x[0])
    closest_player_to_ball = ball_distances[0][1]  # Player index (1-5)
    
    # Step 2: Remove the ball player from unmatched players and assign them to position 0
    if closest_player_to_ball in unmatched_players:
        unmatched_players.remove(closest_player_to_ball)
        point_preferences[closest_player_to_ball] = 0  # Position 0 is now the ball position
        keys_preferences[0] = closest_player_to_ball

    # Step 3: Generate preferences for remaining players and positions
    players_preferenced_indices = []
    formation_preferences_indices = []
    
    # For players: preferences for formation positions (excluding position 0 - ball)
    for x in teammate_positions:
        distances = []
        for i, y in enumerate(formation_positions):
            # Skip position 0 if it's reserved for ball (or handle accordingly)
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        sorted_indices = sorted(range(len(distances)), key=lambda i: distances[i])
        players_preferenced_indices.append(sorted_indices)

    # For formation positions: preferences for players
    for x in formation_positions:
        distances = []
        for y in teammate_positions:
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        sorted_indices = sorted(range(len(distances)), key=lambda i: distances[i])
        formation_preferences_indices.append(sorted_indices)

    # Step 4: Run stable marriage for remaining players and positions (excluding ball assignment)
    while unmatched_players:
        player_index = unmatched_players.pop(0)
        player_list_index = player_index - 1

        # Skip if this is the ball player (already assigned)
        if player_index == closest_player_to_ball:
            continue

        for formation_idx in players_preferenced_indices[player_list_index]:
            # Skip position 0 (ball position) as it's already assigned
            if formation_idx == 0:
                continue
                
            if keys_preferences[formation_idx] is None:
                point_preferences[player_index] = formation_idx
                keys_preferences[formation_idx] = player_index
                break  
            else:
                current_player = keys_preferences[formation_idx]
                current_player_list_index = current_player - 1
                current_player_rank = formation_preferences_indices[formation_idx].index(current_player_list_index)
                new_player_rank = formation_preferences_indices[formation_idx].index(player_list_index)

                if new_player_rank < current_player_rank:
                    point_preferences[player_index] = formation_idx
                    keys_preferences[formation_idx] = player_index
                    unmatched_players.append(current_player)
                    break  

    # Create formation preferences copy
    formation_preferences = point_preferences.copy()

    # Convert indices to actual positions
    for player_idx in point_preferences:
        formation_idx = point_preferences[player_idx]
        if formation_idx == 0:  # Ball position
            point_preferences[player_idx] = ball_position
        elif formation_idx is not None:  # Regular formation position
            point_preferences[player_idx] = formation_positions[formation_idx]

    return point_preferences, formation_preferences