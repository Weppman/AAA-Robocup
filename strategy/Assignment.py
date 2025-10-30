def role_assignment(teammate_positions, formation_positions, ball_position):
    point_preferences = {1: None, 2: None, 3: None, 4: None, 5: None}
    keys_preferences = {0: None, 1: None, 2: None, 3: None, 4: None}
    unmatched_players = [1, 2, 3, 4, 5]

    replacement_value_teammate = [-16, 0]
    teammate_positions = [x if x is not None else replacement_value_teammate for x in teammate_positions]

    # Step 1: Always assign player 1 as goalkeeper to position 0
    goalkeeper_player = 1  # Fixed goalkeeper assignment
    if goalkeeper_player in unmatched_players:
        unmatched_players.remove(goalkeeper_player)
        point_preferences[goalkeeper_player] = 0
        keys_preferences[0] = goalkeeper_player

    # Step 2: Find which formation position is closest to the ball
    ball_to_formation_distances = []
    for i, formation_pos in enumerate(formation_positions):
        if i == 0:  # Skip goalkeeper position
            continue
        distance = ((formation_pos[0] - ball_position[0]) ** 2 + 
                   (formation_pos[1] - ball_position[1]) ** 2) ** 0.5
        ball_to_formation_distances.append((distance, i))
    
    # Sort by distance to ball and get the closest formation position
    ball_to_formation_distances.sort(key=lambda x: x[0])
    ball_formation_position = ball_to_formation_distances[0][1]  # Position index closest to ball
    
    # Step 3: Find the closest NON-GOALKEEPER player to the ball
    ball_distances = []
    for i, player_pos in enumerate(teammate_positions):
        player_index = i + 1
        # Skip the goalkeeper
        if player_index == goalkeeper_player:
            continue
        distance = ((player_pos[0] - ball_position[0]) ** 2 + 
                   (player_pos[1] - ball_position[1]) ** 2) ** 0.5
        ball_distances.append((distance, player_index))
    
    # Sort by distance to ball and get the closest non-goalkeeper player
    ball_distances.sort(key=lambda x: x[0])
    ball_player = ball_distances[0][1]  # Player closest to ball
    
    # Remove ball player from unmatched players
    if ball_player in unmatched_players:
        unmatched_players.remove(ball_player)
    
    # Step 4: Assign ball player to the formation position closest to the ball
    if keys_preferences[ball_formation_position] is None:
        point_preferences[ball_player] = ball_formation_position
        keys_preferences[ball_formation_position] = ball_player
    else:
        # If the ball position is already taken, we'll handle this in stable marriage
        unmatched_players.append(ball_player)

    # Step 5: Generate preferences for remaining players and positions
    players_preferenced_indices = []
    formation_preferences_indices = []
    
    # For players: preferences for formation positions (positions 1-4 only)
    for i, x in enumerate(teammate_positions):
        player_index = i + 1
        # Goalkeeper doesn't need preferences for field positions
        if player_index == goalkeeper_player:
            players_preferenced_indices.append([])  # Empty list for goalkeeper
            continue
            
        distances = []
        # Only consider field positions (1-4), skip position 0 (goalkeeper)
        for pos_idx in range(1, len(formation_positions)):  # positions 1-4
            y = formation_positions[pos_idx]
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        
        # Get indices sorted by distance (positions 1-4)
        sorted_indices = sorted(range(1, len(formation_positions)), key=lambda i: distances[i-1])
        players_preferenced_indices.append(sorted_indices)

    # For formation positions: preferences for players
    for i, x in enumerate(formation_positions):
        distances = []
        
        # For goalkeeper position (0), only consider goalkeeper
        if i == 0:
            formation_preferences_indices.append([goalkeeper_player])
            continue
            
        # For field positions (1-4), calculate distances to all non-goalkeeper players
        for player_num in range(1, 6):
            if player_num == goalkeeper_player:  # Skip goalkeeper
                continue
            player_pos = teammate_positions[player_num - 1]
            distance = ((x[0] - player_pos[0]) ** 2 + (x[1] - player_pos[1]) ** 2) ** 0.5
            distances.append((distance, player_num))
        
        # Sort by distance and extract player numbers
        distances.sort(key=lambda x: x[0])
        sorted_player_numbers = [player_num for _, player_num in distances]
        formation_preferences_indices.append(sorted_player_numbers)

    # Step 6: Run stable marriage for remaining players
    # Give ball player highest priority for the ball position
    if ball_player in unmatched_players:
        # Ball player should try to get the ball position first
        player_list_index = ball_player - 1
        player_preferences = players_preferenced_indices[player_list_index][:]
        
        # Try to assign ball player to ball position first
        if (keys_preferences[ball_formation_position] is None and 
            ball_formation_position in player_preferences):
            point_preferences[ball_player] = ball_formation_position
            keys_preferences[ball_formation_position] = ball_player
            unmatched_players.remove(ball_player)
        else:
            # If ball position is taken, try other positions
            for formation_idx in player_preferences:
                if keys_preferences[formation_idx] is None:
                    point_preferences[ball_player] = formation_idx
                    keys_preferences[formation_idx] = ball_player
                    unmatched_players.remove(ball_player)
                    break

    # Process remaining unmatched players
    while unmatched_players:
        player_index = unmatched_players.pop(0)
        
        # Skip if already assigned
        if point_preferences[player_index] is not None:
            continue
            
        # Skip goalkeeper (already assigned)
        if player_index == goalkeeper_player:
            continue
            
        player_list_index = player_index - 1

        # Make a copy of preferences to avoid modifying during iteration
        player_preferences = players_preferenced_indices[player_list_index][:]
        
        assigned = False
        for formation_idx in player_preferences:
            if keys_preferences[formation_idx] is None:
                # Assign player to formation position
                point_preferences[player_index] = formation_idx
                keys_preferences[formation_idx] = player_index
                assigned = True
                break  
            else:
                current_player = keys_preferences[formation_idx]
                
                # Get preference ranks
                try:
                    current_player_rank = formation_preferences_indices[formation_idx].index(current_player)
                    new_player_rank = formation_preferences_indices[formation_idx].index(player_index)
                except ValueError:
                    continue

                if new_player_rank < current_player_rank:
                    # New player is preferred, replace the current assignment
                    point_preferences[player_index] = formation_idx
                    keys_preferences[formation_idx] = player_index
                    point_preferences[current_player] = None  # Remove old assignment
                    unmatched_players.append(current_player)
                    assigned = True
                    break
        
        # If player couldn't be assigned, find any available position
        if not assigned:
            for pos_idx in range(len(formation_positions)):
                if keys_preferences[pos_idx] is None:
                    point_preferences[player_index] = pos_idx
                    keys_preferences[pos_idx] = player_index
                    break

    
    # Convert to actual positions
    position_assignment = {}
    for player_num, position_idx in point_preferences.items():
        if position_idx is not None:
            position_assignment[player_num] = formation_positions[position_idx]
        else:
            # Fallback position
            position_assignment[player_num] = formation_positions[0]
    
    return position_assignment