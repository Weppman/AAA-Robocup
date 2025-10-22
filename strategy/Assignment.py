import numpy as np
import math as Math

def role_assignment(teammate_positions, formation_positions):

    point_preferences = {1: None, 2: None, 3: None, 4: None, 5: None}
    keys_preferences = {0: None, 1: None, 2: None, 3: None, 4: None}
    unmatched_players = [1, 2, 3, 4, 5]

    replacement_value_teammate = [-16,0]

    teammate_positions = [x if x is not None else replacement_value_teammate for x in teammate_positions]


    players_preferenced_indices = []
    formation_preferences_indices = []
    

    for x in teammate_positions:
        distances = []
        for y in formation_positions:
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        sorted_indices = sorted(range(len(distances)), key=lambda i: distances[i])
        players_preferenced_indices.append(sorted_indices)

    for x in formation_positions:
        distances = []
        for y in teammate_positions:
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        sorted_indices = sorted(range(len(distances)), key=lambda i: distances[i])
        formation_preferences_indices.append(sorted_indices)

    while unmatched_players:
        player_index = unmatched_players.pop(0)
        player_list_index = player_index - 1

        for formation_idx in players_preferenced_indices[player_list_index]:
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

    
    formation_preferences = point_preferences.copy()




    for player_idx in point_preferences:
        formation_idx = point_preferences[player_idx]
        if formation_idx is not None:
            point_preferences[player_idx] = formation_positions[formation_idx]




    return point_preferences, formation_preferences