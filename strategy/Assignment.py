import numpy as np
import math as Math

def role_assignment(teammate_positions, formation_positions):

    point_preferences = {0: None, 1: None, 2: None, 3: None}
    keys_preferences = {0: None, 1: None, 2: None, 3: None}
    unmatched_players = [0, 1, 2, 3]


    players_preferenced_point = []
    formation_preferences_point = []


    for x in teammate_positions:
        distances = []
        for y in formation_positions:
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        sorted_pairs = sorted(zip(distances, formation_positions), key=lambda x: x[0])
        sorted_distances, sorted_coordinates = zip(*sorted_pairs)
        players_preferenced_point.append(sorted_coordinates)


    for x in formation_positions:
        distances = []
        for y in teammate_positions:
            distances.append(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5)
        sorted_pairs = sorted(zip(distances, teammate_positions), key=lambda x: x[0])
        sorted_distances, sorted_coordinates = zip(*sorted_pairs)
        formation_preferences_point.append(sorted_coordinates)




    while unmatched_players:
        player_index = unmatched_players.pop(0)
        player_position = teammate_positions[player_index]


        for preferred_formation in players_preferenced_point[player_index]:
            formation_index = formation_positions.index(preferred_formation)


            if formation_index not in point_preferences.values():

                point_preferences[player_index] = formation_index

                keys_preferences[formation_index] = player_index
                break  
            else:
                current_player = keys_preferences[formation_index]
                current_player_rank = formation_preferences_point[formation_index].index(teammate_positions[current_player])
                new_player_rank = formation_preferences_point[formation_index].index(player_position)

                if new_player_rank < current_player_rank:

                    point_preferences[player_index] = formation_index
                    keys_preferences[formation_index] = player_index

                    unmatched_players.append(current_player)
                    break  


    for x in range(5):
        idx = point_preferences.get(x)
        if idx is not None:
            point_preferences[x] = formation_positions[idx]

    return point_preferences


