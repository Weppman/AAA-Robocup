import numpy as np
import math as Math

def role_assignment(teammate_positions, formation_positions): 

    # Input : Locations of all teammate locations and positions
    # Output : Map from unum -> positions
    #-----------------------------------------------------------#
    point_preferences = {0:None, 1:None, 2:None, 3:None, 4:None}

    unmatched_players = [0,1,2,3,4]

    preferenced_point = []

    for x in teammate_positions:
        distances = []
        
        for y in formation_positions:
            distances.append(Math.sqrt())


    while unmatched_players:
        print("do")


    return point_preferences