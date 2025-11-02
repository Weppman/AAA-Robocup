import numpy as np
import random

def GenerateFormation(gameState, ballPosition, world, strategyData):



    # M_OUR_DIR_FREE_KICK = 6
    # M_OUR_GOAL = 7

    # M_THEIR_DIR_FREE_KICK = 15
    # M_THEIR_GOAL = 16

    # M_BEFORE_KICKOFF = 18
    # M_GAME_OVER = 19





    if (gameState == world.M_OUR_KICKOFF):
        return our_kickoff()
    elif (gameState == world.M_OUR_CORNER_KICK):
        return our_corner(ballPosition)
    elif(gameState == world.M_THEIR_KICKOFF):
        return their_kickoff()
    elif(gameState == world.M_OUR_FREE_KICK):
        return our_free_kick(ballPosition)
    elif(gameState == world.M_OUR_PASS):
        return play_on(ballPosition,strategyData)
    elif(gameState == world.M_OUR_GOAL_KICK):
        return our_goal_kick(ballPosition)
    elif(gameState == world.M_PLAY_ON):
        return play_on(ballPosition,strategyData)
    elif(gameState == world.M_OUR_KICK_IN):
        return our_kick_in(ballPosition)
    elif(gameState == world.M_THEIR_KICK_IN):
        return their_kick_in(ballPosition)
    elif(gameState == world.M_THEIR_FREE_KICK):
        return their_free_kick(ballPosition)
    elif(gameState == world.M_THEIR_GOAL_KICK):
        return their_goal_kick(ballPosition)
    elif(gameState == world.M_THEIR_CORNER_KICK):
        return their_corner(ballPosition)
    else:
        return [
            np.array([-13,0]),
            np.array([-7.5, -4]),
            np.array([-7.5, 4]),
            np.array([-2, 2]),
            np.array([-2, -2])
            ]


def our_kickoff():
    formation = [
        np.array([-13,0]),
        np.array([-7.5, -4]),
        np.array([-7.5, 4]),
        np.array([-2, 2]),
        np.array([-0.5, 0])
    ]
    return formation

def their_kickoff():
    formation = [
        np.array([-13,0]),
        np.array([-7.5, -4]),
        np.array([-7.5, 4]),
        np.array([-2.1,0]),
        np.array([-2, -2])
    ]
    return formation

def setup_defensive_positions_aggressive_left(opponent_positions, ball_position, num_allies=5):
    """
    Aggressive marking from left side - positions closer to opponents
    """
    FIELD_X_MIN, FIELD_X_MAX = -15, 15
    FIELD_Y_MIN, FIELD_Y_MAX = -10, 10
    OUR_GOAL_X = -15
    
    valid_opponents = [opp for opp in opponent_positions if opp is not None]
    defensive_positions = []
    
    # Position 1: Goal defender
    goal_x = OUR_GOAL_X + 1.0
    
    if ball_position is not None:
        ball_y = max(min(ball_position[1], FIELD_Y_MAX - 0.5), FIELD_Y_MIN + 0.5)
    else:
        ball_y = 0
    
    defensive_positions.append([goal_x, ball_y])
    defensive_positions.append(ball_position)


    valid_opponents.sort(key=lambda opp: opp[0])

    for i in range(1, num_allies-1):
        if i-1 < len(valid_opponents):
            opp = valid_opponents[i-1]

            mark_x = min(opp[0] - 0.5, -8) 
            mark_x = max(mark_x, goal_x + 2.0)  
            
            mark_y = opp[1] 

            mark_x = max(min(mark_x, FIELD_X_MAX - 0.5), FIELD_X_MIN + 0.5)
            mark_y = max(min(mark_y, FIELD_Y_MAX - 0.5), FIELD_Y_MIN + 0.5)
            
            defensive_positions.append([mark_x, mark_y])
        else:
            zone_positions = [
                [-13.5, -4.0],  # Near post
                [-13.5, 4.0],   # Far post
                [-11.0, -7.0],  # Left wing
                [-11.0, 7.0]    # Right wing
            ]
            
            if i-1 < len(zone_positions):
                defensive_positions.append(zone_positions[i-1])
            else:
                defensive_positions.append([goal_x, 0])
    
    return defensive_positions


def play_on(ballPosition,strategyData):


    if strategyData.team_dist_to_ball == None or strategyData.opp_dist_to_ball == None:
        formation = [
            np.array([-14.5, 0]),    # Goalkeeper
            np.array([ballPosition[0]-1, min(ballPosition[1]+3, 9.5)]),  # Left Defender
            np.array([ballPosition[0]-1, max(ballPosition[1]-3, -9.5)]),   # Right Defender
            np.array([ballPosition[0]-0.2,ballPosition[1]]),    # Forward Left
            np.array([ballPosition[0]-5, ballPosition[1]])      # Forward Right
        ]
        return formation

    if strategyData.team_dist_to_ball <= strategyData.opp_dist_to_ball or ballPosition[0] >= -1.5:
        if ballPosition[1] > 0:
            formation = [
                np.array([-14.5, 0]),    # Goalkeeper
                np.array([ballPosition[0]-1, min(ballPosition[1]+3, 9.5)]),  # Left Defender
                np.array([ballPosition[0]-1, max(ballPosition[1]-2.8, -9.5)]),   # Right Defender
                np.array([ballPosition[0]-0.2,ballPosition[1]]),    # Forward Left
                np.array([ballPosition[0]-5, ballPosition[1]])      # Forward Right
            ]
        else:
            formation = [
                np.array([-14.5, 0]),    # Goalkeeper
                np.array([ballPosition[0]-1, min(ballPosition[1]+2.8, 9.5)]),  # Left Defender
                np.array([ballPosition[0]-1, max(ballPosition[1]-3, -9.5)]),   # Right Defender
                np.array([ballPosition[0]-0.2,ballPosition[1]]),    # Forward Left
                np.array([ballPosition[0]-5, ballPosition[1]])      # Forward Right
            ]            
    elif ballPosition[0] <= -12:
        formation = [
            np.array([ballPosition[0], ballPosition[1]]),    # Goalkeeper
            np.array([ballPosition[0], ballPosition[1]]),  # Left Defender
            np.array([ballPosition[0], ballPosition[1]]),   # Right Defender
            np.array([ballPosition[0],ballPosition[1]]),    # Forward Left
            np.array([ballPosition[0], ballPosition[1]]) ]     # Forward Right
    else:
        print(ballPosition[0], ballPosition[1])
        formation = setup_defensive_positions_aggressive_left(strategyData.opponent_positions, ballPosition, num_allies=5)
        #print("FORMATION POSITIONS: ", formation)
        #print("OPPONENT POSITIONS: ", strategyData.opponent_positions)



    return formation 

def our_corner(ballPosition):
    if(ballPosition[1] > 0):
        formation = [
            np.array([-13,0]),
            np.array([9, -4]),
            np.array([9, 4]),
            np.array([ballPosition[0] - 0.2, ballPosition[1]]),
            np.array([12.5, -5])
        ]  
    else:
        formation = [
            np.array([-13,0]),
            np.array([9, -4]),
            np.array([9, 4]),
            np.array([ballPosition[0] - 0.2, ballPosition[1]]),
            np.array([12.5, 5])
        ]  
    return formation

def their_corner(ballPosition): 
    if(ballPosition[1] > 0):
        formation = [
            np.array([-13,0]),
            np.array([-9, -4]),
            np.array([-9, 4]),
            np.array([ballPosition[0] - 2, ballPosition[1]-3]),
            np.array([-12.5, -5])
        ]  
    else:
        formation = [
            np.array([-13,0]),
            np.array([-9, -4]),
            np.array([-9, 4]),
            np.array([ballPosition[0] - 2, ballPosition[1]+3]),
            np.array([-12.5, 5])
        ]  
    return formation


def our_free_kick(ballPosition):
    if line_length(ballPosition, [15,0]) > 15:
        attacker_pos=[(ballPosition[0]+15)/3, (ballPosition[1]+0)/3]
    else:
        attacker_pos= [(ballPosition[0]+15)/2, (ballPosition[1]+0)/2 ]
    formation = [
        np.array([-13,0]),
        np.array([max([ballPosition[0]-4, -14.5]), max([ballPosition[1]-5, -9.5])]),
        np.array([max([ballPosition[0]-4, -14.5]), min([ballPosition[1]+5, 9.5])]),
        np.array([ballPosition[0]-0.2, ballPosition[1]] ),
        np.array(attacker_pos)
    ]
    return formation

def their_free_kick(ballPosition):
    if line_length(ballPosition, [-15,0]) > 15:
        defender_pos=[(ballPosition[0]-15)/3, (ballPosition[1]+0)/3]
    else:
        defender_pos= [(ballPosition[0]-15)/2, (ballPosition[1]+0)/2 ]
    if ballPosition[1] > 0:
        formation = [
            np.array([-13,0]),
            np.array([max([ballPosition[0]-4, -14.5]), max([ballPosition[1]-5, -9.5])]),
            np.array([max([ballPosition[0]-4, -14.5]), min([ballPosition[1]+5, 9.5])]),
            np.array([ballPosition[0]-3, ballPosition[1]-1.5] ),
            np.array(defender_pos)
        ]
    else:
        formation = [
            np.array([-13,0]),
            np.array([max([ballPosition[0]-4, -14.5]), max([ballPosition[1]-5, -9.5])]),
            np.array([max([ballPosition[0]-4, -14.5]), min([ballPosition[1]+5, 9.5])]),
            np.array([ballPosition[0]-3, ballPosition[1]+1.5] ),
            np.array(defender_pos)
        ]       
    return formation


def our_goal_kick(ballPosition):
    if(ballPosition[1] < 0):
        formation = [
            np.array([ballPosition[0]-0.3, ballPosition[1] - 2]),    # Goalkeeper
            np.array([-7.5, -4]),
            np.array([-7.5, 4]),
            np.array([-2, 2]),
            np.array([-2, -2])
        ]
    else:
        formation = [
            np.array([ballPosition[0]-0.3, ballPosition[1] + 2]),    # Goalkeeper
            np.array([-7.5, -4]),
            np.array([-7.5, 4]),
            np.array([-2, 2]),
            np.array([-2, -2])
        ]


    return formation

def their_goal_kick(ballPosition): 
    formation = [
        np.array([-13, 0]),   
        np.array([10, -4]),
        np.array([10, 4]),
        np.array([7, 2]),
        np.array([7, -2])
    ]
    return formation

def our_kick_in(ballPosition):
    if(ballPosition[1] >= 0):
        if (ballPosition[0] > 0):
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]-2]),
                np.array([ballPosition[0] -2, ballPosition[1]-2]),
                np.array([ballPosition[0], ballPosition[1] - 0.3]),
                np.array([ballPosition[0], ballPosition[1]-4])
            ] 
        else:
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]-2]),
                np.array([ballPosition[0] -2, ballPosition[1]-2]),
                np.array([ballPosition[0], ballPosition[1] - 0.3]),
                np.array([ballPosition[0], ballPosition[1]-4])
            ] 
    else:
        if (ballPosition[0] > 0):
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]+2]),
                np.array([ballPosition[0] -2, ballPosition[1]+2]),
                np.array([ballPosition[0], ballPosition[1] + 0.3]),
                np.array([ballPosition[0], ballPosition[1]+4])
            ] 
        else:
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]+2]),
                np.array([ballPosition[0] -2, ballPosition[1]+2]),
                np.array([ballPosition[0], ballPosition[1] + 0.3]),
                np.array([ballPosition[0], ballPosition[1]+4])
            ] 
    return formation


def their_kick_in(ballPosition):
    if(ballPosition[1] > 0):
        formation = [      
            np.array([-13,0]),
            np.array([ballPosition[0] +4, ballPosition[1]-2]),
            np.array([ballPosition[0], ballPosition[1]-3]),
            np.array([ballPosition[0] -4, ballPosition[1]-2]),
            np.array([ballPosition[0] -2, ballPosition[1]-4])
        ]
    else:
        formation = [
            np.array([-13,0]),
            np.array([ballPosition[0] +4, ballPosition[1]+2]),
            np.array([ballPosition[0], ballPosition[1]+3]),
            np.array([ballPosition[0] -4, ballPosition[1]+2]),
            np.array([ballPosition[0] -2, ballPosition[1]+4])
        ]  
    return formation   


def line_length(ballPosition, otherPosition):
    length =  ((otherPosition[0]-ballPosition[0])**2 + (otherPosition[1]-ballPosition[1])**2)**0.5 
    return length 