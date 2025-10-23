import numpy as np
import random

def GenerateFormation(gameState, ballPosition, world):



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
    elif(gameState == world.M_OUR_GOAL_KICK):
        return our_goal_kick(ballPosition)
    elif(gameState == world.M_PLAY_ON):
        return play_on(ballPosition)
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
        np.array([-2, 2]),
        np.array([-2, -2])
    ]
    return formation

def play_on(ballPosition):

    formation = [
        np.array([-14.5, 0]),    # Goalkeeper
        np.array([ballPosition[0]-1, ballPosition[1]+3]),  # Left Defender
        np.array([ballPosition[0]-1, ballPosition[1]-3]),   # Right Defender
        np.array([ballPosition[0]-0.2,ballPosition[1]]),    # Forward Left
        np.array([ballPosition[0]-5, ballPosition[1]])      # Forward Right
    ]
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
        np.array([max([ballPosition[0]-4, -14.5]), max([ballPosition[1]-5, -14.5])]),
        np.array([max([ballPosition[0]-4, -14.5]), min([ballPosition[1]+5, 14.5])]),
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
            np.array([max([ballPosition[0]-4, -14.5]), max([ballPosition[1]-5, -14.5])]),
            np.array([max([ballPosition[0]-4, -14.5]), min([ballPosition[1]+5, 14.5])]),
            np.array([ballPosition[0]-3, ballPosition[1]-1.5] ),
            np.array(defender_pos)
        ]
    else:
        formation = [
            np.array([-13,0]),
            np.array([max([ballPosition[0]-4, -14.5]), max([ballPosition[1]-5, -14.5])]),
            np.array([max([ballPosition[0]-4, -14.5]), min([ballPosition[1]+5, 14.5])]),
            np.array([ballPosition[0]-3, ballPosition[1]+1.5] ),
            np.array(defender_pos)
        ]       
    return formation


def our_goal_kick(ballPosition):
    formation = [
        np.array([-13, 0]),    # Goalkeeper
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
    if(ballPosition[1] > 0):
        if (ballPosition[0] > 0):
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]-2]),
                np.array([ballPosition[0] -2, ballPosition[1]-2]),
                np.array([ballPosition[0], ballPosition[1] + 0.2]),
                np.array([ballPosition[0], ballPosition[1]-4])
            ] 
        else:
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]-2]),
                np.array([ballPosition[0] -2, ballPosition[1]-2]),
                np.array([ballPosition[0], ballPosition[1]+0.2]),
                np.array([ballPosition[0], ballPosition[1]-4])
            ] 
    else:
        if (ballPosition[0] > 0):
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]+2]),
                np.array([ballPosition[0] -2, ballPosition[1]+2]),
                np.array([ballPosition[0], ballPosition[1] - 0.2]),
                np.array([ballPosition[0], ballPosition[1]+4])
            ] 
        else:
            formation = [
                np.array([-13,0]),
                np.array([ballPosition[0] +4, ballPosition[1]+2]),
                np.array([ballPosition[0] -2, ballPosition[1]+2]),
                np.array([ballPosition[0], ballPosition[1] - 0.2]),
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