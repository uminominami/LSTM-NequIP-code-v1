import random
import numpy as np
import cal_math
import re_unit
import revel


def hopping_judge(natom, nstate, energy, mass, vel, dcoup, force, current, prob):
    do_revelocity = 1
    for i in range(0, nstate):
        if (prob[i] < 0.0):
            prob[i] = 0.0
        if (prob[i] > 1.0):
            prob[i] = 1.0
    norm = np.sum(prob)
    if (norm < 1.0):
        prob[current] = 1.0 - norm
    else:
        for i in range(0, nstate):
            prob[i] /= norm
    rnd = random.random()
    cumprob = 0.0
    for i in range(0, nstate):
        targetstate = i
        cumprob += prob[i]
        if (rnd < cumprob):
            break
    print("@random number: ", "{:.8f}".format(rnd))
    print("@probabilities:")
    for i in range(0, nstate):
        if (i == targetstate):
            print(i+1, "   ", "{:.8f}".format(prob[i]), "<<<")
        else:
            print(i+1, "   ", "{:.8f}".format(prob[i]))
    hop = False
    if (targetstate != current):
        hop = True
        print("@energy gap (kcal/mol)", "{:.8f}".format( (energy[current] - energy[targetstate]) * re_unit.au2kcal))
    else:
        print("not enough probability --- hopping rejected.")
        hop = False
        
    if (hop):
        if (abs(energy[current] - energy[targetstate]) * re_unit.au2kcal < 10.0):
            pass
        else:
            hop = False
            print("too large energy gap --- hopping rejected.")

    if (hop):
        Ekin = cal_math.kine(natom, vel, mass)
        if (energy[current] + Ekin > energy[targetstate]):
            pass
        else:
            if (do_revelocity != 2):
                hop = False
                print("not enough total energy --- hopping rejected .")

    if (hop and do_revelocity == 1):
        revel.fssh_revel(natom, vel, energy[current], energy[targetstate], Ekin)

    if (hop):
        print("--- hopping identified.")
        print(" @hopping", current, " -> ", targetstate)
        print(" @potential change (kcal/mol)", (energy[current] - energy[targetstate]) * 627.5095)
        current = targetstate
    return current


def hopping_judge_lstm(natom, nstate, energy, mass, vel, force, current, prob):
    # do not need NACV
    do_revelocity = 1
    for i in range(0, nstate):
        if (prob[i] < 0):
            prob[i] = 0.0
        if (prob[i] > 1.0):
            prob[i] = 1.0
    norm = np.sum(prob)
    if (norm < 1.0):
        prob[current] = 1.0 - norm
    else:
        for i in range(0, nstate):
            prob[i] /= norm
    rnd = random.random()
    cumprob = 0.0
    for i in range(0, nstate):
        targetstate = i
        cumprob += prob[i]
        if (rnd < cumprob):
            break
    print("@random number: ", "{:.8f}".format(rnd))
    print("@probabilities:")
    for i in range(0, nstate):
        if (i == targetstate):
            print(i, "   ", "{:.8f}".format(prob[i]), "<<<")
        else:
            print(i, "   ", "{:.8f}".format(prob[i]))
    hop = False
    if (targetstate != current):
        hop = True
        print("@energy gap (kcal/mol)", "{:.8f}".format( (energy[current] - energy[targetstate]) * re_unit.au2kcal))
    else:
        print("not enough probability --- hopping rejected.")
        hop = False

    if (hop):
        if (abs( (energy[current] - energy[targetstate]) * re_unit.au2kcal) < 10.0):
            pass
        else:
            hop = False
            print("too large energy gap --- hopping rejected.")

    if (hop):
        Ekin = cal_math.kine(natom, vel, mass)
        if (energy[current] + Ekin > energy[targetstate]):
            pass
        else:
            if (do_revelocity != 2):
                hop = False
                print("not enough total energy --- hopping rejected .")

    if (hop and do_revelocity == 1):
        revel.fssh_revel(natom, vel, energy[current], energy[targetstate], Ekin)

    if (hop):
        print("--- hopping identified.")
        print(" @hopping", current, " -> ", targetstate)
        print(" @potential change (kcal/mol)", (energy[current] - energy[targetstate]) * 627.5095)
        current = targetstate
    return current
