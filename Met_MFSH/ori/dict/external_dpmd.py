import numpy as np
import re_unit
import os
import deepmd
from deepmd.infer import DeepPot
import gc

dp1=DeepPot("./data_initialize/graphS0.pb")
dp2=DeepPot("./data_initialize/graphS1.pb")

def dpmd(nat, nstat,  epot, grad, epotd,  coord, do_ml, lstm_on, dpmd_on ):

    coordnpy = np.copy(coord)*re_unit.au2ang
    coordnpy = coordnpy.flatten()

    cell = np.diag(10 * np.ones(3)).reshape([1, -1])
    atype = [0, 1, 2, 2, 2]
    e0, f0, v0 = dp1.eval(coordnpy, cell, atom_types=atype)
    e1, f1, v1 = dp2.eval(coordnpy, cell, atom_types=atype)

    epot[0]=(e0[0][0]/27.2114)
    epot[1]=(e1[0][0]/27.2114)
    NNforce=np.concatenate((f0, f1), axis=0)*0.5291772083/27.2114
    grad[:]=-NNforce

    for i in range(0, nstat):
        for j in range(0, nstat):
            epotd[i][j] = np.float64(epot[i] - epot[j])
    gc.collect()

    #########################################################################

    for i in range(0, nstat):
        print("@Molecular Gradient@ State ",i)
        for j in range(0, nat):
            for k in range(0, 3):
                print( "{:.8e}".format(grad[i][j][k]) ,end="  " )
            print("")
    if (do_ml == 2 ):
        if ( lstm_on == 1):
            if(dpmd_on == 2):
                print( "DeepMD bind LSTM ! No Molcas calculate ! " )
            else:
                print( "LSTM working and no NAC is needed!" )
        else:
            print( "LSTM still collecting data..." )
    else:
        print( "Molcas calculating" )
