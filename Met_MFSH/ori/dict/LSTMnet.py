import numpy as np
import tensorflow as tf
import fssh_judge
import prop_elec
import copy
import math
from ase.build import molecule
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
from ase.collections import g2

soap_desc = SOAP(species=["C", "H", "N"], r_cut=4, n_max=2, l_max=1)
mysample = molecule("C2H3")

mysample.set_atomic_numbers((6, 7, 1, 1, 1))
mysample.set_initial_magnetic_moments((0, 0, 0, 0, 0))
mysample.set_masses((12.011, 14.01, 1.008, 1.008, 1.008))

output = soap_desc.create(mysample)
output = np.array(output)
########################################################
min_coor = np.load("./data_storage/min_coor.npy")
max_coor = np.load("./data_storage/max_coor.npy")
min_velo = np.load("./data_storage/min_velo.npy")
max_velo = np.load("./data_storage/max_velo.npy")
min_coor = np.reshape(min_coor, (1, 1, min_coor.shape[-1]))
max_coor = np.reshape(max_coor, (1, 1, max_coor.shape[-1]))
min_velo = np.reshape(min_coor, (1, 1, min_velo.shape[-1]))
max_velo = np.reshape(max_coor, (1, 1, max_velo.shape[-1]))


def build_lstm_input(natom, nstate, coord, veloc, pop, epot, grad, lstm_istep, dlevel, current_now, lstminput, lstm_input_coordesc, lstm_input_velodesc):

    if (pop[0][0].real >= 0.5):
        lstminput[0][0] = 0.01 / (1.01 - pop[0][0].real) - 0.01 / 0.51
    else:
        lstminput[0][0] = 0.01 / 0.51 - 0.01 / (0.01 + pop[0][0].real)
    if (pop[1][1].real >= 0.5):
        lstminput[0][3] = 0.01 / (1.01 - pop[1][1].real) - 0.01 / 0.51
    else:
        lstminput[0][3] = 0.01 / 0.51 - 0.01 / (0.01 + pop[1][1].real)

    if (pop[0][1].imag >= 0.0):
        lstminput[0][2] = 1 / (1.01 - pop[0][1].imag) - 1 / 1.01
    else:
        lstminput[0][2] = 1 / 1.01 - 1 / (1.01 + pop[0][1].imag)
    if (pop[0][1].real >= 0.0):
        lstminput[0][1] = 1 / (1.01 - pop[0][1].real) - 1 / 1.01
    else:
        lstminput[0][1] = 1 / 1.01 - 1 / (1.01 + pop[0][1].real)

    if ( current_now==1 ):
        lstminput[0][4] = 1
    else:
        lstminput[0][4] = -1
    deltapoe = 627.5 * np.float64(epot[1] - epot[0])
    lstminput[0][5] = math.log10(deltapoe) - 1
    lstminput[0][6] = np.float64(2.5 / (deltapoe + 1) - 1)

    blankmatrix_coor = []
    blankmatrix_velo = []
    coordnpy = coord*0.52917720859
    mysample.set_positions(coordnpy)
    soap = soap_desc.create(mysample)
    blankmatrix_coor.append(soap)
    mysample.set_positions(veloc)
    soap = soap_desc.create(mysample)
    blankmatrix_velo.append(soap)

    blankmatrix_coor = np.array(blankmatrix_coor)
    blankmatrix_velo = np.array(blankmatrix_velo)

    blankmatrix_coor = (blankmatrix_coor - min_coor) / (max_coor - min_coor)
    blankmatrix_velo = (blankmatrix_velo - min_velo) / (max_velo - min_velo)
    np.copyto(lstm_input_coordesc[0],blankmatrix_coor )
    np.copyto(lstm_input_velodesc[0],blankmatrix_velo )


def LSTM_workout(natom, nstate, mass, den, energy, energy_n, vel, vel_n, force,
                 force_n, current, mat_Input, coor_desc, velo_desc):
    prob = np.zeros((int(nstate)), dtype=np.float64)
    mat_Input = np.reshape( mat_Input,(1,mat_Input.shape[0],mat_Input.shape[1]) )
    coor_desc = np.reshape( coor_desc,(1,coor_desc.shape[0],coor_desc.shape[1],coor_desc.shape[2]) )
    velo_desc = np.reshape( velo_desc,(1,velo_desc.shape[0],velo_desc.shape[1],velo_desc.shape[2]) )
    y = model.predict(batch_size=1, x={"describe": coor_desc, "rho_and_Epot": mat_Input,
                         "velocity_and_mass": velo_desc, }, verbose=0)
    y = np.array(y['priority'])

    den_next = copy.deepcopy(den)
    if (y[0][0] > 0.0):
        temp0 = 1.01 - 0.01 / (0.01 / 0.51 + y[0][0])
    else:
        temp0 = 0.01 / (0.01 / 0.51 - y[0][0]) - 0.01
    if (y[0][3] > 0.0):
        temp3 = 1.01 - 0.01 / (0.01 / 0.51 + y[0][3])
    else:
        temp3 = 0.01 / (0.01 / 0.51 - y[0][3]) - 0.01

    if (y[0][1] > 0.0):
        temp1 = 1.01 - 1.01 / (1.01*y[0][1] + 1)
    else:
        temp1 = 1.01 / (1- 1.01*y[0][1] ) - 1.01
    if (y[0][2] > 0.0):
        temp2 = 1.01 - 1.01 / (1.01*y[0][2] + 1)
    else:
        temp2 = 1.01 / (1- 1.01*y[0][2] ) - 1.01
    if(temp0<0):
        temp0=0
    if(temp0>1):
        temp0=1
    if(temp3<0):
        temp3=0
    if(temp3>1):
        temp3=1
    sum03 = temp0+temp3
    temp0 /= sum03
    temp3 /= sum03
    mul12 = temp1*temp1 + temp2*temp2
    print("sum:",sum03,"  temp03:",temp0,temp3,"  mul:",mul12 )
    temp1 = temp1*math.sqrt(temp0*temp3/mul12)
    temp2 = temp2*math.sqrt(temp0*temp3/mul12)

    den_next[0][0] = temp0
    den_next[1][1] = temp3
    den_next[0][1] = temp1 + temp2*1.0j
    den_next[1][0] = temp1 - temp2*1.0j
 
    if (current == 0):
        prob[1] =  (  (den[0][0].real)-( den_next[0][0].real ) )/( den[0][0].real  )
        prob[0] = 1-prob[1]
    else:  #current==1
        prob[0] =  (  (den[1][1].real)-( den_next[1][1].real ) )/ (den[1][1].real  )
        prob[1] = 1-prob[0]
    current = fssh_judge.hopping_judge_lstm(natom, nstate, energy_n, mass, vel_n, force_n, current, prob)
    den[0][0] = den_next[0][0]
    den[0][1] = den_next[0][1]
    den[1][0] = den_next[1][0]
    den[1][1] = den_next[1][1]
    return current


tf.compat.v1.enable_eager_execution()  
model = tf.keras.models.load_model('./data_initialize/mymodel.h5')
