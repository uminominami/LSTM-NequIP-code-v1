import numpy as np
import tensorflow as tf
import fssh_judge
import prop_elec
import copy
import math
from ase.build import molecule
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
from ase.collections import g2
from scipy.optimize import fsolve

soap_desc = SOAP(species=["C", "H", "N"], r_cut=4, n_max=2, l_max=1)
mysample = molecule("C2H3")

mysample.set_atomic_numbers((6, 7, 1, 1, 1))
mysample.set_initial_magnetic_moments((0, 0, 0, 0, 0))
mysample.set_masses((12.011, 14.01, 1.008, 1.008, 1.008))

output = soap_desc.create(mysample)
output = np.array(output)
########################################################
min_coor = np.load("./model_LSTM/data_storage/min_coor.npy")
max_coor = np.load("./model_LSTM/data_storage/max_coor.npy")
min_velo = np.load("./model_LSTM/data_storage/min_velo.npy")
max_velo = np.load("./model_LSTM/data_storage/max_velo.npy")
min_coor = np.reshape(min_coor, (1, 1, min_coor.shape[-1]))
max_coor = np.reshape(max_coor, (1, 1, max_coor.shape[-1]))
min_velo = np.reshape(min_coor, (1, 1, min_velo.shape[-1]))
max_velo = np.reshape(max_coor, (1, 1, max_velo.shape[-1]))


poly_five = 19375 / 576
poly_third = 925 / 144
const = 0.0
initial_guess = 0.5

def rho00trans(x):
    if (x >= 0.9):
        y = 0.05 / (1.05 - x)
    else:
        if (x <= 0.1):
            y = -0.05 / (0.05 + x)
        else:
            z = x - 0.5
            y = poly_five * (z ** 5) - poly_third * (z ** 3) + z
    return y


def quintic_equation(x, const):
    return poly_five * (x ** 5) - poly_third * (x ** 3) + x - const


def rho00trans_inver(x):
    global poly_five, poly_third  # 声明全局变量，以防在函数内部被修改
    if (x >= 1 / 3):
        y = 1.05 - 0.05/x
    else:
        if (x <= -1 / 3):
            y = -0.05 - 0.05/x
        else:
            local_const = x
            wrapped_quintic = lambda z: quintic_equation(z, local_const)
            y = fsolve(wrapped_quintic, 0.0)[0] + 0.5
    return y

def Re01trans_inver(x):
    return x

def Re01trans(x):
    return x


def rho00overflow(x):
    if (x >= 1):
        return 1
    else:
        if (x <= 0):
            return 0
        else:
            return x


def Re01overflow(x):
    if (x >= 1):
        return 1
    else:
        if (x <= -1):
            return -1
        else:
            return x

def build_lstm_input(natom, nstate, coord, veloc, pop, epot, grad, lstm_istep, dlevel, current_now, lstminput, lstm_input_coordesc, lstm_input_velodesc):
    lstminput[0][0] = rho00trans( pop[0][0].real )
    lstminput[0][3] = rho00trans( pop[1][1].real )
    lstminput[0][2] = Re01trans( pop[0][1].imag )
    lstminput[0][1] = Re01trans( pop[0][1].real )

    if ( current_now==1 ):
        lstminput[0][4] = 1
    else:
        lstminput[0][4] = -1
    deltapoe = 627.5 * np.float64(  abs(epot[1] - epot[0])  )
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

    temp0 = rho00trans_inver( y[0][0] )
    temp3 = rho00trans_inver( y[0][3] )
    temp1 = Re01trans_inver( y[0][1] )
    temp2 = Re01trans_inver( y[0][2] )

    temp0 = rho00overflow(temp0)
    temp3 = rho00overflow(temp3)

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
        if( den[0][0].real==0 ):
            prob[1] = 1.0
            print("Probobility Error. Reshape to norm")
        prob[0] = 1-prob[1]
    else:  #current==1
        prob[0] =  (  (den[1][1].real)-( den_next[1][1].real ) )/ (den[1][1].real  )
        if( den[1][1].real==0 ):
            prob[0] = 1.0
            print("Probobility Error. Reshape to norm")
        prob[1] = 1-prob[0]
    current = fssh_judge.hopping_judge_lstm(natom, nstate, energy_n, mass, vel_n, force_n, current, prob)
    den[0][0] = den_next[0][0]
    den[0][1] = den_next[0][1]
    den[1][0] = den_next[1][0]
    den[1][1] = den_next[1][1]
    return current
    
tf.compat.v1.enable_eager_execution()  
tf.config.experimental_run_functions_eagerly(True)
model = tf.keras.models.load_model('./model_LSTM/mymodel.h5')
