import numpy as np
import re_unit
import os
import gc
import torch
from nequip.data import AtomicData
from ase import Atoms

symbols = ['C', 'C', 'C', 'C', 'C', 'C', 'N', 'N', 'C', 'C', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H',
           'H', 'H', 'H']
initset = [3.250494846707756, 1.376407011212128, -0.37338899924924446, 2.10872562350141, 1.265257788989035,
           -1.2105958683298457,
           1.2062917578801888, 0.22484166481750412, -0.981171745851119, 1.4592418025557732, -0.8026319331535507,
           -0.07349690915889495,
           2.512744447337931, -0.6634226290761788, 0.8226170406895478, 3.4014270875654073, 0.4323258462350529,
           0.654502119539159,
           0.5736598179708376, -1.9695497210894257, -0.034411324917788234, -0.5990944717744893, -2.010285369826137,
           -0.005471898712933237,
           -1.5043666111030596, -0.8627043626777384, 0.13540846231989678, -1.241887164427497, 0.16936103822403764,
           1.0742459574222065,
           -2.1396164753302247, 1.2157144883385178, 1.1938555748914748, -3.1736377469445096, 1.4060918946420875,
           0.2820185213262275,
           -3.3709478985622456, 0.43929245359877817, -0.7115705211790413, -2.4962337321396086, -0.6441347601380659,
           -0.7821847427874941,
           -0.3401828489644991, 0.036138437614921526, 1.7398860189214131, -2.6653659700140935, -1.4252129087146512,
           -1.408482976566019,
           -1.938136253849694, 1.9752073451271561, 2.025612003394939, -4.288693977673343, 0.42116892268854356,
           -1.472684745183278,
           -3.8095844793455123, 2.2439356073257892, 0.32620462771548253, 0.3126143939038194, -0.044384034540475466,
           -1.6891691619760492,
           2.7658404390875644, -1.4443895234364914, 1.6294224780659747, 1.8944932049869125, 2.2294903448562713,
           -1.930006689610604,
           4.245654286079921, 0.40903249742124304, 1.3538531346291969, 3.9312962691500686, 2.209858738278963,
           -0.3621677171706617]
initset = np.array(initset).reshape(24, 3)
mysample = Atoms(symbols=symbols, positions=initset)

NequIPmodelS0 = torch.jit.load("./model_nequip/deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("./model_nequip/deployed_modelS1.pth")
atom_types = torch.tensor([1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

def nequip(nat, nstat,  epot, grad, epotd,  coord, do_ml, lstm_on, nequip_on ):
    coordnpy = np.copy(coord)*re_unit.au2ang
    mysample.set_positions(coordnpy)
    data = AtomicData.from_ase(atoms=mysample, r_max=4.0)
    data = AtomicData.to_AtomicDataDict(data)
    data['atom_types'] = atom_types
    outputS0_ase = NequIPmodelS0(data)
    outputS1_ase = NequIPmodelS1(data)

    epot[0]=( outputS0_ase['total_energy'].item()/re_unit.au2eV)
    epot[1]=( outputS1_ase['total_energy'].item()/re_unit.au2eV)
    forces0 = outputS0_ase['forces'].numpy()  # 转换为 NumPy 数组  
    forces1 = outputS1_ase['forces'].numpy()  # 转换为 NumPy 数组  
    # 使用 np.stack 在新的第一个轴上堆叠这两个数组  
    NNforce = np.stack((forces0, forces1), axis=0)*re_unit.au2ang/re_unit.au2eV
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
            if(nequip_on == 3):
                print( "NequIP bind LSTM ! No Molcas calculate ! " )
            else:
                print( "LSTM working and no NAC is needed!" )
        else:
            print( "LSTM still collecting data..." )
    else:
        print( "Molcas calculating" )
