import numpy as np
import re_unit
import os
import gc
from ase.build import molecule
import torch
from nequip.data import AtomicData

mysample = molecule("C2H3")
mysample.set_atomic_numbers((6, 7, 1, 1, 1))
mysample.set_initial_magnetic_moments((0, 0, 0, 0, 0))
mysample.set_masses((12.011, 14.01, 1.008, 1.008, 1.008))
NequIPmodelS0 = torch.jit.load("./model_nequip/deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("./model_nequip/deployed_modelS1.pth")
data = AtomicData.from_ase(atoms=mysample, r_max=4.0)
data = AtomicData.to_AtomicDataDict(data)
data['atom_types'] = torch.tensor([1, 2, 0, 0, 0])
def nequip(nat, nstat,  epot, grad, epotd,  coord, do_ml, lstm_on, nequip_on ):
    coordnpy = np.copy(coord)*re_unit.au2ang
    mysample.set_positions(coordnpy)
    data = AtomicData.from_ase(atoms=mysample, r_max=4.0)
    data = AtomicData.to_AtomicDataDict(data)
    data['atom_types'] = torch.tensor([1, 2, 0, 0, 0])
    outputS0_ase = NequIPmodelS0(data)
    outputS1_ase = NequIPmodelS1(data)

    epot[0]=( outputS0_ase['total_energy'].item()/27.2114)
    epot[1]=( outputS1_ase['total_energy'].item()/27.2114)
    forces0 = outputS0_ase['forces'].numpy()  # 转换为 NumPy 数组  
    forces1 = outputS1_ase['forces'].numpy()  # 转换为 NumPy 数组  
    # 使用 np.stack 在新的第一个轴上堆叠这两个数组  
    NNforce = np.stack((forces0, forces1), axis=0)*0.5291772083/27.2114 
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
