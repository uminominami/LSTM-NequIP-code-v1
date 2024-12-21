import numpy as np
import matplotlib.pyplot as plt
import math
import ase.calculators.calculator
from ase.build import molecule
import torch
import nequip
from nequip.ase import nequip_calculator
from nequip.data import AtomicData, AtomicDataDict

num_atoms = 5
mysample = molecule("C2H3")
mysample.set_atomic_numbers((6, 7, 1, 1, 1))
mysample.set_initial_magnetic_moments((0, 0, 0, 0, 0))
mysample.set_masses((12.011, 14.01, 1.008, 1.008, 1.008))
NequIPmodelS0 = torch.jit.load("deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("deployed_modelS1.pth")
Azodata = np.load("./testData/MetS1-test.npz")
Energynpy = Azodata['E']
coordnpy = Azodata['R']
coordnpy = coordnpy.reshape(coordnpy.shape[0], 5, 3)

mysample.set_positions(coordnpy[0])

atype = torch.tensor([1, 2, 0, 0, 0])
NequIPES0 = []
NequIPES1 = []
data = AtomicData.from_ase(atoms=mysample, r_max=4.0)
data = AtomicData.to_AtomicDataDict(data)
data['atom_types'] = torch.tensor([1, 2, 0, 0, 0])
print("*******************************")
for enu, coord in enumerate(coordnpy):
    data['pos'] = torch.tensor(coord)
    outputS1_ase = NequIPmodelS1(data)
    NequIPES1.append(outputS1_ase['total_energy'].item())
    if (enu % 100 == 0):
        print(enu)
print("*******************************")
NequIPES1 = np.array(NequIPES1).flatten()
np.savetxt("S1.predict", NequIPES1)
np.savetxt("S1.real", Energynpy)
