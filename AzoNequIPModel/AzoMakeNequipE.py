import numpy as np
import matplotlib.pyplot as plt
import math
import torch
import nequip
from nequip.ase import nequip_calculator
from nequip.data import AtomicData, AtomicDataDict
from ase import Atoms
from ase.visualize import view

symbols = ['C', 'C', 'C', 'C', 'C', 'C', 'N', 'N', 'C', 'C', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H',
           'H', 'H', 'H']

NequIPmodelS0 = torch.jit.load("./deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("./deployed_modelS1.pth")
Azodata = np.load("./test/AzobenzeneS0-train.npz")
Energynpy = Azodata['E']
coordnpy = Azodata['R']

atype = torch.tensor([1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
NequIPES0 = []
NequIPES1 = []
mysample = Atoms(symbols=symbols, positions=coordnpy[0])

cutoff = 4.0

atom_coords = coordnpy[0]
print("*******************************")
EndPredict = 2000
for enu, coord in enumerate(coordnpy[0:EndPredict]):
    mysample.set_positions(coordnpy[enu])
    data = AtomicData.from_ase(atoms=mysample, r_max=4.0)
    data = AtomicData.to_AtomicDataDict(data)
    data['atom_types'] = atype
    outputS0_ase = NequIPmodelS0(data)
    NequIPES0.append(outputS0_ase['total_energy'].item())
    if (enu % 100 == 0):
        print(enu)
print("*******************************")
NequIPES0 = np.array(NequIPES0).flatten()
Energynpy = Energynpy.flatten()
print(NequIPES0 - Energynpy[0:EndPredict])
print(np.mean(np.abs(NequIPES0 - Energynpy[0:EndPredict])))
print(math.sqrt(np.var(NequIPES0 - Energynpy[0:EndPredict])))
# 0.055094866503123736
# 0.06281362985503307
np.savetxt("S0.predict", NequIPES0)
np.savetxt("S0.real", Energynpy)
