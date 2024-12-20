import deepmd
from deepmd.infer import DeepPot
import numpy as np
import matplotlib.pyplot as plt

coordnpy = np.load("AzobenzeneS0-train.npz")['R']
energynpy = np.load("AzobenzeneS0-train.npz")['E']
dp = DeepPot("graphS0.pb")

print("*******************************")
totale = []
for i in range(0, coordnpy.shape[0]):
    coord = (coordnpy[i]).flatten()
    cell = None
    atype = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
    e, f, v = dp.eval(coord, cell, atom_types=atype)
    totale.append(e)
print("*******************************")
totale = np.array(totale).flatten()
energynpy = np.array(energynpy).flatten()
print("*******************************")
diff = totale - energynpy
rmse = np.sqrt(np.mean(diff ** 2))
print("RMSE:", rmse)
print("*******************************")
plt.scatter(energynpy, totale)
np.savetxt('realE.txt', energynpy, delimiter='\n')
np.savetxt('predictE.txt', totale, delimiter='\n')
