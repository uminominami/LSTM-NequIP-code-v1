import numpy as np
import os.path
import sys
print("Python版本")
print(sys.version_info)


def exe_mndo(nat, nstat, atom_sym, epot, epotd, coord, grad):
    f11 = open("./data_initialize/geom", "r")
    atmindex = []
    lines = f11.readlines()
    for i in range(0, nat):
        atmindex.append(int(float(lines[i].split()[1])))
    f11.close()

    f12 = open("label", "w")
    for i in range(0, nat):
        f12.write(" ")
        f12.write(str(atmindex[i]))
        f12.write("\n")
    f12.close()

    f100 = open("geom.xyz", "w")
    f100.write("          ")
    f100.write(str(nat))
    f100.write("\n")
    f100.write(" ")
    f100.write("MNDO ANGSTROM")
    f100.write("\n")

    for i in range(0, nat):
        f100.write("   ")
        f100.write(atom_sym[i].decode('utf-8'))
        f100.write("   ")
        f100.write(str(format(coord[i][0], ".8f")))
        f100.write("   ")
        f100.write(str(format(coord[i][1], ".8f")))
        f100.write("   ")
        f100.write(str(format(coord[i][2], ".8f")))
        f100.write("\n")
    f100.close()

    nat_text = str(nat).zfill(3)
    nstat_text = str(nstat)

    os.system("chmod +x MNDO_EXTERNAL.sh")
    command = f"export NATOM={nat_text}; export NSTATES={nstat_text}; ./MNDO_EXTERNAL.sh"

    os.system(command)

    f11 = open("FORCE_ELE.DAT", "r")
    rawdata = f11.readlines()
    for i in range(0, nstat):
        for j in range(0, nat):
            dataline = rawdata[i * nat + j].split()
            for k in range(0, 3):
                grad[i, j, k] = np.float64(dataline[k])
    f11.close()

    f12 = open("POTENTIAL.DAT", "r")
    rawdata = f12.readlines()
    for i in range(0, nstat):
        dataline = rawdata[i].split()
        epot[i] = np.float64(dataline[0])
    f12.close()
    for i in range(0, nstat):
        for j in range(0, nstat):
            epotd[i][j] = np.float64(epot[i] - epot[j])

    grad *= (0.52917720859 / 627.5030)
    grad *= -27.211387857 / 0.5291772083


atom = np.chararray(int(24))
f2 = open("./data_initialize/geom")
rawdata = f2.readlines()
f2.close()
for i in range(0, len(rawdata)):
    dataline = rawdata[i].split()
    atom[i] = str(dataline[0])

dataset_coor_fin = np.load("./coord.npy")
dataset_for_fin = np.zeros([dataset_coor_fin.shape[0],24,3])
dataset_x_fin = np.zeros([dataset_coor_fin.shape[0],1])

g_i = np.zeros((int(2), int(24), 3), dtype=np.float64)
epot = np.zeros((int(2)), dtype=np.float64)
epotd = np.zeros((int(2), int(2)), dtype=np.float64)

for enu, coor in enumerate(dataset_coor_fin):  
    exe_mndo(24, 2, atom, epot, epotd, coor, g_i)
    dataset_x_fin[enu] = epot[1]
    dataset_for_fin[enu] = g_i[1]

print("coor shape",dataset_coor_fin.shape) 
print("force shape",dataset_for_fin.shape) 
print("ener shape",dataset_x_fin.shape) 
atype = [6, 6, 6, 6, 6, 6, 7, 7, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]   
np.savez(  
    './AzobenzeneS1-train.npz',  
    z=atype,  
    E=dataset_x_fin,  
    F=dataset_for_fin,  
    R=dataset_coor_fin  
)