import math
import time
from numpy import random
import numpy as np
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
from ase.collections import g2
import gc
import os
from ase import Atoms
import deepmd
from deepmd.infer import DeepPot
import torch
from nequip.data import AtomicData
from ase import Atoms

NequIPmodelS0 = torch.jit.load("./model_nequip/deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("./model_nequip/deployed_modelS1.pth")


folder_path = './data_storage'
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

folder_path = './data_test'
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

soap_or_mbtr = 1  # 1 or 2

mbtr_desc = MBTR(species=["C", "H", "N"], geometry={"function": "distance"},
                 grid={"min": 0.1, "max": 2, "sigma": 0.1, "n": 10})
soap_desc = SOAP(species=["C", "H", "N"], r_cut=4, n_max=2, l_max=1)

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
symbols = ['C', 'C', 'C', 'C', 'C', 'C', 'N', 'N', 'C', 'C', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H',
           'H', 'H', 'H']
mysample = Atoms(symbols=symbols, positions=initset)

print(mysample.positions)
print(mysample.get_atomic_numbers())

output = soap_desc.create(mysample)
output = np.array(output)
print(output.shape)


def find_text_in_file(filename, search_text):
    try:
        with open(filename, 'r') as file:
            for row_num, line in enumerate(file, 1):
                if search_text in line:
                    return row_num - 2
        return None
    except FileNotFoundError:
        print(f"文件'{filename}'未找到。")
        return None


def loaddata(dataline, atomID):
    temp_list = []
    temp_list.append(float(dataline[1]))
    temp_list.append(float(dataline[2]))
    temp_list.append(float(dataline[3]))
    if (atomID == "H"):
        pass
    if (atomID == "C"):
        pass
    if (atomID == "N"):
        pass
    return temp_list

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


def readdata(rawdata, itime):
    ii = 0
    Hii = 0
    Cii = 0
    Nii = 0
    epo = 0
    temp_list = []
    for i in range(rowtick, len(rawdata)):  # 对数据行进行下列操作
        dataline = rawdata[i].split()  # 预分割，只留下现在要操作的行
        if (len(dataline) > 4):
            if (dataline[2] == "MFSH"):  # 标记信息确认
                itime += 1
                all_data_x.append([])
                all_data_y.append([])
                all_data_coor.append([])

            if (dataline[0] == ">den(" and dataline[1] == "1," and dataline[2] == "1)" and len(all_data_y[itime]) <= 3):
                all_data_y[itime].append(np.float64(dataline[3]))
                all_data_x[itime].append(np.float64(dataline[3]))
            if (dataline[0] == ">den(" and dataline[1] == "1," and dataline[2] == "2)" and len(all_data_y[itime]) <= 3):
                all_data_y[itime].append(np.float64(dataline[3]))
                all_data_x[itime].append(np.float64(dataline[3]))
                all_data_y[itime].append(np.float64(dataline[4]))
                all_data_x[itime].append(np.float64(dataline[4]))
            if (dataline[0] == ">den(" and dataline[1] == "2," and dataline[2] == "2)" and len(all_data_y[itime]) <= 3):
                all_data_y[itime].append(np.float64(dataline[3]))
                all_data_x[itime].append(np.float64(dataline[3]))

        if (len(dataline) == 2):
            if (dataline[0] == "@molecular" and dataline[1] == "velocity@"):
                Hii -= 10
                Cii -= 12
                Nii -= 2

        if (len(dataline) > 3):
            if (dataline[0] == "potential"):
                ii += 1
            if (ii == 2):
                lowpoe = np.float64(dataline[3])
            if (ii == 3):
                highpoe = np.float64(dataline[3])

                deltapoe = 627.5 * np.float64(highpoe - lowpoe)
                # 可能单纯势能差反而是干扰，需要警惕
                all_data_x[itime].append(math.log10(deltapoe) - 1)
                all_data_x[itime].append(np.float64(2.5 / (deltapoe + 1) - 1))
                ii = 0

            if (dataline[0] == "H"):
                Hii += 1
            if (dataline[0] == "H" and Hii > 0):
                all_data_coor[itime].append(loaddata(dataline, "H"))
                if (Hii == 10):
                    Hii = 0

            if (dataline[0] == "C"):
                Cii += 1
            if (dataline[0] == "C" and Cii > 0):
                all_data_coor[itime].append(loaddata(dataline, "C"))
                if (Cii == 12):
                    Cii = 0

            if (dataline[0] == "N"):
                Nii += 1
            if (dataline[0] == "N" and Nii > 0):
                all_data_coor[itime].append(loaddata(dataline, "N"))
                if (Nii == 2):
                    Nii = 0

        if (len(dataline) == 3):
            if (dataline[0] == "@current" and dataline[2] == "1" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(-1))
            if (dataline[0] == "@current" and dataline[2] == "2" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(1))

    del rawdata  # 释放空间
    return -1


def readvelo(rawdata):
    itick = -1
    velo = 0
    for i in range(25, len(rawdata)):  # 对数据行进行下列操作
        dataline = rawdata[i].split()  # 预分割，只留下现在要操作的行
        if (velo != 0):
            all_data_velo[itick].append(np.float64(dataline[1]))
            all_data_velo[itick].append(np.float64(dataline[2]))
            all_data_velo[itick].append(np.float64(dataline[3]))
            velo += 1
            if (velo == 25):
                velo = 0

        if (dataline[0] == "@molecular" and dataline[1] == "velocity@" ):
            velo = 1
            itick += 1
            all_data_velo.append([])


all_data_x = []
all_data_y = []
all_data_coor = []
all_data_velo = []

itime = -1

input_length = 32
predict_length = 1
dis_sample = 2
open_spilt = 0  # 1 mean on
soap_or_mbtr = 1  # 1 or 2

for i in [78]:
    num = str(i)

    filepath = "../Azobenzene_MFSH/out/" + num + ".txt"
    # filepath = "./FSSH815/" + num + ".txt"
    search_text = "this is MFSH MD. run step:   1"
    rowtick = find_text_in_file(filepath, search_text)

    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    filepath = "../Azobenzene_MFSH/out/"+ num + "velo.txt"
    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    readvelo(rawdata)

    dataset_x_fin = np.array(all_data_x)  # 改为numpy形式
    dataset_coor_fin = np.array(all_data_coor)  # 改为numpy形式
    dataset_velo_fin = np.array(all_data_velo)  # 改为numpy形式
    dataset_velo_fin = dataset_velo_fin.reshape(dataset_velo_fin.shape[0],24,3)
    dataset_y_fin = np.array(all_data_y)


print(dataset_x_fin.shape)
print(dataset_y_fin.shape)
print(dataset_coor_fin.shape)
print("origin process fin")

dataset_coor_fin = dataset_coor_fin*0.52917720859

blankmatrix_coor = []
blankmatrix_velo = []

if (soap_or_mbtr == 1):
    for i in range(0, dataset_x_fin.shape[0]):
        mysample.set_positions(dataset_coor_fin[i])
        soap = soap_desc.create(mysample)
        blankmatrix_coor.append(soap)
        mysample.set_positions(dataset_velo_fin[i])
        soap = soap_desc.create(mysample)
        blankmatrix_velo.append(soap)
if (soap_or_mbtr == 2):
    for i in range(0, dataset_x_fin.shape[0]):
        mysample.set_positions(dataset_coor_fin[i])
        mbtr = mbtr_desc.create(mysample)
        blankmatrix_coor.append(mbtr)
        mysample.set_positions(dataset_velo_fin[i])
        mbtr = mbtr_desc.create(mysample)
        blankmatrix_velo.append(mbtr)

blankmatrix_coor = np.array(blankmatrix_coor)
blankmatrix_velo = np.array(blankmatrix_velo)
min_coor = np.load("./data_storage/min_coor.npy")
max_coor = np.load("./data_storage/max_coor.npy")
min_velo = np.load("./data_storage/min_velo.npy")
max_velo = np.load("./data_storage/max_velo.npy")
min_coor = np.reshape(min_coor, (1, 1, min_coor.shape[-1]))
max_coor = np.reshape(max_coor, (1, 1, max_coor.shape[-1]))
min_velo = np.reshape(min_coor, (1, 1, min_velo.shape[-1]))
max_velo = np.reshape(max_coor, (1, 1, max_velo.shape[-1]))
blankmatrix_coor = (blankmatrix_coor - min_coor) / (max_coor - min_coor)
blankmatrix_velo = (blankmatrix_velo - min_velo) / (max_velo - min_velo)
print(blankmatrix_coor.shape)
print(blankmatrix_velo.shape)
print(min_coor.shape)
print(min_velo.shape)
print(dataset_y_fin.shape)
print(dataset_x_fin.shape)


#########################
#########################修改能量为预测能量
'''
dp1=DeepPot("./deepmd_model/graphS0.pb")
dp2=DeepPot("./deepmd_model/graphS1.pb")
atype = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]   
for i in range(dataset_x_fin.shape[0]):  
    coordnpy = dataset_coor_fin[i,  :, :].flatten()  
    #coordnpy = coordnpy*0.52917720859
    e0, f0, v0 = dp1.eval(coordnpy, cells=None, atom_types=atype)  
    e1, f1, v1 = dp2.eval(coordnpy, cells=None, atom_types=atype)  
  
    # 计算能量差并转换为 kcal/mol  
    deltaE = abs(e1[0][0] - e0[0][0]) * 23.060298 
    
    if(deltaE>0):
        dataset_x_fin[i][5] = math.log10(deltaE) - 1  
        dataset_x_fin[i][6] = np.float64(2.5 / (deltaE + 1) - 1)
    else:
        pass
    
gc.collect()
'''
########################################
########################################
atom_types = torch.tensor([1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  
NequIPmodelS0 = torch.jit.load("./model_nequip/deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("./model_nequip/deployed_modelS1.pth")
for i in range(dataset_x_fin.shape[0]):  
    coordnpy = dataset_coor_fin[i] 
    mysample.set_positions(coordnpy)
    data = AtomicData.from_ase(atoms=mysample, r_max=4.0)
    data = AtomicData.to_AtomicDataDict(data)
    data['atom_types'] = atom_types
    outputS0_ase = NequIPmodelS0(data)
    outputS1_ase = NequIPmodelS1(data)
    e0=( outputS0_ase['total_energy'].item())
    e1=( outputS1_ase['total_energy'].item())
    deltaE = abs(e1 - e0) * 23.060298 
    if(deltaE>0):
        dataset_x_fin[i][5] = math.log10(deltaE) - 1  
        dataset_x_fin[i][6] = np.float64(2.5 / (deltaE + 1) - 1)
    else:
        pass
#########################
#########################

for i in range(0, dataset_x_fin.shape[0]):
    dataset_x_fin[i][0]= rho00trans(dataset_x_fin[i][0])
    dataset_x_fin[i][3] = rho00trans(dataset_x_fin[i][3])
    dataset_x_fin[i][1]= Re01trans(dataset_x_fin[i][1])
    dataset_x_fin[i][2] = Re01trans(dataset_x_fin[i][2])
    dataset_y_fin[i][0] = rho00trans(dataset_y_fin[i][0])
    dataset_y_fin[i][3] = rho00trans(dataset_y_fin[i][3])
    dataset_y_fin[i][1] = Re01trans(dataset_y_fin[i][1])
    dataset_y_fin[i][2] = Re01trans(dataset_y_fin[i][2])


np.save("./data_test/data_rho.npy", dataset_x_fin)
np.save("./data_test/data_y.npy", dataset_y_fin)
np.save("./data_test/data_describe.npy", blankmatrix_coor)
np.save("./data_test/data_velo.npy", blankmatrix_velo)
map_shape = [dataset_x_fin.shape[1]]
map_shape = np.array(map_shape)
