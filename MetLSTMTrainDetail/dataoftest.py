import math
import time
import numpy
from numpy import random
import numpy as np
from ase.build import molecule
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
from ase.collections import g2
import deepmd
from deepmd.infer import DeepPot
import gc  
import os  
import torch
from nequip.data import AtomicData

folder_path = './data_test'  

if not os.path.exists(folder_path):  
    os.makedirs(folder_path)  


soap_or_mbtr = 1  # 1 or 2

mbtr_desc = MBTR(species=["C", "H", "N"], geometry={"function": "distance"},
                 grid={"min": 0.1, "max": 2, "sigma": 0.1, "n": 10})
soap_desc = SOAP(species=["C", "H", "N"], r_cut=4, n_max=2, l_max=1)
mysample = molecule("C2H3")
print(mysample.positions)
print(mysample.get_atomic_numbers())

mysample.set_atomic_numbers((6, 7, 1, 1, 1))
mysample.set_initial_magnetic_moments((0, 0, 0, 0, 0))
mysample.set_masses((12.011, 14.01, 1.008, 1.008, 1.008))

output = soap_desc.create(mysample)
output = np.array(output)
print(output.shape)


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


def centroid(all_data_coor, length):
    coor_sum_x = 0
    coor_sum_y = 0
    coor_sum_z = 0
    for i in range(0, length):
        for j in range(0, 5):
            coor_sum_x += all_data_coor[i][j][0] * all_data_coor[i][j][3]
            coor_sum_y += all_data_coor[i][j][1] * all_data_coor[i][j][3]
            coor_sum_z += all_data_coor[i][j][2] * all_data_coor[i][j][3]
        coor_sum_x /= float(29.044)
        coor_sum_y /= float(29.044)
        coor_sum_z /= float(29.044)
        for j in range(0, 5):
            all_data_coor[i][j][0] -= coor_sum_x
            all_data_coor[i][j][1] -= coor_sum_y
            all_data_coor[i][j][2] -= coor_sum_z
    pass
    return 0


def loaddata(dataline, atomID):
    temp_list = []
    temp_list.append(float(dataline[1]))
    temp_list.append(float(dataline[2]))
    temp_list.append(float(dataline[3]))
    if (atomID == "H"):
        temp_list.append(float(1.008))
    if (atomID == "C"):
        temp_list.append(float(12.01))
    if (atomID == "N"):
        temp_list.append(float(14.01))
    return temp_list


def readdata(rawdata, itime):
    ii = 0
    Hii = 0
    Cii = 0
    Nii = 0
    temp_list = []
    for i in range(81, len(rawdata)):  # 对数据行进行下列操作
        dataline = rawdata[i].split()  # 预分割，只留下现在要操作的行
        if (len(dataline) > 4):
            if (dataline[2] == "MFSH"):  # 标记信息确认
                itime += 1
                all_data_x.append([])
                all_data_y.append([])
                probability.append([])
                all_data_coor.append([])
                all_data_velo.append([])
                all_data_tick.append([])
                all_data_tick[itime] = 0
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
            if (dataline[0] == "H" and Hii <= 3):
                all_data_coor[itime].append(loaddata(dataline, "H"))
            if (dataline[0] == "H" and Hii >= 4):
                all_data_velo[itime].append(loaddata(dataline, "H"))
                if (Hii == 6):
                    Hii = 0
            if (dataline[0] == "C"):
                Cii += 1
            if (dataline[0] == "C" and Cii <= 1):
                all_data_coor[itime].append(loaddata(dataline, "C"))
            if (dataline[0] == "C" and Cii >= 2):
                all_data_velo[itime].append(loaddata(dataline, "C"))
                if (Cii == 2):
                    Cii = 0
            if (dataline[0] == "N"):
                Nii += 1
            if (dataline[0] == "N" and Nii <= 1):
                all_data_coor[itime].append(loaddata(dataline, "N"))
            if (dataline[0] == "N" and Nii >= 2):
                all_data_velo[itime].append(loaddata(dataline, "N"))
                if (Nii == 2):
                    Nii = 0
        if (len(dataline) >= 1):
            if (dataline[0] == '1'):
                remove_string = "<<"
                stringtemp = dataline[1].replace(remove_string, "")
                probability[itime].append(float(stringtemp))
        if (len(dataline) == 3):
            if (dataline[0] == "@current" and dataline[2] == "1" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(-1))
            if (dataline[0] == "@current" and dataline[2] == "2" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(1))
            if (dataline[0] == "---" and dataline[1] == "hopping"):
                all_data_tick[itime] = 10

    del rawdata  # 释放空间
    return -1


def transfer_of_axes(ori):
    x0 = ori[0]
    ori[0] = numpy.sqrt(ori[0] * ori[0] + ori[1] * ori[1] + ori[2] * ori[2])  # r
    ori[2] = numpy.arccos(ori[2] / ori[0])  # xita
    ori[1] = numpy.arctan2(ori[1], x0)  # fai
    pass


all_data_x = []
all_data_y = []
probability = []
all_data_coor = []
all_data_velo = []
all_data_tick = []
itime = -1

input_length = 10
predict_length = 1

i = 1  #origin 1/23
num = str(i)
#f = open("/public23/home/sc60217/TangDD_2022/1_CH2NH/3_exact_fssh_50_withforce_2/run_" + num + "/OUT.log", "r")
f = open("../Met_MFSH/out/" + num + ".txt", "r")
rawdata = f.readlines()
f.close()
itime = readdata(rawdata, itime)
centroid(all_data_coor, len(all_data_coor))

dataset_x_fin = np.array(all_data_x)
dataset_y_fin = np.array(all_data_y)
probability = np.array(probability)
dataset_coor_fin = np.array(all_data_coor)
dataset_velo_fin = np.array(all_data_velo)
dataset_coor_fin = np.delete(dataset_coor_fin, 3, axis=2)
dataset_velo_fin = np.delete(dataset_velo_fin, 3, axis=2)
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

for i in range(0, dataset_x_fin.shape[0]):
    # dataset_x_fin[i][6] += 93.88942576
    # dataset_x_fin[i][5] += 93.88942576
    dataset_x_fin[i][0] = rho00trans(dataset_x_fin[i][0])
    dataset_x_fin[i][3] = rho00trans(dataset_x_fin[i][3])
    dataset_x_fin[i][1] = Re01trans(dataset_x_fin[i][1])
    dataset_x_fin[i][2] = Re01trans(dataset_x_fin[i][2])

    dataset_y_fin[i][0] = rho00trans(dataset_y_fin[i][0])
    dataset_y_fin[i][3] = rho00trans(dataset_y_fin[i][3])
    dataset_y_fin[i][1] = Re01trans(dataset_y_fin[i][1])
    dataset_y_fin[i][2] = Re01trans(dataset_y_fin[i][2])

#########################
#########################修改能量为预测能量
'''
dp1=DeepPot("./deepmd_model/graphS0.pb")
dp2=DeepPot("./deepmd_model/graphS1.pb")
cell = np.diag(10 * np.ones(3)).reshape([1, -1])  
atype = [0, 1, 2, 2, 2]  
for i in range(dataset_x_fin.shape[0]):  
    coordnpy = dataset_coor_fin[i,  :, :].flatten()  
    #coordnpy = coordnpy*0.52917720859
    e0, f0, v0 = dp1.eval(coordnpy, cell, atom_types=atype)  
    e1, f1, v1 = dp2.eval(coordnpy, cell, atom_types=atype)  
  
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
NequIPmodelS0 = torch.jit.load("./model_nequip/deployed_modelS0.pth")
NequIPmodelS1 = torch.jit.load("./model_nequip/deployed_modelS1.pth")
atom_types = torch.tensor([1, 2, 0, 0, 0])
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
np.save("./data_test/data_rho.npy", dataset_x_fin)
np.save("./data_test/data_y.npy", dataset_y_fin)
np.save("./data_test/data_describe.npy", blankmatrix_coor)
np.save("./data_test/data_velo.npy", blankmatrix_velo)
map_shape = [dataset_x_fin.shape[1]]
map_shape = np.array(map_shape)
