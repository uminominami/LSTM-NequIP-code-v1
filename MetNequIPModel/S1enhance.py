import math
import time
import numpy
import numpy as np
import matplotlib.pyplot as plt
import os.path
import sys  
  
print("Python版本")  
print(sys.version_info)


jieduan = 82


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


def readdata(rawdata, itime):
    ii = 0
    Hii = 0
    Cii = 0
    Nii = 0
    epo = 0
    temp_list = []
    for i in range(jieduan, len(rawdata)):  # 对数据行进行下列操作
        dataline = rawdata[i].split()  # 预分割，只留下现在要操作的行
        if (len(dataline) > 4):
            if (dataline[2] == "MFSH"):  # 标记信息确认
                itime += 1
                all_data_x.append([])
                all_data_y.append([])
                all_data_coor.append([])
                all_data_velo.append([])
                all_data_for.append([])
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
                # 可能单纯势能差反而是干扰，需要警惕
                all_data_x[itime].append(np.float64(lowpoe)) 
                all_data_x[itime].append(np.float64(highpoe))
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

            if (dataline[0] == "@Molecular" and dataline[1] == "Gradient@"  and dataline[3] == "1"):
                epo =1

        if (len(dataline) == 3):
            if (dataline[0] == "@current" and dataline[2] == "1" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(-1))
            if (dataline[0] == "@current" and dataline[2] == "2" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(1))

            if (epo !=0 ):
                all_data_for[itime].append(np.float64(dataline[0]) )
                all_data_for[itime].append(np.float64(dataline[1]) )
                all_data_for[itime].append(np.float64(dataline[2]) )
                epo +=1
                if (epo == 6 ):
                    epo =0

    del rawdata  # 释放空间
    return -1



all_data_x = []
all_data_y = []
all_data_coor = []
all_data_velo = []
all_data_for = []
itime = -1

input_length = 32
predict_length = 1
dis_sample = 2
open_spilt = 0  # 1 mean on
soap_or_mbtr = 1  # 1 or 2

for i in range(5, 6):
    num = str(i)
    f = open("../../Met_MFSH/out/" + num + ".txt", "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    dataset_x_fin=all_data_x.copy() 
    dataset_y_fin=all_data_y.copy() 
    dataset_coor_fin=all_data_coor.copy() 
    dataset_velo_fin=all_data_velo.copy() 
    dataset_for_fin=all_data_for.copy() 

for round in range(6, 80):
    if ( round == 5 or round == 12 or round == 19 or round == 32 or round == 48 or round == 52 or round == 65 or round == 72 ):
        pass
#round == 5 or round == 55 or round == 12 or round == 31 or round == 34 or round == 50
    else:
        continue
    num = str(round)
    if ( os.path.getsize("../../Met_MFSH/out/" + num + ".txt")>=9000000 ):
        pass
    else:
        continue
    all_data_x = []
    all_data_y = []
    all_data_coor = []
    all_data_velo = []
    all_data_for = []
    f = open("../../Met_MFSH/out/" + num + ".txt", "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    dataset_x_temp=all_data_x.copy() 
    dataset_y_temp=all_data_y.copy() 
    dataset_coor_temp=all_data_coor.copy() 
    dataset_velo_temp=all_data_velo.copy() 
    dataset_for_temp=all_data_for.copy() 

    dataset_x_fin = np.concatenate((dataset_x_fin, dataset_x_temp))
    dataset_y_fin = np.concatenate((dataset_y_fin, dataset_y_temp))
    dataset_coor_fin = np.concatenate((dataset_coor_fin, dataset_coor_temp))
    dataset_velo_fin = np.concatenate((dataset_velo_fin, dataset_velo_temp))
    dataset_for_fin = np.concatenate((dataset_for_fin, dataset_for_temp))


dataset_x_fin=np.array(dataset_x_fin)
dataset_coor_fin=np.array(dataset_coor_fin)
dataset_for_fin=np.array(dataset_for_fin)

dataset_x_fin= dataset_x_fin[:, [5,6] ] 
dataset_for_fin = dataset_for_fin.reshape(dataset_for_fin.shape[0], 5,3)
#93.80942576
#93.88942576

########################################   sample
indices = np.random.choice(len(dataset_coor_fin), 2000, replace=False) 
########################################  resample data
dataset_x_fin = dataset_x_fin[:,[1]]
##########################################  resacle by new unit
dataset_coor_fin = dataset_coor_fin*0.5291772083  
dataset_x_fin = dataset_x_fin*27.2114 
dataset_for_fin = -dataset_for_fin*27.2114/0.5291772083

dataset_coor_fin = dataset_coor_fin[indices] 
dataset_x_fin = dataset_x_fin[indices]  
dataset_for_fin = dataset_for_fin[indices] 
print("coor shape",dataset_coor_fin.shape) 
print("force shape",dataset_for_fin.shape) 
print("ener shape",dataset_x_fin.shape) 
atype = [6, 7, 1, 1, 1]   
np.savez(  
    './MetS1-train.npz',  
    z=atype,  
    E=dataset_x_fin,  
    F=dataset_for_fin,  
    R=dataset_coor_fin  
)