import math
import time
import numpy
import numpy as np
import matplotlib.pyplot as plt
import os.path
import sys

print("Python版本")
print(sys.version_info)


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
                all_data_velo.append([])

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
                # 可能单纯势能差反而是干扰，需要警惕
                all_data_x[itime].append(np.float64(lowpoe))
                all_data_x[itime].append(np.float64(highpoe))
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
                all_data_x[itime].append(float(0))
            if (dataline[0] == "@current" and dataline[2] == "2" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(1))

    del rawdata  # 释放空间
    return -1


def readcoor(rawdata):
    itick = -1
    epo = 0
    for i in range(0, len(rawdata)):  # 对数据行进行下列操作
        dataline = rawdata[i].split()  # 预分割，只留下现在要操作的行
        if (epo != 0):
            all_data_for[itick].append(np.float64(dataline[0]))
            all_data_for[itick].append(np.float64(dataline[1]))
            all_data_for[itick].append(np.float64(dataline[2]))
            epo += 1
            if (epo == 25):
                epo = 0

        if (dataline[0] == "@Molecular" and dataline[1] == "Gradient@" and dataline[3] == "0"):
            epo = 1
            itick += 1
            all_data_for.append([])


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

for i in range(0, 1):
    num = str(i)

    # filepath = "/public23/home/sc60217/2024/Azobenzene_newMFSH/out800traj/" + num + ".txt"
    filepath = "./out/" + num + ".txt"
    search_text = "this is MFSH MD. run step:   1"
    rowtick = find_text_in_file(filepath, search_text)

    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)
    dataset_coor_fin = all_data_coor.copy()
    dataset_x_fin = all_data_x.copy()
    dataset_y_fin = all_data_y.copy()
    dataset_velo_fin = all_data_velo.copy()

for round in range(1,200):

    num = str(round)

    # filepath = "/public23/home/sc60217/2024/Azobenzene_newMFSH/out800traj/" + num + ".txt"  6,628,915
    filepath = "./out/" + num + ".txt"
    if (os.path.isfile(filepath) == 1):
        f = open(filepath, "r")
    else:
        continue

    if (os.stat(filepath).st_size >= 6200000):
        pass
    else:
        continue
    print(num)
    search_text = "this is MFSH MD. run step:   1"
    rowtick = find_text_in_file(filepath, search_text)

    all_data_x = []
    all_data_y = []
    all_data_coor = []
    all_data_velo = []
    all_data_for = []
    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    dataset_x_temp = all_data_x.copy()
    dataset_y_temp = all_data_y.copy()
    dataset_coor_temp = all_data_coor.copy()
    dataset_velo_temp = all_data_velo.copy()

    if ( len(dataset_x_temp) >= 2999):
        pass
    else:
        continue

    dataset_x_fin = np.concatenate((dataset_x_fin, dataset_x_temp))
    dataset_y_fin = np.concatenate((dataset_y_fin, dataset_y_temp))
    dataset_coor_fin = np.concatenate((dataset_coor_fin, dataset_coor_temp))
    dataset_velo_fin = np.concatenate((dataset_velo_fin, dataset_velo_temp))



for round in range(400,400):

    num = str(round)

    # filepath = "/public23/home/sc60217/2024/Azobenzene_newMFSH/out800traj/" + num + ".txt"  6,628,915
    filepath = "./out/" + num + ".txt"
    if (os.path.isfile(filepath) == 1):
        f = open(filepath, "r")
    else:
        continue

    if (os.stat(filepath).st_size >= 6200000):
        pass
    else:
        continue
    print(num)
    search_text = "this is MFSH MD. run step:   1"
    rowtick = find_text_in_file(filepath, search_text)

    all_data_x = []
    all_data_y = []
    all_data_coor = []
    all_data_velo = []
    all_data_for = []
    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    dataset_x_temp = all_data_x.copy()
    dataset_y_temp = all_data_y.copy()
    dataset_coor_temp = all_data_coor.copy()
    dataset_velo_temp = all_data_velo.copy()

    if ( len(dataset_x_temp) >= 2999):
        pass
    else:
        continue

    dataset_x_fin = np.concatenate((dataset_x_fin, dataset_x_temp))
    dataset_y_fin = np.concatenate((dataset_y_fin, dataset_y_temp))
    dataset_coor_fin = np.concatenate((dataset_coor_fin, dataset_coor_temp))
    dataset_velo_fin = np.concatenate((dataset_velo_fin, dataset_velo_temp))


dataset_x_fin = np.array(dataset_x_fin)
dataset_y_fin = np.array(dataset_y_fin)
dataset_coor_fin = np.array(dataset_coor_fin)

dataset_x_fin = dataset_x_fin[:, [4]]
print(dataset_x_fin.shape)
# 使用 reshape 方法将数据重塑为 [N, 3000, 1]，方便后续操作
lifemat = dataset_x_fin.reshape(int(dataset_x_fin.shape[0] / 3000), 3000, 1)

lifemat = lifemat.sum(axis=0)

print(lifemat.shape)

lifemat /= int(dataset_x_fin.shape[0] / 3000)
np.savetxt("life.txt", lifemat)
plt.plot(lifemat)
plt.ylim(-0.1 , 1.1)
plt.savefig('ratio.png') 
