import time
import matplotlib.pyplot as plt
import numpy
import os.path
import numpy as np
from ase.build import molecule
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
from ase.collections import g2
from ase import Atoms
import math

mbtr_desc = MBTR(species=["C", "H", "N"], geometry={"function": "distance"},
                 grid={"min": 0.1, "max": 2, "sigma": 0.1, "n": 10})
soap_desc = SOAP(species=["C", "H", "N"], r_cut=4, n_max=2, l_max=1)
mysample = molecule("C2H3")

mysample.set_atomic_numbers((6, 7, 1, 1, 1))
mysample.set_initial_magnetic_moments((0, 0, 0, 0, 0))
mysample.set_masses((12.011, 14.01, 1.008, 1.008, 1.008))

output = soap_desc.create(mysample)
output = np.array(output)
print(output.shape)


def check_nan_exceed_threshold(all_data_probread,  threshold=10):  
    # 将数据转换为 numpy 数组  
    data_np = np.array(all_data_probread)  
      
    # 提取需要的列，并转换为浮点数类型  
    rho00 = data_np[:, 0].astype(float)  
    rho11 = data_np[:, 1].astype(float)  
      
    # 计算两列中 NaN 值的总数  
    nan_count = np.sum(np.isnan(rho00)) + np.sum(np.isnan(rho11))  
      
    if nan_count >= threshold:  
        return True  # 表示无效  
    else:  
        return False  # 表示有效 


distance_threshold = 7.0
  
# 函数来计算两个原子之间的距离  
def calculate_distance(atom1, atom2):  
    return np.linalg.norm(atom1 - atom2)  
  
# 函数来判断分子是否解离  
def is_dissociated(coordinates, threshold):  
    for i in range(coordinates.shape[0]):  # 遍历每个分子  
        for j in range(coordinates.shape[1]):  # 遍历每个原子的组合  
            for k in range(j + 1, coordinates.shape[1]):  
                distance = calculate_distance(coordinates[i, j], coordinates[i, k])  
                if distance > threshold:  
                    return True  # 只要有一个距离超过阈值，就认为分子解离  
    return False  # 所有距离都在阈值以内，认为分子未解离  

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
    probread = 0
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
                all_data_tick.append([])
                all_data_probread.append([])
                all_data_tick[itime] = 0
            if (dataline[0] == ">den(" and dataline[1] == "1," and dataline[2] == "1)" and len(all_data_y[itime]) <= 3):
                all_data_y[itime].append(float(dataline[3]))
                all_data_x[itime].append(float(dataline[3]))
            if (dataline[0] == ">den(" and dataline[1] == "1," and dataline[2] == "2)" and len(all_data_y[itime]) <= 3):
                all_data_y[itime].append(float(dataline[3]))
                all_data_x[itime].append(float(dataline[3]))
                all_data_y[itime].append(float(dataline[4]))
                all_data_x[itime].append(float(dataline[4]))
            if (dataline[0] == ">den(" and dataline[1] == "2," and dataline[2] == "2)" and len(all_data_y[itime]) <= 3):
                all_data_y[itime].append(float(dataline[3]))
                all_data_x[itime].append(float(dataline[3]))

        if (len(dataline) == 1):
            if (dataline[0] == "@probabilities:"):
                probread += 1
        if(len(dataline) >= 2 ):
            if (probread != 0):
                probread += 1
                all_data_probread[itime].append(dataline[1])
            if (probread == 3):
                probread = 0

        if (len(dataline) > 3):
            if (dataline[0] == "potential"):
                ii += 1
            if (ii == 2 or ii == 3):
                all_data_x[itime].append(float(dataline[3]))
            if (ii == 3):
                all_data_x[itime].append(float(all_data_x[itime][-1] - all_data_x[itime][-2]))
                all_data_x[itime].append(float(0.2 / all_data_x[itime][-1]))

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
        if (len(dataline) == 3):
            if (dataline[0] == "@current" and dataline[2] == "1" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(1))
            if (dataline[0] == "@current" and dataline[2] == "2" and len(all_data_x[itime]) <= 5):
                all_data_x[itime].append(float(2))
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


def decide_spilt(oriarray):
    length = len(oriarray)
    aftarray = np.zeros([length])
    if (open_spilt != 1):
        return aftarray
    oriarray = np.array(oriarray)
    for i in range(0, input_length):
        pass
        if (oriarray[i] == 10):
            for j in range(0, input_length):
                aftarray[0:i] = "1"

    for i in range(input_length, length - input_length):
        pass
        if (oriarray[i] == 10):
            for j in range(0, input_length):
                aftarray[i + j - input_length] = "1"

    return aftarray


all_data_x = []
all_data_y = []
all_data_coor = []
all_data_velo = []
all_data_tick = []
all_data_probread = []
itime = -1
search_text = "this is MFSH MD. run step:   1"
input_length = 32
predict_length = 1
dis_sample = 16
open_spilt = 0  # 1 mean on
soap_or_mbtr = 1  # 1 or 2
currtick = []
Nbintick = []

k = 0
for i in range(0, 200):
    num = str(i)
    #  if (os.stat("../MFSH features process/3_exact_fssh_50_withforce_2/run_" + num + "/OUT.log").st_size >= 11420000):
    # "./realtraj/deepLSTMdesc814/" + num + ".txt"
    # "./realtraj/deepLSTMdesc814/813r1/" + num + ".txt"
    filepath = "./out/" + num + ".txt"
    if (os.path.isfile(filepath) == 1):
        f = open(filepath, "r")
    else:
        continue
    if (os.stat(filepath).st_size >= 5000000):
        rowtick = find_text_in_file(filepath, search_text)
        all_data_x = []
        all_data_y = []
        all_data_coor = []
        all_data_velo = []
        all_data_tick = []
        all_data_probread = []
        f = open(filepath, "r")
        rawdata = f.readlines()
        f.close()
        itime = readdata(rawdata, itime)
        tick_array = decide_spilt(all_data_tick)
        # centroid(all_data_coor, len(all_data_coor))

        if ( len(all_data_x) > 3999):
            pass
        else:
            continue
        '''
        all_data_coor = all_data_coor[:2000]
        all_data_x = all_data_x[:2000]
        all_data_probread =all_data_probread[:2000]
        '''
        dataset_coor_fin = np.array(all_data_coor)
        dataset_coor_fin = np.delete(dataset_coor_fin, 3, axis=2)
        is_invalid = check_nan_exceed_threshold(all_data_probread, 10)  
        if (is_invalid == True):
            print("traj", i, " density nan invalid")

        dissociated = is_dissociated(dataset_coor_fin, distance_threshold)  
        if (dissociated == True):
            print("traj", i, " dissociation invalid")

        if (is_invalid == True or dissociated == True):
            pass
            
        print("traj", i, " ok")

        currtick.append([])
        Nbintick.append([])
        for j in range(0, len(all_data_x)):
            currtick[k].append(all_data_x[j][4])
            #######################
            # 计算角度
            symbols = ['C', 'N', 'H', 'H', 'H']
            # 将原始坐标数据转换为 ASE 原子对象
            atoms_data = dataset_coor_fin[j, :, :]
            mol = Atoms(symbols=symbols, positions=atoms_data)
            vector_NC = mol.positions[0] - mol.positions[1]
            vector_NH = mol.positions[4] - mol.positions[1]
            # 计算向量的点积和模长
            dot_product = vector_NC.dot(vector_NH)
            norm_AB = np.linalg.norm(vector_NC)
            norm_BC = np.linalg.norm(vector_NH)
            # 计算夹角（弧度制）
            angle_rad = math.acos(dot_product / (norm_AB * norm_BC))
            # 转换为角度制
            angle_deg = math.degrees(angle_rad)
            #######################
            if (angle_deg > 60):
                Nbintick[k].append([1])
            else:
                Nbintick[k].append([0])
        k += 1

currtick = np.array(currtick, dtype=object)
allthex = np.zeros((currtick.shape[0], 800))
for i in range(0, currtick.shape[0]):
    for j in range(0, 800):
        allthex[i][j] = currtick[i][j * 5]
Nbintick = np.array(Nbintick, dtype=object)
Nbinticko = np.zeros((Nbintick.shape[0], 800))
for i in range(0, Nbintick.shape[0]):
    for j in range(0, 800):
        Nbinticko[i][j] = Nbintick[i][j * 5]
''''####extre
for i in range(0, currtick.shape[0]):
    for j in range(0, 800):
        if( allthex[i][j]==1):
            allthex[i][j:800] = 1
            break
'''

np.save("show_pic_life.npy", allthex)

ratio = np.zeros(Nbinticko.shape[1])
Nbin = np.zeros(Nbinticko.shape[1])
for t in range(0, Nbinticko.shape[1]):
    for i in range(0, Nbinticko.shape[0]):
        if (allthex[i][t] == 2 and Nbinticko[i][t] == 1):
            ratio[t] += 1
        Nbin[t] += Nbinticko[i][t]
    ratio[t] /= Nbin[t]
print(allthex.shape)
print(Nbinticko.shape)
print(ratio.shape)
ratio = ratio[::2]
plt.plot(ratio)
np.savetxt("ratio.txt", ratio)
plt.savefig('ratio.png')
print(allthex.shape)
