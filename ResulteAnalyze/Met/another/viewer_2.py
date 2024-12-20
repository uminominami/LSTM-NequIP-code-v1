import math
import os.path
import time
import ase
import numpy
import numpy as np
from ase.calculators.emt import EMT
import matplotlib.pyplot as plt
from ase.build import molecule
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
from ase.collections import g2
import numpy as np
from matplotlib.font_manager import FontProperties
from mpl_toolkits.mplot3d import Axes3D
from ase import Atoms
from ase.visualize import view

soap_or_mbtr = 1  # 1 or 2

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

jieduan = 91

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


distance_threshold = 10.0
  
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

def readdata(rawdata, itime):
    ii = 0
    Hii = 0
    Cii = 0
    Nii = 0
    temp_list = []
    for i in range(jieduan, len(rawdata)):  # 对数据行进行下列操作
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
            if (ii == 2 or ii == 3):
                all_data_x[itime].append(np.float64(dataline[3]))
            if (ii == 3):
                all_data_x[itime].append(0.5 * 6.275 * np.float64(all_data_x[itime][-1] - all_data_x[itime][-2]))
                all_data_x[itime].append(np.float64(0.02 / (0.02 + all_data_x[itime][-1])))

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


all_data_x = []
all_data_y = []
probability = []
all_data_coor = []
all_data_velo = []
all_data_tick = []
itime = -1
search_text = "this is MFSH MD. run step:   1"
trans = np.zeros([4000])
cis = np.zeros([4000])
transtick = 0
cistick = 0
for round in range(0, 1000):
    all_data_x = []
    all_data_y = []
    all_data_coor = []
    all_data_velo = []
    all_data_tick = []
    num = str(round)

    filepath = "./out/" + num + ".txt"
    jieduan = find_text_in_file(filepath, search_text)
    if (os.path.isfile(filepath) == 1):
        pass
    else:
        continue
    if (os.path.getsize(filepath) >= 8500000):
        pass
    else:
        continue
    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    if ( len(all_data_x) >= 4000):
        pass
    else:
        continue

    dataset_x_fin = np.array(all_data_x)
    dataset_y_fin = np.array(all_data_y)
    dataset_coor_fin = np.array(all_data_coor)
    dataset_velo_fin = np.array(all_data_velo)
    dataset_coor_fin = np.delete(dataset_coor_fin, 3, axis=2)
    dataset_velo_fin = np.delete(dataset_velo_fin, 3, axis=2)

    dissociated = is_dissociated(dataset_coor_fin, distance_threshold)  
    if (dissociated == True):
        print("traj", round, " dissociation invalid")

    if ( dissociated == True):
        continue

    ermianjiao = []
    for atoms_data in dataset_coor_fin:
        # 创建一个 ASE 原子对象，并添加到 frames 列表中
        symbols = ['C', 'N', 'H', 'H', 'H']
        # 将原始坐标数据转换为 ASE 原子对象
        mol = Atoms(symbols=symbols, positions=atoms_data)
        # 将 C 固定在原点

        p0 = mol.positions[2]
        p1 = mol.positions[0]
        p2 = mol.positions[1]
        p3 = mol.positions[4]

        # 计算两个向量
        b1 = p1 - p0
        b2 = p2 - p1
        b3 = p3 - p2

        # 计算两个平面的法向量
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)

        # 计算二面角
        dihedral = np.arccos(np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2)))
        # 将弧度转换为角度
        dihedral_angle = np.degrees(dihedral)
        ermianjiao.append(dihedral_angle)
    ticktrans = True
    tickcis = True
    for j in range(1, 10):
        if (ermianjiao[-j] <= 90 or dataset_x_fin[-j][4] == 1):
            ticktrans = False
        if (ermianjiao[-j] >= 90 or dataset_x_fin[-j][4] == 1):
            tickcis = False
    if (ticktrans):
        transtick += 1
        trans = trans + ermianjiao
        print(round, "is trans")
    if (tickcis):
        cistick += 1
        cis = cis + ermianjiao
        print(round, "is cis")
trans /= transtick
cis /= cistick
print("cis_count:", cistick)
print("trans_count:", transtick)
plt.xlabel('Time [0.1fs]', fontsize=18)
plt.ylabel('Tors. angle [deg]', fontsize=18)
plt.ylim(0, 180)

plt.title('H-C-N-H', fontsize=18)
plt.text(0.75, 0.8, 'Reactive', horizontalalignment='center', verticalalignment='center',
         transform=plt.gca().transAxes, fontsize=14)
plt.text(0.75, 0.2, 'Unreactive', horizontalalignment='center', verticalalignment='center',
         transform=plt.gca().transAxes, fontsize=14)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

plt.plot(trans, c="r", label="MFSH-trans", linestyle='-')
plt.plot(cis, c="g", label="MFSH-cis", linestyle='-')
np.save("./data_analyze/trans", trans)
np.save("./data_analyze/cis", cis)
# trans = np.load("./data_analyze/trans.npy")
# cis = np.load("./data_analyze/cis.npy")
# plt.plot(trans, c="r", label="LSTM-trans", linestyle='--')
# plt.plot(cis, c="g", label="LSTM-cis",linestyle='--' )
plt.legend()
plt.show()
