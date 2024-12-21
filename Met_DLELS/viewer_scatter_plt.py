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
from ase.geometry.analysis import Analysis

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

jieduan = 82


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

trans = 0
cis = 0
transtick = 0
cistick = 0
jieduan = 82
start = 0
end = 200
skip = 0
dihedral_angle_mat = []
angle_deg_mat = []
for round in range(start, end):
    all_data_x = []
    all_data_y = []
    all_data_coor = []
    all_data_velo = []
    all_data_tick = []
    num = str(round)
    # os.path.getsize("./realtraj/rebuild_desc521/traj" + num + ".txt") >= 9500000
    # os.path.getsize("../MFSH features process/3_exact_fssh_50_withforce_2/run_" + num + "/OUT.log") >= 11400000
    # "./realtraj/rebuild_desc526/" + num + ".txt"
    # "../MFSH features process/traj_fssh/" + num + ".log"
    # "./realtraj/nolstm/" + num + ".txt"
    # "./realtraj/deepMFSH717/" + num + ".txt"
    # "./realtraj/rebuild_normal_628/" + num + ".txt"
    # "./realtraj/deepLSTM723/" + num + ".txt"
    # 1730000
    # 9500000
    filepath = "./out/" + num + ".txt"
    if (os.path.isfile(filepath) == 1):
        f = open(filepath, "r")
    else:
        continue
    # 8500000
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
    centroid(all_data_coor, len(all_data_coor))
    dataset_coor_fin = np.array(all_data_coor)
    dataset_coor_fin = np.delete(dataset_coor_fin, 3, axis=2)
    dataset_x = np.array(all_data_x)
    ermianjiao = []
    skip = 0
    color = "blue"
    for i in range(1, 4000):
        atoms_data = dataset_coor_fin[i, :, :]
        # dataset_x[i][4] == -1 and dataset_x[i - 1][4] == 1 or i==3999
        # i%10==0
        if (dataset_x[i][4] == -1 and dataset_x[i - 1][4] == 1 ):
            symbols = ['C', 'N', 'H', 'H', 'H']
            # 将原始坐标数据转换为 ASE 原子对象
            mol = Atoms(symbols=symbols, positions=atoms_data)

            p0 = mol.positions[2]
            p1 = mol.positions[0]
            p2 = mol.positions[1]
            p3 = mol.positions[4]
            # 计算三个向量
            b1 = p1 - p0
            b2 = p2 - p1
            b3 = p3 - p2
            # 计算两个平面的法向量
            n1 = np.cross(b1, b2)
            n2 = np.cross(b2, b3)
            # 归一化法向量
            n1 /= np.linalg.norm(n1)
            n2 /= np.linalg.norm(n2)
            # 计算二面角的余弦值
            cos_dihedral = np.dot(n1, n2)
            # 处理浮点数精度问题，将余弦值限制在 [-1, 1] 之间
            cos_dihedral = np.clip(cos_dihedral, -1.0, 1.0)
            # 计算二面角（弧度制）
            dihedral = np.arccos(cos_dihedral)
            # 将弧度转换为角度
            dihedral_angle = np.degrees(dihedral)

            # 计算角度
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

            plt.scatter(dihedral_angle, angle_deg, s=10, edgecolors=color, facecolors='none')
            dihedral_angle_mat.append(dihedral_angle)
            angle_deg_mat.append(angle_deg)
            skip = 1
            # print(i)
        else:
            pass
        if (skip == 1):
            color = "red"

    if (dataset_x[-1][4] == -1):
        plt.scatter(dihedral_angle, angle_deg, s=10, edgecolors="black", facecolors='none')
        if (angle_deg < 60):
            print("********************", round)
dihedral_angle_mat = np.array(dihedral_angle_mat)
angle_deg_mat = np.array(angle_deg_mat)
np.savetxt("angle_deg.txt", angle_deg_mat)
np.savetxt("dihedral_angle.txt", dihedral_angle_mat)
print("cis is ", cis)
print("trans is ", trans)
plt.xlim(0, 180)
plt.ylim(0, 180)
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
