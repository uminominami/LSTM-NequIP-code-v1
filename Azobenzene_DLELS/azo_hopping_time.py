import sys
import matplotlib.pyplot as plt
from ase.build import molecule
from dscribe.descriptors import CoulombMatrix, SOAP, MBTR
import numpy as np
from ase import Atoms
from ase.visualize import view
import math
import os

print("Python版本")
print(sys.version_info)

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
                all_data_x[itime].append(float(-1))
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

def count_marks(array):  
    # 初始化标记计数器  
    mark_count = 0  
    # 遍历数组，从第二个元素开始  
    for i in range(1, array.shape[0]):  
        # 如果当前元素与前一个元素不同，增加标记计数器  
        if array[i] != array[i - 1]:  
            mark_count += 1  
    # 返回最终的标记总数  
    return mark_count 

itime = -1

input_length = 32
predict_length = 1
dis_sample = 2
open_spilt = 0  # 1 mean on
soap_or_mbtr = 1  # 1 or 2
okcount = 0
hoppingmat = np.full([1000], -1, dtype=int)
for i in range(0, 1000):
    if( i%20==0 ):
        print(i)
    num = str(i)
    all_data_x = []
    all_data_y = []
    all_data_coor = []
    all_data_velo = []
    all_data_for = []
    itime = -1
    # filepath = "/public23/home/sc60217/2024/Azobenzene_newMFSH/out/" + num + ".txt"
    if(i<200):
        filepath = "./out/" + num + ".txt"
    else:
        filepath = "./out/" + num + ".txt"

    if (os.path.isfile(filepath) == 1):
        f = open(filepath, "r")
    else:
        continue

    if (os.stat(filepath).st_size >= 6200000):
        pass
    else:
        continue

    okcount += 1

    search_text = "this is MFSH MD. run step:   1"
    rowtick = find_text_in_file(filepath, search_text)

    f = open(filepath, "r")
    rawdata = f.readlines()
    f.close()
    itime = readdata(rawdata, itime)

    if ( len(all_data_x) >= 2999):
        pass
    else:
        continue

    dataset_x_fin = np.array(all_data_x)
    dataset_y_fin = np.array(all_data_y)
    dataset_coor_fin = np.array(all_data_coor)
    dataset_velo_fin = np.array(all_data_velo)

    dataset_coor_fin = dataset_coor_fin * float(0.5291772083)
    dataset_surface = dataset_x_fin[:,4]
    

    hoppingmat[i] = count_marks(dataset_surface)  

unique_elements, counts = np.unique(hoppingmat, return_counts=True)  
plt.bar(unique_elements, counts)  
np.savetxt("hoppingmat.txt",hoppingmat)
plt.title('Bar Chart of Numbers 1 to 50')  
plt.xlabel('Index')  
plt.ylabel('Value')  
  
plt.savefig('Hoping_times')  