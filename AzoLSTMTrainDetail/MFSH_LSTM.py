import time
from datetime import date
import numpy as np
import numpy
from numpy import random
import matplotlib.pyplot as plt
import keras
import tensorflow as tf
import math
import gc
import psutil
from scipy.optimize import fsolve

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


def quintic_equation(x, const):
    return poly_five * (x ** 5) - poly_third * (x ** 3) + x - const


def rho00trans_inver(x):
    global poly_five, poly_third  # 声明全局变量，以防在函数内部被修改
    if (x >= 1 / 3):
        y = 1.05 - 0.05 / x
    else:
        if (x <= -1 / 3):
            y = -0.05 - 0.05 / x
        else:
            local_const = x
            wrapped_quintic = lambda z: quintic_equation(z, local_const)
            y = fsolve(wrapped_quintic, 0.0)[0] + 0.5
    return y


def Re01trans_inver(x):
    return x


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


def print_memory_usage():
    process = psutil.Process()

    # 获取 matplotlib 内存占用情况
    matplotlib_mem_usage = 0
    for obj in gc.get_objects():
        if isinstance(obj, plt.Figure):
            # 获取对象占用的内存
            matplotlib_mem_usage += process.memory_info().rss / 1024 / 1024

    # 获取 TensorFlow 内存占用情况
    tensorflow_mem_usage = process.memory_info().rss / 1024 / 1024  # 内存占用，单位 MB

    print(f"Matplotlib 内存占用：{matplotlib_mem_usage:.2f} MB")
    print(f"TensorFlow 内存占用：{tensorflow_mem_usage:.2f} MB")


fdate = open("date.txt", "r")
nowday = fdate.read()

fround = open("round.txt", "r")
round = int(fround.readline())
dataset_x = np.load("./data_test/data_rho.npy")
dataset_y = np.load("./data_test/data_y.npy")
dataset_describe = np.load("./data_test/data_describe.npy")
dataset_velo = np.load("./data_test/data_velo.npy")
dataset_sub = np.load("./data_test/data_rho.npy")
dataset_selfsub = np.load("./data_test/data_rho.npy")
map_shape = np.load("./data_test/map_shape.npy")
model = tf.keras.models.load_model("./" + str(nowday) + "/model" + str(round) + ".h5")
print(dataset_x[350][4])
print(dataset_describe.shape, dataset_velo.shape, dataset_x.shape, dataset_y.shape)
model.summary()
count = output = 0
dataset_y_noit_pred = np.zeros([3000, 4])
dataset_y_iter_pred = np.zeros([3000, 4])
dataset_y_self_pred = np.zeros([3000, 4])
length = map_shape[0]

start = 35
end = 3000
if (start < length):
    start = length
prob = np.zeros([2])
for i in range(start, end):
    matrix_x = []
    matrix_coor = []
    matrix_x_noit = []
    matrix_x_self=[]
    matrix_velo = []

    matrix_x.append(dataset_x[i - length + 1:i + 1])
    matrix_coor.append(dataset_describe[i - length + 1:i + 1])
    matrix_x_noit.append(dataset_sub[i - length + 1:i + 1])
    matrix_x_self.append(dataset_selfsub[i - length + 1:i + 1])
    matrix_velo.append(dataset_velo[i - length + 1:i + 1])

    matrix_x = np.array(matrix_x)
    matrix_coor = np.array(matrix_coor)
    matrix_x_noit = np.array(matrix_x_noit)
    matrix_x_self = np.array(matrix_x_self)
    matrix_velo = np.array(matrix_velo)
    if (count % 1000 == 0):
        output = 2
        print(count)

    y = model.predict(batch_size=1,
                      x={"describe": matrix_coor, "rho_and_Epot": matrix_x,
                         "velocity_and_mass": matrix_velo, }, verbose=output)
    y_noit = model.predict(batch_size=1,
                           x={"describe": matrix_coor, "rho_and_Epot": matrix_x_noit,
                              "velocity_and_mass": matrix_velo, }, verbose=output)
    y_self = model.predict(batch_size=1,
                           x={"describe": matrix_coor, "rho_and_Epot": matrix_x_self,
                              "velocity_and_mass": matrix_velo, }, verbose=output)
    '''y = model.predict(batch_size=1,
                          x={'lstm_input': matrix_x,
                             }, verbose=output)
    y_noit = model.predict(batch_size=1,
                               x={'lstm_input': matrix_x,}, verbose=output)'''
    output = 0
    count += 1
    y = np.array(y['priority'])
    y_noit = np.array(y_noit['priority'])
    y_self = np.array(y_self['priority'])
    '''y = np.array(y)
    y_noit = np.array(y_noit)'''
    ##################################################
    temp0 = rho00trans_inver(y[0][0])
    temp3 = rho00trans_inver(y[0][3])
    temp1 = Re01trans_inver(y[0][1])
    temp2 = Re01trans_inver(y[0][2])
    temp0 = rho00overflow(temp0)
    temp3 = rho00overflow(temp3)
    sum03 = temp0 + temp3
    temp0 /= sum03
    temp3 /= sum03
    mul12 = temp1 * temp1 + temp2 * temp2
    temp1 = temp1 * math.sqrt((temp0 * temp3) / mul12)
    temp2 = temp2 * math.sqrt((temp0 * temp3) / mul12)
    y[0][0] = rho00trans(temp0)
    y[0][3] = rho00trans(temp3)
    y[0][1] = Re01trans(temp1)
    y[0][2] = Re01trans(temp2)
    ##################################################
    temp0 = rho00trans_inver(y_self[0][0])
    temp3 = rho00trans_inver(y_self[0][3])
    temp1 = Re01trans_inver(y_self[0][1])
    temp2 = Re01trans_inver(y_self[0][2])

    temp0 = rho00overflow(temp0)
    temp3 = rho00overflow(temp3)

    sum03 = temp0 + temp3
    temp0 /= sum03
    temp3 /= sum03
    if (matrix_x_self[0][-1][4] == 1):
        prob[0] = (rho00trans_inver(matrix_x_self[0][-1][3]) - temp3) / temp3
        prob[1] = 1 - prob[0]
    else:
        prob[1] = (rho00trans_inver(matrix_x_self[0][-1][0]) - temp0) / temp0
        prob[0] = 1 - prob[1]

    if (prob[0] < 0):
        prob[0] = 0
    if (prob[1] < 0):
        prob[1] = 0
    norm = np.sum(prob)
    if (norm < 1.0):
        prob[1] = 1.0 - norm
    else:
        for j in range(0, 2):
            prob[j] /= norm
    rnd = random.random()
    cumprob = 0.0
    for j in range(0, 2):
        targetstate = j
        cumprob += prob[j]
        if (rnd < cumprob):
            break
    if (targetstate == 0):
        targetstate = -1
    else:
        targetstate = 1

    if (i <= 2998):
        if (targetstate != dataset_selfsub[i+1][4] and dataset_selfsub[i+1][5] <= 0.0):
            dataset_selfsub[i+1:,4] = targetstate
        else:
            pass

    mul12 = temp1 * temp1 + temp2 * temp2
    temp1 = temp1 * math.sqrt((temp0 * temp3) / mul12)
    temp2 = temp2 * math.sqrt((temp0 * temp3) / mul12)

    y_self[0][0] = rho00trans(temp0)
    y_self[0][3] = rho00trans(temp3)
    y_self[0][1] = Re01trans(temp1)
    y_self[0][2] = Re01trans(temp2)
    ##################################################
    if (i <= 2998):
        for j in [0, 1, 2, 3]:
            if ((i % 3000) != 0):
                dataset_x[i + 1][j] = y[0][j]
                dataset_selfsub[i + 1][j] = y_self[0][j]
        for j in range(0, 4):
            dataset_y_noit_pred[i + 1][j] = y_noit[0][j]
            dataset_y_iter_pred[i + 1][j] = y[0][j]
            dataset_y_self_pred[i + 1][j] = y_self[0][j]


for i in range(0, start + 1):
    for j in range(0, 4):
        dataset_y_noit_pred[i][j] = dataset_sub[i][j]
        dataset_y_iter_pred[i][j] = dataset_sub[i][j]
        dataset_y_self_pred[i][j] = dataset_sub[i][j]
fp1 = open("./" + str(nowday) + "/model" + str(round) + ".txt", "w")
y1 = np.zeros([3000])
y2 = np.zeros([3000])
y3 = np.zeros([3000])
y4 = np.zeros([3000])
y1_ori = np.zeros([3000])
y2_ori = np.zeros([3000])
y3_ori = np.zeros([3000])
y4_ori = np.zeros([3000])
for i in range(0, 3000):
    ###############################
    '''
    y1[i] = Re01trans_inver(dataset_y_iter_pred[i][1]  )
    y2[i] = Re01trans_inver(dataset_y[i][1]  )
    y3[i] = Re01trans_inver(dataset_y_noit_pred[i][1]  )
    '''
    ###############################
    y1[i] = rho00trans_inver(dataset_y_iter_pred[i][0])
    y2[i] = rho00trans_inver(dataset_y[i][0])
    y3[i] = rho00trans_inver(dataset_y_noit_pred[i][0])
    y4[i] = rho00trans_inver(dataset_y_self_pred[i][0])

    #############################
    y1_ori[i] = dataset_y_iter_pred[i][0]
    y2_ori[i] = dataset_y[i][0]
    y3_ori[i] = dataset_y_noit_pred[i][0]
    y4_ori[i] = dataset_y_self_pred[i][0]
for i in range(0, 3000):
    fp1.write(str(y1[i]))
    fp1.write("  ")
    fp1.write("\n")
for i in range(0, 3000):
    fp1.write(str(y2[i]))
    fp1.write("  ")
    fp1.write("\n")
for i in range(0, 3000):
    fp1.write(str(y3[i]))
    fp1.write("  ")
    fp1.write("\n")
for i in range(0, 3000):
    fp1.write(str(y4[i]))
    fp1.write("  ")
    fp1.write("\n")

fig, axs = plt.subplots(2, 2, figsize=(13, 10))
axs[0, 0].plot(y4[start - 2:start + 9], label="self", c="pink")
axs[0, 0].plot(y3[start - 2:start + 9], label="noiter", c="b")
axs[0, 0].plot(y2[start - 2:start + 9], label="ture", c="r")
axs[0, 0].plot(y1[start - 2:start + 9], label="iter", c="g")
axs[0, 0].set_title("near start point", fontsize=6)

axs[0, 1].plot(y4[start:end], label="self", c="pink")
axs[0, 1].plot(y3[start:end], label="noiter", c="b")
axs[0, 1].plot(y2[start:end], label="ture", c="r")
axs[0, 1].plot(y1[start:end], label="iter", c="g")
axs[0, 1].set_title("ele density", fontsize=6)

axs[1, 0].plot(y4_ori[start:end], label="self", c="pink")
axs[1, 0].plot(y3_ori[start:end], label="noiter", c="b")
axs[1, 0].plot(y2_ori[start:end], label="ture", c="r")
axs[1, 0].plot(y1_ori[start:end], label="iter", c="g")
axs[1, 0].set_title("model predict", fontsize=6)

y1 = np.zeros([3000])
y2 = np.zeros([3000])
y3 = np.zeros([3000])
y4 = np.zeros([3000])
for i in range(0, 3000):
    y1[i] = dataset_y_iter_pred[i][1]
    y2[i] = dataset_y[i][1]
    y3[i] = dataset_y_noit_pred[i][1]
    y4[i] = dataset_y_self_pred[i][1]

axs[1, 1].plot(y4[start:end], label="self", c="pink")
axs[1, 1].plot(y3[start:end], label="noiter", c="b")
axs[1, 1].plot(y2[start:end], label="ture", c="r")
axs[1, 1].plot(y1[start:end], label="iter", c="g")
axs[1, 1].set_title("rho01_real", fontsize=6)
plt.savefig("./" + str(nowday) + "/" + str(round) + ".png", dpi=256)
plt.figure(fig.number)
plt.close()

print_memory_usage()
