import time
from datetime import date
import numpy as np
import numpy
import matplotlib.pyplot as plt
import math

fig0, axs0 = plt.subplots(3, 5, figsize=(25, 14))
for round in range(0,15):
    y1 = []
    y2 = []
    y3 = []
    y4 = []
    f = open("./" + str("2024-10-24-r1") + "/model" + str(round) + ".txt", "r")
    lines = f.readlines()
    for line in lines[:4000]:
        y1.append([float(value) for value in line.split()])
    for line in lines[4000:8000]:
        y2.append([float(value) for value in line.split()])
    for line in lines[8000:12000]:
        y3.append([float(value) for value in line.split()])
    for line in lines[12000:16000]:
        y4.append([float(value) for value in line.split()])
    f.close()

    axs0[round//5,round%5].plot(y2[85:2000],c="g")
    axs0[round//5,round%5].plot(y4[85:2000],c="pink")
    axs0[round//5,round%5].set_title(str(round) )

plt.savefig("./" + "/y1_plots_example2"+".png",dpi=1024)
plt.savefig("./" + "/y1_plots_example2_lowdpi"+".png",dpi=128)
    