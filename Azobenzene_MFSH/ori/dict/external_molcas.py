import numpy as np
import re_unit
import os

def exe_molcas(nat, nstat, atom_sym, epot, grad, epotd, dcoup, coord, do_ml, lstm_on ):
    f100 = open("MOLCAS.XYZ", "w")
    f100.write("          ")
    f100.write(str(nat))
    f100.write("\n")
    f100.write(" ")
    f100.write("ANGSTROM")
    f100.write("\n")
    for i in range(0, nat):
        f100.write("   ")
        f100.write(str(atom_sym[i].decode("utf-8")))
        f100.write("   ")
        f100.write(str(format(coord[i][0] * re_unit.au2ang, ".8f")))
        f100.write("   ")
        f100.write(str(format(coord[i][1] * re_unit.au2ang, ".8f")))
        f100.write("   ")
        f100.write(str(format(coord[i][2] * re_unit.au2ang, ".8f")))
        f100.write("\n")
    f100.close()
    if (do_ml != 2 or lstm_on == 0):
        os.system("chmod +x mfsh_molcas.external")
        os.system("./mfsh_molcas.external")
    else:
        os.system("chmod +x mfsh_molcas_lstm.external")
        os.system("./mfsh_molcas_lstm.external")

    f11 = open("GRADIENT", "r")
    f12 = open("ENERGY", "r")
    f13 = open("NACM.SS", "r")

    rawdata = f11.readlines()
    for i in range(0, nstat):
        for j in range(0, nat):
            dataline = rawdata[i * nat + j].split()
            for k in range(0, 3):
                grad[i][j][k] = np.float64(dataline[k])
    f11.close()


    rawdata = f12.readlines()
    for i in range(0, nstat):
        dataline = rawdata[i].split()
        epot[i] = np.float64(dataline[0])
    f12.close()
    for i in range(0, nstat):
        for j in range(0, nstat):
            epotd[i][j] = np.float64(epot[i] - epot[j])

    rawdata = f13.readlines()
    for i in range(0, nstat):
        for j in range(i+1, nstat):
            for k in range(0, nat):
                dataline = rawdata[k].split()
                for l in range(0,3):
                    dcoup[i][j][k][l] = np.float64(dataline[l])
                    dcoup[j][i][k][l] = -1*np.float64(dataline[l])
    f13.close()

    for i in range(0, nstat):
        print("@Molecular Gradient@ State ",i)
        for j in range(0, nat):
            for k in range(0, 3):
                print( "{:.8e}".format(grad[i][j][k]) ,end="  " )
            print("")
    if (do_ml == 2 and lstm_on == 1):
        print( "LSTM working and no NAC is needed!" )
    else:
        print( "LSTM still collecting NAC..." )
    for i in range(0, nstat):
        for j in range(i+1, nstat):
            print( "@Non adiabatic Coupling Vector@ ",i+1,j+1)
            for k in range(0, nat):
                for l in range(0,3):
                    print( "{:.8e}".format(dcoup[i][j][k][l]) ,end="  ")
                print("")
