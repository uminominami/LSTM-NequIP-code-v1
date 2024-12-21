import numpy as np
import re_unit
import os
#from ase import Atoms
#from ase.visualize import view

def exe_mndo(nat, nstat, atom_sym, epot, grad, epotd, dcoup, coord, do_ml, lstm_on):
    f11 = open("./data_initialize/geom", "r")
    atmindex = []
    lines = f11.readlines()
    for i in range(0, nat):
        atmindex.append(int(  float(lines[i].split()[1]))    )
    f11.close()

    f12 = open("label", "w")
    for i in range(0, nat):
        f12.write(" ")
        f12.write(str(atmindex[i]))
        f12.write("\n")
    f12.close()

    f100 = open("geom.xyz", "w")
    f100.write("          ")
    f100.write(str(nat))
    f100.write("\n")
    f100.write(" ")
    f100.write("MNDO ANGSTROM")
    f100.write("\n")
    '''
    coord*=re_unit.au2ang
    atoms = Atoms('CCCCCCNNCCCCCCHHHHHHHHHH',
                  positions=coord)
    view(atoms)
    '''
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

    nat_text = str(nat).zfill(3)
    nstat_text = str(nstat)
    if do_ml != 2 or lstm_on == 0:
        os.system("chmod +x MNDO_EXTERNAL.sh")
        command = f"export NATOM={nat_text}; export NSTATES={nstat_text}; ./MNDO_EXTERNAL.sh"
    else:
        os.system("chmod +x MNDO_EXTERNAL_lstm.sh")
        command = f"export NATOM={nat_text}; export NSTATES={nstat_text}; ./MNDO_EXTERNAL_lstm.sh"

    os.system(command)

    print("mndo finished")

    f11 = open("FORCE_ELE.DAT", "r")
    f12 = open("POTENTIAL.DAT", "r")
    f13 = open("NACM.SS.DAT", "r")

    rawdata = f11.readlines()
    for i in range(0, nstat):
        for j in range(0, nat):
            dataline = rawdata[i * nat + j].split()
            for k in range(0, 3):
                grad[i, j, k] = np.float64(dataline[k])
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
        for j in range(i + 1, nstat):
            for k in range(0, nat):
                dataline = rawdata[k].split()
                for l in range(0, 3):
                    dcoup[i, j, k, l] = np.float64(dataline[l])
                    dcoup[j, i, k, l] = np.float64(dataline[l])
    f13.close()

    epot /=  re_unit.au2eV
    epotd /=  re_unit.au2eV
    grad *=  (re_unit.au2ang / re_unit.au2kcal)
    dcoup *=  (re_unit.au2ang / re_unit.au2kcal)

    for i in range(0, nstat):
        for j in range(0, nstat):
            for k in range(0, nat):
                for l in range(0, 3):
                    if i != j:
                        dcoup[i, j, k, l] = dcoup[i, j, k, l] / epotd[i, j]


    f20 = open(outfloder +"/{}grad.txt".format(numtick), "a")
    for i in range(0, nstat):  
        f20.write("@Molecular Gradient@ State {}\n".format(i))  
        for j in range(0, nat):  
            for k in range(0, 3):  
                f20.write("{:.8e}".format(grad[i, j, k]) + "  ")  
            f20.write("\n")
    f20.close()

    if (do_ml == 2 and lstm_on == 1):
        print("LSTM working and no NAC is needed!")
    else:
        print("LSTM still collecting NAC...")

    f21 = open(outfloder +"/{}nacv.txt".format(numtick), "a")
    for i in range(0, nstat):  
        for j in range(i + 1, nstat):  
            f21.write("@Non adiabatic Coupling Vector@ {} {}\n".format(i + 1, j + 1))  
            for k in range(0, nat):  
                for l in range(0, 3):  
                    f21.write("{:.8e}".format(dcoup[i, j, k, l]) + "  ")  
                f21.write("\n")  
    f21.close()

with open('numtick.txt', 'r') as file:  
    first_line = file.readline()  
    numbers = first_line.split()  
    numtick = int(numbers[0])  

filename = 'outname.txt'  
with open(filename, 'r') as file:  
    outfloder = file.readline().strip()   


