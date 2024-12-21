import numpy as np
import re_unit
import shutil  
import os  
  
# load settings file
f1 = open("./data_initialize/control.mfsh")
rawdata = f1.readlines()
f1.close()
# range could be smaller to accelerate, but it is not necessary
for i in range( 0, len( rawdata ) ):
    dataline = rawdata[i].split()
    # read first part
    if( len(dataline)>=1 ):
        if( dataline[0]=="exec=" ):
            Electronexe = int(dataline[1])
        if (dataline[0] =="natom="):
            natom = int(dataline[1])
        if( dataline[0]=="nstates=" ):
            nstates = int(dataline[1])
        if( dataline[0]=="start=" ):
            start = int(dataline[1])
        if( dataline[0]=="time=" ):
            time = float(dataline[1])
        if( dataline[0]=="nstep=" ):
            nstep = int(dataline[1])
        if( dataline[0]=="nsubstep=" ):
            nsubstep = int(dataline[1])
        if( dataline[0]=="restart=" ):
            restart = int(dataline[1])
    # read seconde part
    if( len(dataline)>=1 ):
        if( dataline[0]=="hamiltonian_type=" ):
            hamiltonian_type = int(dataline[1])
        if (dataline[0] =="do_decoherence="):
            do_decoherence = int(dataline[1])
        if( dataline[0]=="do_revelocity=" ):
            do_revelocity = int(dataline[1])
        if( dataline[0]=="do_reflect=" ):
            do_reflect = int(dataline[1])
        if (dataline[0] == "do_phase="):
            do_phase = int(dataline[1])
        if (dataline[0] == "do_ml="):
            do_ml = int(dataline[1])
        if (dataline[0] == "do_dp="):
            do_dp = int(dataline[1])
# build various parameters
timestep = np.float64( time*(1.0e5)/(2.418884326505*nstep)  )
mass = np.zeros(( int( natom) ) , dtype=np.float64)
atom = np.chararray( int(natom)  )
charge = np.zeros(( int( natom) ) , dtype=np.float64)
coord_i = np.zeros(( int( natom),3 ) , dtype=np.float64)
coord_n = np.zeros(( int( natom),3 ) , dtype=np.float64)
vel_i = np.zeros(( int( natom),3 ) , dtype=np.float64)
vel_n = np.zeros(( int( natom),3 ) , dtype=np.float64)
den_i = np.zeros(( int( nstates),int( nstates) ) , dtype=np.complex128)
den_i[start-1][start-1]= np.complex128(1.0+0.0j)
den_n = np.zeros(( int( nstates),int( nstates) ) , dtype=np.complex128)
epot = np.zeros(( int( nstates) ) , dtype=np.float64)
epotd = np.zeros(( int( nstates) ,int(nstates) ) , dtype=np.float64)
epot_n = np.zeros(( int( nstates) ) , dtype=np.float64)
epotd_n = np.zeros(( int( nstates) ,int(nstates) ) , dtype=np.float64)
g_i  = np.zeros(( int( nstates),int( natom) ,3 ) , dtype=np.float64)
g_n  = np.zeros(( int( nstates),int( natom) ,3 ) , dtype=np.float64)
dc_n  = np.zeros(( int( nstates), int(nstates), int( natom) ,3 ) , dtype=np.float64)
dc  = np.zeros(( int( nstates), int(nstates), int( natom) ,3 ) , dtype=np.float64)
d_n  = np.zeros(( int( nstates), int(nstates), int( natom) ,3 ) , dtype=np.float64)
f_i  = np.zeros(( int( nstates),int( natom) ,3 ) , dtype=np.float64)
f_n  = np.zeros(( int( nstates),int( natom) ,3 ) , dtype=np.float64)

# read start parameters
f2 = open( "./data_initialize/geom" )
rawdata = f2.readlines()
f2.close()
for i in range( 0, len( rawdata ) ):
    dataline = rawdata[i].split()
    atom[i] = str( dataline[0]  )
    charge[i] = np.float64(dataline[1])
    coord_i[i][0] = np.float64(dataline[2])
    coord_i[i][1] = np.float64(dataline[3])
    coord_i[i][2] = np.float64(dataline[4])
    mass[i] = np.float64(dataline[5])
mass *= re_unit.amu2au
# read start parameters
f3 = open( "./data_initialize/veloc" )
rawdata = f3.readlines()
f3.close()
for i in range( 0, len( rawdata ) ):
    dataline = rawdata[i].split()
    vel_i[i][0] = np.float64(dataline[0])
    vel_i[i][1] = np.float64(dataline[1])
    vel_i[i][2] = np.float64(dataline[2])


current_directory = os.getcwd()  
if( Electronexe == 2 ):
    source_directory = os.path.join(current_directory, 'mndo_file')  
if( Electronexe == 3 ):
    source_directory = os.path.join(current_directory, 'molcas_file')  
if os.path.exists(source_directory):  
    target_directory = current_directory  
    for item in os.listdir(source_directory):  
        source_path = os.path.join(source_directory, item)  
        target_path = os.path.join(target_directory, item)  
        if os.path.isdir(source_path):  
            shutil.copytree(source_path, target_path)  
        else:  
            shutil.copy2(source_path, target_path)  
    print("复制完成")  
else:  
    print("电子结构计算文件目录不存在,错误")
    exit(0)