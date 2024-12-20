import numpy as np
import grad
import initialize
import data
import re_unit
import write
import cal_math
import prop_elec

initialize.banner()
initialize.review_plan()
initialize.load_data_finish()

print("Initial Condition:")
write.write_den(data.nstates, data.den_i)
write.write_current(data.start - 1)
print("Initial coefficients generated, passing to main...")
print("---------------------------------------------------------")
print("All Clear, passing to MD module")
print("---------------------------------------------------------")
###############################################################################
f20 = open("./data_temp/path.xyz", "w")
f30 = open("./data_temp/path.pop", "w")
f40 = open("./data_temp/path.state", "w")
# data.do_ml = 2 # 1 means off       2 means on
# data.do_dp = 2 # 1 means off       2 means on
current = data.start - 1
lstm_on = 0

if(data.do_ml==2):
    import LSTMnet
if (data.do_dp == 2):
    import external_dpmd
if (data.do_dp == 3):
    import external_nequip

    
if(data.Electronexe==3):
    import external_molcas
    external_molcas.exe_molcas(data.natom, data.nstates, data.atom, data.epot, data.g_i, data.epotd, data.dc,
                               data.coord_i, data.do_ml, lstm_on=0)
if(data.Electronexe==2):
    import external_mndo
    external_mndo.exe_mndo(data.natom, data.nstates, data.atom, data.epot, data.g_i, data.epotd, data.dc,
                               data.coord_i, data.do_ml, lstm_on=0)
print("exe calc initial energy")

ekin = cal_math.kine(data.natom, data.vel_i, data.mass)
etotal = ekin + data.epot[current]
tem = 2 * ekin / (3 * data.natom - 6)
print("Starting run at:")
write.write_coord(data.coord_i, data.natom, data.atom)
write.write_veloc(data.vel_i, data.natom, data.atom)
write.write_temp(tem)
write.write_den(data.nstates, data.den_i)
write.write_current(current)
write.write_energy(ekin, data.epot, etotal, data.nstates, current)
f20.write(str(data.natom))
f20.write("\n")
for i in range(0, data.natom):
    f20.write(str((data.atom[i]).decode("utf-8")))
    f20.write("   ")
    f20.write(str(data.coord_i[i][0] * re_unit.au2ang))
    f20.write("   ")
    f20.write(str(data.coord_i[i][1] * re_unit.au2ang))
    f20.write("   ")
    f20.write(str(data.coord_i[i][2] * re_unit.au2ang))
    f20.write("\n")
f30.write(str(current))
f30.write("\n")
f40.write(str(format(data.epot_n[0], ".8f")))
f40.write("   ")
f40.write(str(format(data.epot_n[1], ".8f")))
f40.write("\n")

if (data.do_ml == 2):
    print("Initialing LSTM, do a test:")
    lstm_input = np.zeros((32, 7))
    lstm_input_coor_desc = np.zeros((32, data.natom, 42))
    lstm_input_velo_desc = np.zeros((32, data.natom, 42))
    LSTMnet.build_lstm_input(data.natom, data.nstates, data.coord_i, data.vel_i, data.den_i, data.epot, data.g_i,
                             1, 0, current, lstm_input, lstm_input_coor_desc, lstm_input_velo_desc)
    lstm_input = np.roll(lstm_input, -1, axis=0)
    lstm_input_coor_desc = np.roll(lstm_input_coor_desc, -1, axis=0)
    lstm_input_velo_desc = np.roll(lstm_input_velo_desc, -1, axis=0)
    print("Printing a sample LSTM input:")
    for i in range(0, 32):
        for j in range(0, 7):
            print(lstm_input[i][j], "    ", end="")
        print("")
print("Now we can start the loop.")
###############################################################################
for loop in range(0, data.nstep):  ## data.nstep
    print("._______________________________________________________________.")
    print("|                                                               |")
    print(" this is MFSH MD. run step:  ", loop + 1)
    if (data.do_ml == 2):
        if (loop >= 32):
            lstm_on = 1
            print(">>LSTM: Now Running<<")
    grad.mfsh_grad_nuc(data.natom, data.nstates, data.mass, data.f_i, data.coord_i, data.g_i, current)
    grad.mfsh_prop_nuc(data.natom, data.nstates, data.timestep, data.mass, data.f_i, data.coord_i, data.coord_n,
                       data.vel_i, current)
    if(data.do_dp==2 and lstm_on == 1):
        external_dpmd.dpmd(data.natom, data.nstates,  data.epot_n, data.g_n, data.epotd_n,
                            data.coord_n, data.do_ml, lstm_on, data.do_dp)
        print("dpmd and LSTM running")
    if(data.do_dp==3 and lstm_on == 1):
        external_nequip.nequip(data.natom, data.nstates,  data.epot_n, data.g_n, data.epotd_n,
                            data.coord_n, data.do_ml, lstm_on, data.do_dp)
        print("NequIP and LSTM running")
    else:
        if(data.Electronexe==3):
            external_molcas.exe_molcas(data.natom, data.nstates, data.atom, data.epot_n, data.g_n, data.epotd_n, data.dc_n,
                                   data.coord_n, data.do_ml, lstm_on)
            print("MOLCAS calc running")
            if(data.do_dp==2  ):
                external_dpmd.dpmd(data.natom, data.nstates,  data.epot_n, data.g_n, data.epotd_n,
                            data.coord_n, data.do_ml, lstm_on, data.do_dp)
            if(data.do_dp==3  ):
                external_nequip.nequip(data.natom, data.nstates,  data.epot_n, data.g_n, data.epotd_n,
                            data.coord_n, data.do_ml, lstm_on, data.do_dp)
        if(data.Electronexe==2):
            external_mndo.exe_mndo(data.natom, data.nstates, data.atom, data.epot_n, data.g_n, data.epotd_n, data.dc_n,
                                   data.coord_n, data.do_ml, lstm_on)
            print("MNDO calc running")
            if(data.do_dp==2  ):
                external_dpmd.dpmd(data.natom, data.nstates,  data.epot_n, data.g_n, data.epotd_n,
                            data.coord_n, data.do_ml, lstm_on, data.do_dp)
            if(data.do_dp==3  ):
                external_nequip.nequip(data.natom, data.nstates,  data.epot_n, data.g_n, data.epotd_n,
                            data.coord_n, data.do_ml, lstm_on, data.do_dp)
    if (data.do_phase>1):
        grad.phase_correction_classic(data.natom,data.nstates,data.dc,data.dc_n)
        
    grad.mfsh_grad_nuc(data.natom, data.nstates, data.mass, data.f_n, data.coord_n, data.g_n, current)
    grad.mfsh_prop_vel(data.natom, data.nstates, data.timestep, data.mass, data.f_i, data.f_n, data.vel_i, data.vel_n,
                       current)

    if (data.do_ml == 2):
        if (lstm_on == 0):
            current = prop_elec.mfsh_prop_elec(data.natom, data.nstates, data.nsubstep, data.timestep, data.mass,
                                               data.den_i,
                                               data.dc, data.dc_n, data.epot, data.epot_n, data.vel_i, data.vel_n,
                                               data.f_i,
                                               data.f_n, current)
        else:
            current = LSTMnet.LSTM_workout(data.natom, data.nstates,  data.mass,
                                           data.den_i,
                                           data.epot, data.epot_n, data.vel_i, data.vel_n,
                                           data.f_i,
                                           data.f_n, current, lstm_input, lstm_input_coor_desc, lstm_input_velo_desc)
        LSTMnet.build_lstm_input(data.natom, data.nstates, data.coord_n, data.vel_n, data.den_i, data.epot_n, data.g_n,
                                 loop, 0, current, lstm_input, lstm_input_coor_desc, lstm_input_velo_desc)
        lstm_input = np.roll(lstm_input, -1, axis=0)
        lstm_input_coor_desc = np.roll(lstm_input_coor_desc, -1, axis=0)
        lstm_input_velo_desc = np.roll(lstm_input_velo_desc, -1, axis=0)
    else:
        current = prop_elec.mfsh_prop_elec(data.natom, data.nstates, data.nsubstep, data.timestep, data.mass,
                                           data.den_i,
                                           data.dc, data.dc_n, data.epot, data.epot_n, data.vel_i, data.vel_n, data.f_i,
                                           data.f_n, current)

    ekin = cal_math.kine(data.natom, data.vel_n, data.mass)
    etotal = ekin + data.epot_n[current]
    tem = 2 * ekin / (3 * data.natom - 6)
    write.write_coord(data.coord_n, data.natom, data.atom)
    write.write_veloc(data.vel_n, data.natom, data.atom)
    write.write_temp(tem)
    write.write_den(data.nstates, data.den_i)
    write.write_current(current)
    write.write_energy(ekin, data.epot_n, etotal, data.nstates, current)
    f20.write(str(data.natom))
    f20.write("\n")
    for i in range(0, data.natom):
        f20.write(str((data.atom[i]).decode("utf-8")))
        f20.write("   ")
        f20.write(str(data.coord_i[i][0] * re_unit.au2ang))
        f20.write("   ")
        f20.write(str(data.coord_i[i][1] * re_unit.au2ang))
        f20.write("   ")
        f20.write(str(data.coord_i[i][2] * re_unit.au2ang))
        f20.write("\n")
    f30.write(str(current))
    f30.write("\n")
    f40.write(str(format(data.epot_n[0], ".8f")))
    f40.write("   ")
    f40.write(str(format(data.epot_n[1], ".8f")))
    f40.write("\n")

    data.coord_i[:] = data.coord_n
    data.vel_i[:] = data.vel_n
    data.g_i[:] = data.g_n
    data.f_i[:] = data.f_n
    data.dc[:] = data.dc_n
    data.epot[:] = data.epot_n
    print("|_______________________________________________________________|")

print("***********************************************************************************************  ")
###############################################################################
print("Fin!")
f20.close()
f30.close()
f40.close()
write.write_den(data.nstates, data.den_i)
write.write_current(current)
initialize.banner()
