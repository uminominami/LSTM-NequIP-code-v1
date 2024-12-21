import random
import data


def banner():
    print("=========================================================")
    print("Multi-functional Surface Hopping Code")
    print("Version 0.1 with LSTM electronic propagator")
    print("Primitive Fortran90 code by TangDD on 12/26/2022 ")
    print("Transplant by ZZX on 03/21/2024 ")
    print("=========================================================")


# In primitive code we need to reset random number generater
# But maybe in Python we need not

# the data comes from data.py
def review_plan():
    print("Before taking action, we will review our plan:")
    print("---------------------------------------------------------")
    print("( Atom Number:                ,", data.natom, ")")
    print("( Singlet States:             ,", data.nstates, ")")
    print("( Total States:               ,", data.nstates, ")")
    print("( Starting State:             ,", data.nstates, ")")
    print("( Propagation Time:           ,", data.time, ")")
    print("( Propagation Step:           ,", data.nstep, ")")
    print("( Ab-Initio Provider:         , MOLCAS )")
    print("( Electronic Hamiltonian:     ,", data.hamiltonian_type, ")")
    print("( Re-Velocity  Method:        ,", data.do_revelocity, ")")
    print("( Following NAC Phase:        ,", data.do_reflect, ")")
    print("( Machine Learning:           ,", data.do_ml, ")")

def load_data_finish():
    print( "Coordinates and Velocities are generated, passing to main..." )
