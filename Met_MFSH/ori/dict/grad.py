import numpy as np


def mfsh_grad_nuc(natom, nstates, mass, force, coord, grad, current):
    for i in range(0, nstates):
        for j in range(0, natom):
            for k in range(0, 3):
                force[i][j][k] = -grad[i][j][k]


def mfsh_prop_nuc(natom, nstates, timestep, mass, force, coord, coord_n, vel, current):
    print("prop position using Velocity-Verlet Algorithm")
    for i in range(0, natom):
        for j in range(0, 3):
            coord_n[i][j] = coord[i][j] + vel[i][j] * timestep + 0.5 * force[current][i][j] * timestep * timestep / mass[i]


def mfsh_prop_vel(natom, nstates, timestep, mass, force, force_n, vel, vel_n, current):
    for i in range(0, natom):
        for j in range(0, 3):
            vel_n[i][j] = vel[i][j] + 0.5 * (force[current][i][j] + force_n[current][i][j]) * timestep / mass[i]


def dot_nacv_vel(natom, nacv, vel):
    nacv_vel = 0.0
    for i in range(0,natom):
        for k in range(0,3):
            nacv_vel = nacv_vel + nacv[i][k] * vel[i][k]
    return nacv_vel


def mfsh_grad_elec(natom, nstate, dcoup, den, veloc, elec_grad, energy):
    for i in range(0, nstate):
        for k in range(0, nstate):
            elec_grad[i][k] = -1 * den[i][k] * (energy[i] - energy[k]) * 1j
            for l in range(0, nstate):
                elec_grad[i][k] = (   elec_grad[i][k]
                                      - (den[l][k] * dot_nacv_vel(natom, dcoup[i][l], veloc)
                                      - den[i][l] * dot_nacv_vel(natom,dcoup[l][k],veloc))  )


def phase_correction_classic(natom, nstates, nacv, nacv_n):  
    for i in range(nstates):  
        for j in range(nstates):  
            dot_nacv = np.dot(nacv[i, j].ravel(), nacv_n[i, j].ravel())  
            if dot_nacv < 0:  
                nacv_n[i, j] = -nacv_n[i, j]  
                print("Trigger Phase Correction....Fin")