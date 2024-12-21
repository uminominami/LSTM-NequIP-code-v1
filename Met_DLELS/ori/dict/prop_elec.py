import numpy as np
import grad
import fssh_judge
import copy

def mfsh_prop_elec(natom, nstate, nsubstep, timestep, mass, den, dcoup, dcoup_n, energy, energy_n, vel, vel_n, force,
                   force_n, current):
    dt = timestep / nsubstep
    prob = np.zeros((int(nstate)), dtype=np.float64)
    temprob_t = np.zeros((int(nstate)), dtype=np.float64)
    temprob_t_dt = np.zeros((int(nstate)), dtype=np.float64)
    hamiltonian_type = 1
    do_decoherence = 1
    egrad1 = np.zeros((int(nstate), int(nstate)), dtype=np.complex64)
    egrad2 = np.zeros((int(nstate), int(nstate)), dtype=np.complex64)
    egrad3 = np.zeros((int(nstate), int(nstate)), dtype=np.complex64)
    egrad4 = np.zeros((int(nstate), int(nstate)), dtype=np.complex64)
    for nstep in range(0, nsubstep):
        #######################################################################
        vel_now =  vel + (nstep) * (vel_n - vel) / nsubstep 
        energy_now = energy + (nstep) * (energy_n - energy) / nsubstep  
        dcoup_now =dcoup + (nstep) * (dcoup_n - dcoup) / nsubstep
        vel_last = vel_now
        dcoup_last = dcoup_now
        den_last = den
        if (hamiltonian_type == 1):
            grad.mfsh_grad_elec(natom, nstate, dcoup_now, den, vel_now, egrad1, energy_now)
        ########################################################################
        vel_now = vel + (nstep + 0.5) * (vel_n - vel) / nsubstep
        energy_now = energy + (nstep + 0.5) * (energy_n - energy) / nsubstep
        dcoup_now = dcoup + (nstep + 0.5) * (dcoup_n - dcoup) / nsubstep
        if (hamiltonian_type == 1):
            grad.mfsh_grad_elec(natom, nstate, dcoup_now, den + egrad1 * dt / 2, vel_now, egrad2, energy_now)
        ########################################################################
        vel_now = vel + (nstep + 0.5) * (vel_n - vel) / nsubstep
        energy_now = energy + (nstep + 0.5) * (energy_n - energy) / nsubstep
        dcoup_now = dcoup + (nstep + 0.5) * (dcoup_n - dcoup) / nsubstep
        if (hamiltonian_type == 1):
            grad.mfsh_grad_elec(natom, nstate, dcoup_now, den + egrad2 * dt / 2, vel_now, egrad3, energy_now)
        ########################################################################
        vel_now = vel + (nstep+1) * (vel_n - vel) / nsubstep
        energy_now = energy + (nstep+1) * (energy_n - energy) / nsubstep
        dcoup_now = dcoup + (nstep+1) * (dcoup_n - dcoup) / nsubstep
        if (hamiltonian_type == 1):
            grad.mfsh_grad_elec(natom, nstate, dcoup_now, den + egrad3 * dt, vel_now, egrad4, energy_now)
        for i in range(0,nstate):
            for j in range(0,nstate):
                den[i][j]= den[i][j] + dt * (egrad1[i][j] + 2 * egrad2[i][j] + 2 * egrad3[i][j] + egrad4[i][j]) / 6
                
        if (do_decoherence == 1):
            pass

        for i in range(0, nstate):
            if (i == current):
                prob[i] = 0.0
            else:
                temprob_t[i] = (np.real(grad.dot_nacv_vel(natom, dcoup_last[current][i], vel_last)
                                        * np.conj(den_last[current][i]))
                                / np.real(den_last[current][current])     )
                temprob_t_dt[i] = (np.real(grad.dot_nacv_vel(natom, dcoup_now[current][i], vel_now)
                                           * np.conj(den[current][i]))
                                   / np.real(den[current][current]))
                prob[i] = prob[i] + (temprob_t[i] + temprob_t_dt[i]) * dt
    current = fssh_judge.hopping_judge(natom, nstate, energy_n, mass, vel_n, dcoup_n, force_n, current, prob)
    return current
