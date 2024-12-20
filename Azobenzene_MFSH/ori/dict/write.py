def write_den(nstate, den):
    print("@current density matrix@")
    for i in range(0, int(nstate)):
        for k in range(0, int(nstate)):
            print("  >den( %d, %d)     %.10e   %.10e" % (i+1,k+1,den[i][k].real,den[i][k].imag) ) 


def write_current(current):
    print("@current state@", current+1)


def write_temp(temp):
    print("@current temperature@", temp * 3.157746, "K")


def write_coord(coord, nat, atom_sym):
    print("@molecular coordinate@")
    for i in range(0, nat):
        print(atom_sym[i].decode("utf-8"), "{:.8f}  {:.8f}  {:.8f}   ".format(coord[i][0], coord[i][1], coord[i][2]))

def write_temp(temp):
    print("@current temperature@", "{:.8f}".format(temp * 315774.6), "K")


def write_energy(ekin, epot, etot, nstate, current):
    print("@molecular energy@")
    print("kinetic      energy (a.u.) ", "{:.10f}".format(ekin))
    print("potential    energy (a.u.) ", "{:.10f}".format(epot[current]))
    print("total        energy (a.u.) ", "{:.10f}".format(etot))
    print("@adiabatic energy@")
    for i in range(0, nstate):
        print("potential    energy (a.u.) ", "{:.10f}".format(epot[i]))
    print("Delta        energy (kcal/mol) ", "{:.10f}".format((epot[1]-epot[0])*627.5030))

def write_veloc(veloc, nat, atom_sym):
    f21 = open(outfloder +"/{}velo.txt".format(numtick), "a")
    f21.write("@molecular velocity@\n")  
    for i in range(0, nat):  
        f21.write(atom_sym[i].decode("utf-8") + " {:.8e}  {:.8e}  {:.8e}   \n".format(veloc[i][0], veloc[i][1], veloc[i][2]))
    f21.close()

with open('numtick.txt', 'r') as file:  
    first_line = file.readline()  
    numbers = first_line.split()  
    numtick = int(numbers[0])  

filename = 'outname.txt'  
with open(filename, 'r') as file:  
    outfloder = file.readline().strip()   