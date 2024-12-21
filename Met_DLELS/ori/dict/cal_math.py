def kine(natom,Vel,mass):
    Ekin = 0.0
    for i in range(0,natom):
        Ekin = Ekin + 0.5 * ( Vel[i][0]**2 + Vel[i][1] ** 2 + Vel[i][2] ** 2 ) * mass[i]
    return Ekin

