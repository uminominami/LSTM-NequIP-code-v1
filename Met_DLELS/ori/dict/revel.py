import math
import sys
def fssh_revel(natom,vel,ene1,ene2,ekin):
    factor=(ene1-ene2)/ekin+1.0
    if (factor < 0) :
        print( "error in velocity rescaling !" )
        sys.exit(10)
    vel *=  math.sqrt(factor)