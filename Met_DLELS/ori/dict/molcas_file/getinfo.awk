BEGIN{
	Gi=0
	Ni=0
	NS # number of singlet states from input
	NT # number of triplet states from input
	NAtoms # number of atoms from input
}
/RASSCF root number/{
	printf("%20.8lf\n",$8) > "ENERGY"
}
/Molecular gradients/{
#    print $0
	for(trashLine=1;trashLine<=7;trashLine++) getline
	for(i=1;i<=NAtoms;i++){
		getline
		printf("%20.8lf%20.8lf%20.8lf\n",$2,$3,$4) > "GRADIENT"
	}
}
/Total derivative coupling/{
#    print $0
	Ni++
	if(Ni<=(NS*(NS-1)/2)) SPIN="SS"
	else SPIN="TT"
	for(trashLine=1;trashLine<=7;trashLine++) getline
	for(i=1;i<=NAtoms;i++){
		getline
		printf("%20.8lf%20.8lf%20.8lf\n",$2,$3,$4) > "NACM."SPIN
	}
}
#/Spin-orbit section/{
#	count=0
#	for(trashLine=1;trashLine<=11;trashLine++) getline
#    while($1~/^[0-9]+$/){
#    	SOCraw[$1,$4]=$9
##    	printf("SOCraw[%d,%d]=%20.8lf\n",$1,$4,$9)
#    	getline
#	}
#}

#END{
#	for(s=1;s<=NS;s++){
#		for(t=1;t<=NT;t++){
#			SOC[t,s]=sqrt(SOCraw[NS+3*t-2,s]^2/3+SOCraw[NS+3*t-1,s]^2/3+SOCraw[NS+3*t-0,s]^2/3)*0.000004556335
#			printf("%20.8lf\n",SOC[t,s]) > "SOC.ST"
#		}
#	}
#}
