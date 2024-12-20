#!/bin/bash

# Driver for OM2/MRCI Energy & Gradient. Used in MM-SQC.
# Usage: ./<script> NATOM=<NATOM> NSTATES=<NSTATES> 

#DELETE FILES IF FOUND
rm -rf *.DAT

# Driver for OM2/MRCI Non-Diabatic Coupling. Used in MM-SQC.
# Usage: ./<script> NATOM=<NATOM> NSTATES=<NSTATES> 
NATOM_DECIMAL=$((10#$NATOM))  
NATOM=$NATOM_DECIMAL
# Remove previous files
rm -rf coupling

#CONSTRUCT INPUT FILE.
mkdir coupling
cp ./geom.xyz coupling
cd coupling

# awk -v natom="$NATOM" 'NR >= 3 && NR <= natom+2 {printf "%15.10lf 1 %15.10lf 1 %15.10lf 1\n", $2, $3, $4}' geom.xyz > 1.tmp
sed -n "3,$((NATOM+2))p" geom.xyz | gawk '{printf ("%15.10lf 1 %15.10lf 1 %15.10lf 1\n",$2,$3,$4)}' > 1.tmp
sed -e "s/VALUE/${NSTATES}/g" ../mndo_cmd_head.inp > mndo.inp
paste ../label 1.tmp > 2.tmp
cat 2.tmp ../mndo_cmd_tail.inp >> mndo.inp
rm 1.tmp 2.tmp

#RUNNING 
mndo99 < mndo.inp > mndo.log 
#

#EXTRACT NACM AND ENERGY FROM MNDO.LOG FILE. 
sed -n "/GRADIENTS (KCAL\/(MOL*/,+$((NATOM+4))p" mndo.log > nacm.tmp

#awk -v natom="$((NATOM+4))" '/GRADIENTS \(KCAL\/\(MOL\*ANGSTROM\)/ {start=NR} NR>=start && NR<=start+natom' mndo.log > nacm.tmp
#sed -i '1,24d' nacm.tmp

cp nacm.tmp backup.tmp

for NUM in $(seq 1 ${NSTATES})
do 
  sed -n "/State  ${NUM}, /,1p" mndo.log > energy.tmp
  gawk '{print $9}' energy.tmp > mndo.energy
  sed ""  mndo.energy >> ../POTENTIAL.DAT
  
  sed -n "1,$((NATOM+5))p" nacm.tmp > grad.${NUM}.tmp
  sed -i "1,4d" grad.${NUM}.tmp
  gawk '{printf ("%25.10lf%25.10lf%25.10lf\n",$6,$7,$8)}' grad.${NUM}.tmp >> grad.${NUM}
  sed -n "1,$((NATOM))p" grad.${NUM} >> ../FORCE_ELE.DAT  
  sed -i "1,$((NATOM+5))d" nacm.tmp
  
done

for NUM in $(seq 1 $((NSTATES*(NSTATES-1)/2)))
do 
  sed -n "1,$((NATOM+5))p" nacm.tmp > nacm.${NUM}.tmp
  sed -i "1,4d" nacm.${NUM}.tmp
  gawk '{printf ("%15.10lf %15.10lf %15.10lf \n",$6,$7,$8)}' nacm.${NUM}.tmp >> mndo.nacss.${NUM}
  sed "" mndo.nacss.${NUM} >> ../NACM.SS.DAT
  sed -i "1,$((NATOM+5))d" nacm.tmp 
done
cd ..

# Clean up
