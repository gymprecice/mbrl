#!/bin/sh
set -e -u
rm -f observations.txt
# export LD_LIBRARY_PATH=""; julia --sysimage darcysysimage.so --threads 1 darcysolver_11.jl ../../precice-config.xml > log.darcy 2>&1 &
export LD_LIBRARY_PATH=""; julia darcysolver_11.jl ../../precice-config.xml > log.darcy 2>&1 &
