#!/bin/bash
# P16: level-26 stream -> 1920x1080 H.264 MP4 + poster at the 1e6 Msun crossing (+ <=1280 px JPEG for iOS), with the P15 renderer/encoder.
#   mp4_16.sh <movie dir> <halo_track.csv> <out dir> <z_cross> [tag=p16_level26]      env: P15_EASE (0.7) FPS (24) LO (3.7) HI (5.9)
M=$1; T=$2; O=$3; ZC=$4; TAG=${5:-p16_level26}; mkdir -p $O; cd $(dirname $0)/../p15
PY=$HOME/.local/share/anaconda3/bin/python3
NF=$($PY -c "import json; m=json.load(open('$M/manifest.json')); print(len(m['timeline']))")
P15_EASE=${P15_EASE:-0.7} $HOME/.juliaup/bin/julia -t 8 --project=../../../BlockAMR/test render15.jl $M $T $O/$TAG.params.csv 1920 1080 - 2> $O/$TAG.render.log | \
  $PY encode15.py $O/$TAG.params.csv $O/$TAG.mp4 --fps ${FPS:-24} --lo ${LO:-3.7} --hi ${HI:-5.9} --N $NF --poster $O/${TAG}_poster.png --poster_z $ZC \
    --title "3-sigma 10^6 Msun minihalo, dark matter: BlockAMR hybrid zoom in a 16384 Mpc/h PANPHASIA universe (1.85 Msun particles, level 26)" 2> $O/$TAG.encode.log
$PY -c "
from PIL import Image; im=Image.open('$O/${TAG}_poster.png').convert('RGB'); im.thumbnail((1280,1280)); im.save('$O/${TAG}_poster.jpg', quality=88)"
ls -la $O
