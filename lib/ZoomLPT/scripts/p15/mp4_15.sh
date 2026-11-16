#!/bin/bash
# P15 part 1: stream -> 1920x1080 H.264 MP4 (+ poster): render15.jl (Julia decode + composite, one frame per recorded tap) piped into encode15.py (colour map, overlays, ffmpeg).
#   mp4_15.sh <movie dir> <halo_track.csv> <out dir> [tag]      env: P15_EASE (0.7) FPS (24) LO (3.7) HI (5.9)
M=$1; T=$2; O=$3; TAG=${4:-p15}; mkdir -p $O; cd $(dirname $0)
PY=$HOME/.local/share/anaconda3/bin/python3
NF=$($PY -c "
import json; m=json.load(open('$M/manifest.json')); print(len(m['timeline']))")
P15_EASE=${P15_EASE:-0.7} $HOME/.juliaup/bin/julia --project=../../../BlockAMR/test render15.jl $M $T $O/$TAG.params.csv 1920 1080 - 2> $O/$TAG.render.log | \
  $PY encode15.py $O/$TAG.params.csv $O/$TAG.mp4 --fps ${FPS:-24} --lo ${LO:-3.7} --hi ${HI:-5.9} --N $NF --poster $O/${TAG}_poster.png 2> $O/$TAG.encode.log
