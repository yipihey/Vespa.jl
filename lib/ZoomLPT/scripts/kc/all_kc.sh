#!/bin/bash
H=$(dirname $0); for p in "k049 0.049" "k098 0.098" "k196 0.196" "knone none"; do set -- $p; $H/run_kc.sh $1 $2; done
