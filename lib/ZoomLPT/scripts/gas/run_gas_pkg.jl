# Thin wrapper: julia -t 8 --project=<env with GasZoomRun> run_gas_pkg.jl <prep dir> <outdir> [MAXSTEPS=0] [TAG=run]
using GasZoomRun
GasZoomRun.main(GasZoomRun.RunConfig(ARGS))
