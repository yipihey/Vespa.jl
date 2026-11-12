# device-memory peak sampler (NVML, whole-GPU used memory; subtract the baseline taken after CUDA init)
using CUDA
mutable struct GpuMon; peak::Int; base::Int; run::Bool; task::Task; end
function startmon(; dt=0.05)
    dev = CUDA.NVML.Device(0); CUDA.zeros(Float32, 1); base = Int(CUDA.NVML.memory_info(dev).used)
    m = GpuMon(base, base, true, Task(() -> nothing))
    m.task = Threads.@spawn while m.run
        u = Int(CUDA.NVML.memory_info(dev).used); u > m.peak && (m.peak = u); sleep(dt)
    end
    return m
end
stopmon(m) = (m.run = false; wait(m.task); (m.peak - m.base) / 2^30)
