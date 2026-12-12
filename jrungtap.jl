# Backward-compatibility shim — identical to RunGTAP.jl.
# New code should use the package instead:
#   using JRunGTAP
cd(@__DIR__)
import Pkg
Pkg.activate(@__DIR__; io=devnull)
using JRunGTAP
