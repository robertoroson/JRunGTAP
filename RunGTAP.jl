# Backward-compatibility shim.
# This file exists so that existing code using `include("RunGTAP.jl")` keeps
# working. New code should use the package instead:
#   using JRunGTAP
cd(@__DIR__)
import Pkg
Pkg.activate(@__DIR__; io=devnull)
using JRunGTAP
