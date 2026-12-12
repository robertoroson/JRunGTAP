module JRunGTAP

using SparseArrays, Printf, LinearAlgebra, Serialization, Statistics

# ── v6.2 infrastructure ───────────────────────────────────────────────────────
include("gtap_v62.jl")
include("gtap_pack.jl")
include("gtap_analytical.jl")
include("gtap_solver.jl")
include("load_gtapAgg3.jl")
include("gtap_names.jl")
include("gtap_euler.jl")

# ── v7 infrastructure ─────────────────────────────────────────────────────────
include("gtap_v7.jl")
include("gtap_names_v7.jl")
include("gtap_pack_v7.jl")
include("gtap_analytical_v7.jl")
include("gtap_jacobian_analytical_v7.jl")
include("gtap_euler_v7.jl")
include("load_gtapAgg3_v7.jl")

# ── Main solver and runner (defined in RunGTAP.jl source) ────────────────────
include("RunGTAP_core.jl")

# ── Public API ────────────────────────────────────────────────────────────────
export
    # Types
    Swap, Shock, GTAPExperiment, GTAPSolution, GTAPSolutionV7,
    # Data loading
    load_data, load_data_v7,
    # Experiment setup
    gtap_experiment, parse_config, resolve_config,
    # Solvers
    run_gtap, run_gtap_v7,
    # Results
    get_result, get_result_v7, show_results, export_results,
    gtap_derived_v62, gtap_derived_v7,
    # Interactive runner
    run_gtap_interactive

end # module
