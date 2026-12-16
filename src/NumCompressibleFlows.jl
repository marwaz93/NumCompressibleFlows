module NumCompressibleFlows

using ExtendableFEM
using ExtendableGrids
using Triangulate
import TetGen
using SimplexGridFactory
using GridVisualize
using Symbolics: Symbolics, @variables, build_function
using LinearAlgebra
#using Test #hide
using DrWatson
using UnicodePlots
using Term
using Plots
using LaTeXStrings
using Latexify
using Colors
using ColorTypes
using LinearSolve

# global Symbolics variables for definition of exact solutions
@variables x y z t

include("problem_definitions.jl")
export TestVelocity, P7VortexVelocity, ZeroVelocity, ConstantVelocity, LinearVelocity, RigidBodyRotation, P11VortexVelocity, EthierSteinmanVelocity, TaylorGreenVelocity
export is_vector_stream, vector_streamfunction, ethier_steinman_velocity, ethier_steinman_potential
export TestDensity, ConstantDensity, ExponentialDensity, LinearDensity, ExponentialDensityRBR, ExponentialDensityRBR2, ExponentialZDensity
export EOSType, IdealGasLaw, PowerLaw, gamma
export ConvectionType, NoConvection, StandardConvection, OseenConvection, RotationForm, KarperConvection, NewConvection
export UpwindType, StandardUpwind, PointwiseUpwind
export CoriolisType, NoCoriolis, BetaPlaneApproximation
export GridFamily, Mountain2D, UnitSquare, UnstructuredUnitSquare, UniformUnitSquare
export UnitCircle, UnstructuredUnitCircle
export UnitCube, UnstructuredUnitCube, dim
export inflow_regions, outflow_regions, wall_regions
export grid
export prepare_data, run_single
export default_args, load_data, run_incompressible!


include("utilities.jl")

include("kernels.jl")
export stab_kernel!
export kernel_continuity!
export kernel_upwind!, kernel_upwind2!, kernel_upwind_convection!, kernel_upwind_convection_bdry!
export kernel_upwind_newconvection!, kernel_upwind_newconvection_bdry!
export exact_error!, exact_error_incompressible!
export standard_gravity!
export energy_kernel!
export density_jump_stab_kernel!, velocity_jump_stab_kernel!
export eos!
export kernel_standardconvection_linearoperator!, kernel_standardconvection_incompressible_linearoperator!
export kernel_rotationform_linearoperator!, kernel_new_rotationform_linearoperator!
export kernel_rotationform_bernoulli_jump!
export kernel_oseenconvection!
export kernel_coriolis_linearoperator!
export kernel_inflow!
export kernel_outflow!
export multiply_h_bilinear!, multiply_h_linear!
export stokes_kernel!
export div_projection!


include("compressible_stokes.jl")

include("postprocessing.jl")
export compute_errors!

include("plotting.jl")
export CONV_QUANTITIES, DEFAULT_QUANTITIES, DEFAULT_SWEEP_QUANTITIES
export SWEEP_CHOICES, set_sweep_choices!, reset_sweep_choices!
export setup_pipeline!, log_ticks, conv_value, resolve_quantities, short_name
export plot_single, plot_convergencehistory, plot_parameter_study

## problem: loading and saving grids leads to ElementGeometries -> DataType conversion (by DrWarson/JLD2?) which has to be reverted
## after loading (until this is fixed ina more elegant way)
function repair_grid!(xgrid::ExtendableGrid)
    xgrid[CellGeometries] = VectorOfConstants{ElementGeometries, Int}(xgrid.components[CellGeometries][1], num_cells(xgrid))
    xgrid[FaceGeometries] = VectorOfConstants{ElementGeometries, Int}(xgrid.components[FaceGeometries][1], length(xgrid.components[FaceGeometries]))
    xgrid[BFaceGeometries] = VectorOfConstants{ElementGeometries, Int}(xgrid.components[BFaceGeometries][1], length(xgrid.components[BFaceGeometries]))

    xgrid[UniqueCellGeometries] = Vector{ElementGeometries}([xgrid.components[CellGeometries][1]])
    xgrid[UniqueFaceGeometries] = Vector{ElementGeometries}([xgrid.components[FaceGeometries][1]])
    return xgrid[UniqueBFaceGeometries] = Vector{ElementGeometries}([xgrid.components[BFaceGeometries][1]])
end
export repair_grid!

end # module NumCompressibleFlows
