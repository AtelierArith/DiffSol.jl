//! Julia-facing facade over [`diffsol_c`], bound with RustCall.jl.
//!
//! This crate plays the same role for Julia that `pydiffsol` plays for
//! Python: it keeps `diffsol-c`'s runtime-typed solver behind a small,
//! C-ABI-friendly surface.  Only primitive values, borrowed `&[f64]` slices
//! and opaque `#[julia]` handles cross the boundary:
//!
//! * [`Ode`] owns a JIT-compiled problem and exposes metadata, tolerances and
//!   the various solve entry points.
//! * [`Solution`] owns the result of a solve.  Arrays are copied into
//!   caller-provided `&mut [f64]` buffers (column-major), so no Rust-owned
//!   memory outlives the call.
//!
//! Enum-like options are passed as strings and validated here, which keeps a
//! single source of truth for the accepted names.

use diffsol_c::{
    AdjointCheckpointWrapper, FromHostArray, HostArray, InitialConditionSolverOptions as CInitOptions,
    JitBackendType, LinearSolverType, MatrixType, OdeSolverOptions as COdeSolverOptions,
    OdeSolverType, OdeWrapper, ScalarType, SolutionWrapper,
};
use rustcall_julia_macros::julia;

fn to_error(err: impl std::fmt::Display) -> String {
    err.to_string()
}

// ---------------------------------------------------------------------------
// Option parsing
// ---------------------------------------------------------------------------

fn parse_scalar_type(value: &str) -> Result<ScalarType, String> {
    match value {
        "" | "f64" => Ok(ScalarType::F64),
        "f32" => Ok(ScalarType::F32),
        other => Err(format!(
            "unknown scalar type `{other}` (expected \"f32\" or \"f64\")"
        )),
    }
}

fn scalar_type_name(value: ScalarType) -> &'static str {
    match value {
        ScalarType::F32 => "f32",
        ScalarType::F64 => "f64",
    }
}

fn parse_matrix_type(value: &str) -> Result<MatrixType, String> {
    match value {
        "" | "nalgebra_dense" => Ok(MatrixType::NalgebraDense),
        "faer_dense" => Ok(MatrixType::FaerDense),
        "faer_sparse" => Ok(MatrixType::FaerSparse),
        other => Err(format!(
            "unknown matrix type `{other}` (expected \"nalgebra_dense\", \"faer_dense\" or \"faer_sparse\")"
        )),
    }
}

fn matrix_type_name(value: MatrixType) -> &'static str {
    match value {
        MatrixType::NalgebraDense => "nalgebra_dense",
        MatrixType::FaerDense => "faer_dense",
        MatrixType::FaerSparse => "faer_sparse",
    }
}

fn parse_linear_solver(value: &str) -> Result<LinearSolverType, String> {
    match value {
        "" | "default" => Ok(LinearSolverType::Default),
        "lu" => Ok(LinearSolverType::Lu),
        "klu" => Ok(LinearSolverType::Klu),
        other => Err(format!(
            "unknown linear solver `{other}` (expected \"default\", \"lu\" or \"klu\")"
        )),
    }
}

fn linear_solver_name(value: LinearSolverType) -> &'static str {
    match value {
        LinearSolverType::Default => "default",
        LinearSolverType::Lu => "lu",
        LinearSolverType::Klu => "klu",
    }
}

fn parse_ode_solver(value: &str) -> Result<OdeSolverType, String> {
    match value {
        "" | "bdf" => Ok(OdeSolverType::Bdf),
        "esdirk34" => Ok(OdeSolverType::Esdirk34),
        "tr_bdf2" => Ok(OdeSolverType::TrBdf2),
        "tsit45" => Ok(OdeSolverType::Tsit45),
        other => Err(format!(
            "unknown ODE solver `{other}` (expected \"bdf\", \"esdirk34\", \"tr_bdf2\" or \"tsit45\")"
        )),
    }
}

fn ode_solver_name(value: OdeSolverType) -> &'static str {
    match value {
        OdeSolverType::Bdf => "bdf",
        OdeSolverType::Esdirk34 => "esdirk34",
        OdeSolverType::TrBdf2 => "tr_bdf2",
        OdeSolverType::Tsit45 => "tsit45",
    }
}

fn parse_jit_backend(value: &str) -> Result<JitBackendType, String> {
    match value {
        "" | "auto" => diffsol_c::default_enabled_jit_backend()
            .ok_or_else(|| "no JIT backend was compiled in".to_string()),
        "cranelift" => {
            #[cfg(feature = "cranelift")]
            {
                return Ok(JitBackendType::Cranelift);
            }
            #[allow(unreachable_code)]
            Err("this library was built without the `cranelift` feature".to_string())
        }
        "llvm" => {
            #[cfg(feature = "llvm")]
            {
                return Ok(JitBackendType::Llvm);
            }
            #[allow(unreachable_code)]
            Err("this library was built without an `llvm*` feature".to_string())
        }
        other => Err(format!(
            "unknown JIT backend `{other}` (expected \"cranelift\" or \"llvm\")"
        )),
    }
}

fn jit_backend_name(value: JitBackendType) -> &'static str {
    match value {
        #[cfg(feature = "cranelift")]
        JitBackendType::Cranelift => "cranelift",
        #[cfg(feature = "llvm")]
        JitBackendType::Llvm => "llvm",
    }
}

// ---------------------------------------------------------------------------
// Array helpers
// ---------------------------------------------------------------------------

fn host_vector_f64(values: &[f64]) -> HostArray {
    HostArray::new_vector(
        values.as_ptr() as *mut u8,
        values.len(),
        ScalarType::F64,
    )
}

fn host_to_vec(host: HostArray) -> Result<Vec<f64>, String> {
    Vec::<f64>::from_host_array(host).map_err(to_error)
}

/// Flatten a 2D host array column-major, returning `(values, nrows, ncols)`.
fn host_to_flat_matrix(host: HostArray) -> Result<(Vec<f64>, usize, usize), String> {
    let rows = Vec::<Vec<f64>>::from_host_array(host).map_err(to_error)?;
    let nrows = rows.len();
    let ncols = rows.first().map(|row| row.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(nrows * ncols);
    for col in 0..ncols {
        for row in &rows {
            flat.push(row[col]);
        }
    }
    Ok((flat, nrows, ncols))
}

/// Optional tolerances cross the boundary as `NaN` when unset.
fn option_or_nan(value: Option<f64>) -> f64 {
    value.unwrap_or(f64::NAN)
}

fn fill_out(values: &[f64], out: &mut [f64]) -> Result<(), String> {
    if out.len() != values.len() {
        return Err(format!(
            "output buffer has length {}, but {} values were produced",
            out.len(),
            values.len()
        ));
    }
    out.copy_from_slice(values);
    Ok(())
}

/// Copy `Float64` values into a `Float32` buffer. The values a solution holds
/// came from an `F32` solver, so the narrowing cast is exact.
fn fill_out_f32(values: &[f64], out: &mut [f32]) -> Result<(), String> {
    if out.len() != values.len() {
        return Err(format!(
            "output buffer has length {}, but {} values were produced",
            out.len(),
            values.len()
        ));
    }
    for (destination, value) in out.iter_mut().zip(values) {
        *destination = *value as f32;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ODE options handles
// ---------------------------------------------------------------------------

/// Solver options of an [`Ode`], shared with the ODE it came from.
#[julia]
pub struct OdeSolverOptions {
    inner: COdeSolverOptions,
}

#[julia]
impl OdeSolverOptions {
    #[julia]
    pub fn max_nonlinear_solver_iterations(&self) -> Result<usize, String> {
        self.inner
            .get_max_nonlinear_solver_iterations()
            .map_err(to_error)
    }

    #[julia]
    pub fn set_max_nonlinear_solver_iterations(&self, value: usize) -> Result<(), String> {
        self.inner
            .set_max_nonlinear_solver_iterations(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn max_error_test_failures(&self) -> Result<usize, String> {
        self.inner.get_max_error_test_failures().map_err(to_error)
    }

    #[julia]
    pub fn set_max_error_test_failures(&self, value: usize) -> Result<(), String> {
        self.inner
            .set_max_error_test_failures(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn update_jacobian_after_steps(&self) -> Result<usize, String> {
        self.inner
            .get_update_jacobian_after_steps()
            .map_err(to_error)
    }

    #[julia]
    pub fn set_update_jacobian_after_steps(&self, value: usize) -> Result<(), String> {
        self.inner
            .set_update_jacobian_after_steps(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn update_rhs_jacobian_after_steps(&self) -> Result<usize, String> {
        self.inner
            .get_update_rhs_jacobian_after_steps()
            .map_err(to_error)
    }

    #[julia]
    pub fn set_update_rhs_jacobian_after_steps(&self, value: usize) -> Result<(), String> {
        self.inner
            .set_update_rhs_jacobian_after_steps(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn threshold_to_update_jacobian(&self) -> Result<f64, String> {
        self.inner
            .get_threshold_to_update_jacobian()
            .map_err(to_error)
    }

    #[julia]
    pub fn set_threshold_to_update_jacobian(&self, value: f64) -> Result<(), String> {
        self.inner
            .set_threshold_to_update_jacobian(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn threshold_to_update_rhs_jacobian(&self) -> Result<f64, String> {
        self.inner
            .get_threshold_to_update_rhs_jacobian()
            .map_err(to_error)
    }

    #[julia]
    pub fn set_threshold_to_update_rhs_jacobian(&self, value: f64) -> Result<(), String> {
        self.inner
            .set_threshold_to_update_rhs_jacobian(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn min_timestep(&self) -> Result<f64, String> {
        self.inner.get_min_timestep().map_err(to_error)
    }

    #[julia]
    pub fn set_min_timestep(&self, value: f64) -> Result<(), String> {
        self.inner.set_min_timestep(value).map_err(to_error)
    }
}

/// Initial-condition solver options of an [`Ode`], shared with the ODE it came
/// from.
#[julia]
pub struct InitialConditionSolverOptions {
    inner: CInitOptions,
}

#[julia]
impl InitialConditionSolverOptions {
    #[julia]
    pub fn use_linesearch(&self) -> Result<bool, String> {
        self.inner.get_use_linesearch().map_err(to_error)
    }

    #[julia]
    pub fn set_use_linesearch(&self, value: bool) -> Result<(), String> {
        self.inner.set_use_linesearch(value).map_err(to_error)
    }

    #[julia]
    pub fn max_linesearch_iterations(&self) -> Result<usize, String> {
        self.inner.get_max_linesearch_iterations().map_err(to_error)
    }

    #[julia]
    pub fn set_max_linesearch_iterations(&self, value: usize) -> Result<(), String> {
        self.inner
            .set_max_linesearch_iterations(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn max_newton_iterations(&self) -> Result<usize, String> {
        self.inner.get_max_newton_iterations().map_err(to_error)
    }

    #[julia]
    pub fn set_max_newton_iterations(&self, value: usize) -> Result<(), String> {
        self.inner.set_max_newton_iterations(value).map_err(to_error)
    }

    #[julia]
    pub fn max_linear_solver_setups(&self) -> Result<usize, String> {
        self.inner.get_max_linear_solver_setups().map_err(to_error)
    }

    #[julia]
    pub fn set_max_linear_solver_setups(&self, value: usize) -> Result<(), String> {
        self.inner
            .set_max_linear_solver_setups(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn step_reduction_factor(&self) -> Result<f64, String> {
        self.inner.get_step_reduction_factor().map_err(to_error)
    }

    #[julia]
    pub fn set_step_reduction_factor(&self, value: f64) -> Result<(), String> {
        self.inner
            .set_step_reduction_factor(value)
            .map_err(to_error)
    }

    #[julia]
    pub fn armijo_constant(&self) -> Result<f64, String> {
        self.inner.get_armijo_constant().map_err(to_error)
    }

    #[julia]
    pub fn set_armijo_constant(&self, value: f64) -> Result<(), String> {
        self.inner.set_armijo_constant(value).map_err(to_error)
    }
}

// ---------------------------------------------------------------------------
// Solution
// ---------------------------------------------------------------------------

/// Result of a solve.
///
/// Arrays are stored flattened in column-major order and handed to Julia
/// through `copy_*` methods, so the Julia wrapper can reshape without a second
/// copy.  A solution produced by `solve_adjoint_fwd` also carries the
/// checkpoint needed by `solve_adjoint_bkwd`.
#[julia]
pub struct Solution {
    ys: Vec<f64>,
    ts: Vec<f64>,
    nstates: usize,
    nts: usize,
    sens: Vec<Vec<f64>>,
    sens_nstates: usize,
    sens_nts: usize,
    adjoint: Option<(SolutionWrapper, AdjointCheckpointWrapper)>,
}

impl Solution {
    fn from_wrapper(wrapper: SolutionWrapper) -> Result<Self, String> {
        let (ys, nstates, nts) = host_to_flat_matrix(wrapper.get_ys().map_err(to_error)?)?;
        let ts = host_to_vec(wrapper.get_ts().map_err(to_error)?)?;
        let mut sens = Vec::new();
        let mut sens_nstates = 0;
        let mut sens_nts = 0;
        for host in wrapper.get_sens().map_err(to_error)? {
            let (flat, nrows, ncols) = host_to_flat_matrix(host)?;
            sens_nstates = nrows;
            sens_nts = ncols;
            sens.push(flat);
        }
        Ok(Self {
            ys,
            ts,
            nstates,
            nts,
            sens,
            sens_nstates,
            sens_nts,
            adjoint: None,
        })
    }
}

#[julia]
impl Solution {
    #[julia]
    pub fn nstates(&self) -> usize {
        self.nstates
    }

    #[julia]
    pub fn nts(&self) -> usize {
        self.nts
    }

    #[julia]
    pub fn nsens(&self) -> usize {
        self.sens.len()
    }

    #[julia]
    pub fn sens_nstates(&self) -> usize {
        self.sens_nstates
    }

    #[julia]
    pub fn sens_nts(&self) -> usize {
        self.sens_nts
    }

    /// Whether this solution carries a discrete-adjoint checkpoint.
    #[julia]
    pub fn has_adjoint_checkpoint(&self) -> bool {
        self.adjoint.is_some()
    }

    /// Copy the solution matrix into `out` (column-major, `nstates × nts`).
    #[julia]
    pub fn copy_ys(&self, out: &mut [f64]) -> Result<(), String> {
        fill_out(&self.ys, out)
    }

    /// Copy the time points into `out`.
    #[julia]
    pub fn copy_ts(&self, out: &mut [f64]) -> Result<(), String> {
        fill_out(&self.ts, out)
    }

    /// Copy sensitivity `index` into `out` (column-major).
    #[julia]
    pub fn copy_sens(&self, index: usize, out: &mut [f64]) -> Result<(), String> {
        let values = self
            .sens
            .get(index)
            .ok_or_else(|| format!("sensitivity index {index} is out of range"))?;
        fill_out(values, out)
    }

    /// `Float32` variants for an `Ode{Float32}`: the values are the `F32`
    /// solver's own values, stored as `f64` only to keep one implementation.
    #[julia]
    pub fn copy_ys_f32(&self, out: &mut [f32]) -> Result<(), String> {
        fill_out_f32(&self.ys, out)
    }

    #[julia]
    pub fn copy_ts_f32(&self, out: &mut [f32]) -> Result<(), String> {
        fill_out_f32(&self.ts, out)
    }

    #[julia]
    pub fn copy_sens_f32(&self, index: usize, out: &mut [f32]) -> Result<(), String> {
        let values = self
            .sens
            .get(index)
            .ok_or_else(|| format!("sensitivity index {index} is out of range"))?;
        fill_out_f32(values, out)
    }
}

// ---------------------------------------------------------------------------
// Ode
// ---------------------------------------------------------------------------

/// A JIT-compiled ODE/DAE problem.
#[julia]
pub struct Ode {
    inner: OdeWrapper,
}

#[julia]
impl Ode {
    /// Compile `code` with the chosen backends and solver configuration.
    #[julia]
    pub fn new(
        code: &str,
        jit_backend: &str,
        scalar_type: &str,
        matrix_type: &str,
        linear_solver: &str,
        ode_solver: &str,
    ) -> Result<Self, String> {
        let inner = OdeWrapper::new_jit(
            code,
            parse_jit_backend(jit_backend)?,
            parse_scalar_type(scalar_type)?,
            parse_matrix_type(matrix_type)?,
            parse_linear_solver(linear_solver)?,
            parse_ode_solver(ode_solver)?,
        )
        .map_err(to_error)?;
        Ok(Self { inner })
    }

    /// Rebuild an ODE from the JSON produced by [`Ode::to_json`].
    #[julia]
    pub fn from_json(state: &str) -> Result<Self, String> {
        let inner: OdeWrapper = serde_json::from_str(state).map_err(to_error)?;
        Ok(Self { inner })
    }

    /// Serialize the compiled problem (DiffSL bytecode plus configuration).
    #[julia]
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.inner).map_err(to_error)
    }

    /// Clone the compiled problem. The clone shares no mutable state with the
    /// original: tolerances and solver choices can be changed independently.
    #[julia]
    #[rustcall_owned_return(Ode)]
    pub fn clone_ode(&self) -> Ode {
        Ode {
            inner: self.inner.clone(),
        }
    }

    // -- metadata ---------------------------------------------------------

    #[julia]
    pub fn code(&self) -> Result<String, String> {
        self.inner.get_code().map_err(to_error)
    }

    #[julia]
    pub fn matrix_type(&self) -> Result<String, String> {
        self.inner
            .get_matrix_type()
            .map(matrix_type_name)
            .map(str::to_string)
            .map_err(to_error)
    }

    #[julia]
    pub fn scalar_type(&self) -> Result<String, String> {
        self.inner
            .get_scalar_type()
            .map(scalar_type_name)
            .map(str::to_string)
            .map_err(to_error)
    }

    #[julia]
    pub fn jit_backend(&self) -> Result<String, String> {
        self.inner
            .get_jit_backend()
            .map(|backend| backend.map(jit_backend_name).unwrap_or("").to_string())
            .map_err(to_error)
    }

    #[julia]
    pub fn nstates(&self) -> Result<usize, String> {
        self.inner.get_nstates().map_err(to_error)
    }

    #[julia]
    pub fn nparams(&self) -> Result<usize, String> {
        self.inner.get_nparams().map_err(to_error)
    }

    #[julia]
    pub fn nout(&self) -> Result<usize, String> {
        self.inner.get_nout().map_err(to_error)
    }

    #[julia]
    pub fn has_stop(&self) -> Result<bool, String> {
        self.inner.has_stop().map_err(to_error)
    }

    // -- solver selection -------------------------------------------------

    #[julia]
    pub fn ode_solver(&self) -> Result<String, String> {
        self.inner
            .get_ode_solver()
            .map(ode_solver_name)
            .map(str::to_string)
            .map_err(to_error)
    }

    #[julia]
    pub fn set_ode_solver(&self, value: &str) -> Result<(), String> {
        self.inner
            .set_ode_solver(parse_ode_solver(value)?)
            .map_err(to_error)
    }

    #[julia]
    pub fn linear_solver(&self) -> Result<String, String> {
        self.inner
            .get_linear_solver()
            .map(linear_solver_name)
            .map(str::to_string)
            .map_err(to_error)
    }

    #[julia]
    pub fn set_linear_solver(&self, value: &str) -> Result<(), String> {
        self.inner
            .set_linear_solver(parse_linear_solver(value)?)
            .map_err(to_error)
    }

    // -- tolerances and time stepping ------------------------------------

    #[julia]
    pub fn rtol(&self) -> Result<f64, String> {
        self.inner.get_rtol().map_err(to_error)
    }

    #[julia]
    pub fn set_rtol(&self, value: f64) -> Result<(), String> {
        self.inner.set_rtol(value).map_err(to_error)
    }

    #[julia]
    pub fn atol(&self) -> Result<f64, String> {
        self.inner.get_atol().map_err(to_error)
    }

    #[julia]
    pub fn set_atol(&self, value: f64) -> Result<(), String> {
        self.inner.set_atol(value).map_err(to_error)
    }

    #[julia]
    pub fn t0(&self) -> Result<f64, String> {
        self.inner.get_t0().map_err(to_error)
    }

    #[julia]
    pub fn set_t0(&self, value: f64) -> Result<(), String> {
        self.inner.set_t0(value).map_err(to_error)
    }

    #[julia]
    pub fn h0(&self) -> Result<f64, String> {
        self.inner.get_h0().map_err(to_error)
    }

    #[julia]
    pub fn set_h0(&self, value: f64) -> Result<(), String> {
        self.inner.set_h0(value).map_err(to_error)
    }

    #[julia]
    pub fn integrate_out(&self) -> Result<bool, String> {
        self.inner.get_integrate_out().map_err(to_error)
    }

    #[julia]
    pub fn set_integrate_out(&self, value: bool) -> Result<(), String> {
        self.inner.set_integrate_out(value).map_err(to_error)
    }

    #[julia]
    pub fn sens_rtol(&self) -> Result<f64, String> {
        self.inner.get_sens_rtol().map(option_or_nan).map_err(to_error)
    }

    #[julia]
    pub fn set_sens_rtol(&self, value: f64) -> Result<(), String> {
        self.inner.set_sens_rtol(Some(value)).map_err(to_error)
    }

    /// Clear the `sens_rtol` override (equivalent to `None`).
    #[julia]
    pub fn clear_sens_rtol(&self) -> Result<(), String> {
        self.inner.set_sens_rtol(None).map_err(to_error)
    }

    #[julia]
    pub fn sens_atol(&self) -> Result<f64, String> {
        self.inner.get_sens_atol().map(option_or_nan).map_err(to_error)
    }

    #[julia]
    pub fn set_sens_atol(&self, value: f64) -> Result<(), String> {
        self.inner.set_sens_atol(Some(value)).map_err(to_error)
    }

    /// Clear the `sens_atol` override (equivalent to `None`).
    #[julia]
    pub fn clear_sens_atol(&self) -> Result<(), String> {
        self.inner.set_sens_atol(None).map_err(to_error)
    }

    #[julia]
    pub fn out_rtol(&self) -> Result<f64, String> {
        self.inner.get_out_rtol().map(option_or_nan).map_err(to_error)
    }

    #[julia]
    pub fn set_out_rtol(&self, value: f64) -> Result<(), String> {
        self.inner.set_out_rtol(Some(value)).map_err(to_error)
    }

    /// Clear the `out_rtol` override (equivalent to `None`).
    #[julia]
    pub fn clear_out_rtol(&self) -> Result<(), String> {
        self.inner.set_out_rtol(None).map_err(to_error)
    }

    #[julia]
    pub fn out_atol(&self) -> Result<f64, String> {
        self.inner.get_out_atol().map(option_or_nan).map_err(to_error)
    }

    #[julia]
    pub fn set_out_atol(&self, value: f64) -> Result<(), String> {
        self.inner.set_out_atol(Some(value)).map_err(to_error)
    }

    /// Clear the `out_atol` override (equivalent to `None`).
    #[julia]
    pub fn clear_out_atol(&self) -> Result<(), String> {
        self.inner.set_out_atol(None).map_err(to_error)
    }

    #[julia]
    pub fn param_rtol(&self) -> Result<f64, String> {
        self.inner.get_param_rtol().map(option_or_nan).map_err(to_error)
    }

    #[julia]
    pub fn set_param_rtol(&self, value: f64) -> Result<(), String> {
        self.inner.set_param_rtol(Some(value)).map_err(to_error)
    }

    /// Clear the `param_rtol` override (equivalent to `None`).
    #[julia]
    pub fn clear_param_rtol(&self) -> Result<(), String> {
        self.inner.set_param_rtol(None).map_err(to_error)
    }

    #[julia]
    pub fn param_atol(&self) -> Result<f64, String> {
        self.inner.get_param_atol().map(option_or_nan).map_err(to_error)
    }

    #[julia]
    pub fn set_param_atol(&self, value: f64) -> Result<(), String> {
        self.inner.set_param_atol(Some(value)).map_err(to_error)
    }

    /// Clear the `param_atol` override (equivalent to `None`).
    #[julia]
    pub fn clear_param_atol(&self) -> Result<(), String> {
        self.inner.set_param_atol(None).map_err(to_error)
    }

    // -- option handles ---------------------------------------------------

    #[julia]
    #[rustcall_owned_return(OdeSolverOptions)]
    pub fn options(&self) -> OdeSolverOptions {
        OdeSolverOptions {
            inner: self.inner.get_options(),
        }
    }

    #[julia]
    #[rustcall_owned_return(InitialConditionSolverOptions)]
    pub fn ic_options(&self) -> InitialConditionSolverOptions {
        InitialConditionSolverOptions {
            inner: self.inner.get_ic_options(),
        }
    }

    // -- equation evaluation ---------------------------------------------

    /// Evaluate the initial condition `y0(params)` into `out`.
    #[julia]
    pub fn y0(&self, params: &[f64], out: &mut [f64]) -> Result<(), String> {
        let values = host_to_vec(self.inner.y0(host_vector_f64(params)).map_err(to_error)?)?;
        fill_out(&values, out)
    }

    /// Evaluate the right-hand side at `(t, y, params)` into `out`.
    #[julia]
    pub fn rhs(&self, params: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<(), String> {
        let values = host_to_vec(
            self.inner
                .rhs(host_vector_f64(params), t, host_vector_f64(y))
                .map_err(to_error)?,
        )?;
        fill_out(&values, out)
    }

    /// Evaluate the Jacobian-vector product `Jv` at `(t, y, params)` into `out`.
    #[julia]
    pub fn rhs_jac_mul(
        &self,
        params: &[f64],
        t: f64,
        y: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        let values = host_to_vec(
            self.inner
                .rhs_jac_mul(
                    host_vector_f64(params),
                    t,
                    host_vector_f64(y),
                    host_vector_f64(v),
                )
                .map_err(to_error)?,
        )?;
        fill_out(&values, out)
    }

    // -- solves -----------------------------------------------------------

    /// Integrate to `final_time`, letting the solver choose the output times.
    #[julia]
    #[rustcall_owned_return(Solution)]
    pub fn solve(&self, params: &[f64], final_time: f64) -> Result<Solution, String> {
        let wrapper = self
            .inner
            .solve(host_vector_f64(params), final_time)
            .map_err(to_error)?;
        Solution::from_wrapper(wrapper)
    }

    /// Integrate and report the solution at the times in `t_eval`.
    #[julia]
    #[rustcall_owned_return(Solution)]
    pub fn solve_dense(&self, params: &[f64], t_eval: &[f64]) -> Result<Solution, String> {
        let wrapper = self
            .inner
            .solve_dense(host_vector_f64(params), host_vector_f64(t_eval))
            .map_err(to_error)?;
        Solution::from_wrapper(wrapper)
    }

    /// Integrate the forward sensitivity equations along `t_eval`.
    #[julia]
    #[rustcall_owned_return(Solution)]
    pub fn solve_fwd_sens(&self, params: &[f64], t_eval: &[f64]) -> Result<Solution, String> {
        let wrapper = self
            .inner
            .solve_fwd_sens(host_vector_f64(params), host_vector_f64(t_eval))
            .map_err(to_error)?;
        Solution::from_wrapper(wrapper)
    }

    /// Solve the continuous adjoint for the model-output integral.
    ///
    /// Writes the integral (`nout`) into `integral_out` and the parameter
    /// gradient (`nparams × nout`, column-major) into `gradient_out`.
    #[julia]
    pub fn solve_continuous_adjoint(
        &self,
        params: &[f64],
        final_time: f64,
        integral_out: &mut [f64],
        gradient_out: &mut [f64],
    ) -> Result<(), String> {
        let (integral, gradient) = self
            .inner
            .solve_continuous_adjoint(host_vector_f64(params), final_time)
            .map_err(to_error)?;
        fill_out(&host_to_vec(integral)?, integral_out)?;
        let (flat, _, _) = host_to_flat_matrix(gradient)?;
        fill_out(&flat, gradient_out)
    }

    /// Forward discrete-adjoint pass; the result carries the checkpoint for
    /// [`Ode::solve_adjoint_bkwd`].
    #[julia]
    #[rustcall_owned_return(Solution)]
    pub fn solve_adjoint_fwd(
        &self,
        params: &[f64],
        t_eval: &[f64],
    ) -> Result<Solution, String> {
        let (wrapper, checkpoint) = self
            .inner
            .solve_adjoint_fwd(host_vector_f64(params), host_vector_f64(t_eval))
            .map_err(to_error)?;
        let mut solution = Solution::from_wrapper(wrapper.clone())?;
        solution.adjoint = Some((wrapper, checkpoint));
        Ok(solution)
    }

    /// Backward discrete-adjoint pass.
    ///
    /// `dgdu` is the `nout × nts` objective gradient, column-major, matching
    /// `solution`; the parameter gradient is written to `out`.
    #[julia]
    pub fn solve_adjoint_bkwd(
        &self,
        solution: &Solution,
        dgdu: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        let (wrapper, checkpoint) = solution
            .adjoint
            .as_ref()
            .ok_or_else(|| "solution has no adjoint checkpoint; run `solve_adjoint_fwd`".to_string())?;
        let nout = self.inner.get_nout().map_err(to_error)?;
        let nts = solution.nts;
        if dgdu.len() != nout * nts {
            return Err(format!(
                "dgdu must have {} × {} = {} values, got {}",
                nout,
                nts,
                nout * nts,
                dgdu.len()
            ));
        }
        let scalar_type = self.inner.get_scalar_type().map_err(to_error)?;
        let gradient = match scalar_type {
            ScalarType::F64 => self
                .inner
                .solve_adjoint_bkwd(
                    wrapper,
                    checkpoint,
                    HostArray::new_col_major(
                        dgdu.as_ptr() as *mut u8,
                        nout,
                        nts,
                        1,
                        nout as isize,
                        ScalarType::F64,
                    ),
                )
                .map_err(to_error)?,
            ScalarType::F32 => {
                let converted: Vec<f32> = dgdu.iter().map(|&value| value as f32).collect();
                self.inner
                    .solve_adjoint_bkwd(
                        wrapper,
                        checkpoint,
                        HostArray::new_col_major(
                            converted.as_ptr() as *mut u8,
                            nout,
                            nts,
                            1,
                            nout as isize,
                            ScalarType::F32,
                        ),
                    )
                    .map_err(to_error)?
            }
        };
        let (flat, _, _) = host_to_flat_matrix(gradient)?;
        fill_out(&flat, out)
    }
}

// ---------------------------------------------------------------------------
// Module-level helpers
// ---------------------------------------------------------------------------

#[julia]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[julia]
pub fn diffsol_c_version() -> String {
    diffsol_c::version()
}

/// Version of the `diffsol` crate this build resolved (from Cargo.lock).
#[julia]
pub fn diffsol_version() -> String {
    option_env!("DIFFSOLJL_DIFFSOL_VERSION")
        .unwrap_or("unknown")
        .to_string()
}

/// Version of the `diffsl` crate this build resolved (from Cargo.lock).
#[julia]
pub fn diffsl_version() -> String {
    option_env!("DIFFSOLJL_DIFFSL_VERSION")
        .unwrap_or("unknown")
        .to_string()
}

#[julia]
pub fn is_klu_available() -> bool {
    diffsol_c::is_klu_available()
}

#[julia]
pub fn is_sens_available() -> bool {
    diffsol_c::is_sens_available()
}

/// Whether this build can integrate sensitivity or adjoint equations.
///
/// DiffSL derives those equations with autodiff, which the Cranelift backend
/// does not implement; a Cranelift-only build can still solve the forward
/// problem, but `solve_fwd_sens` and the adjoint solves are unavailable.
#[julia]
pub fn sensitivities_supported() -> bool {
    cfg!(feature = "llvm") && diffsol_c::is_sens_available()
}

/// Whether a compiled problem can be serialized and restored.
///
/// DiffSL serializes the JIT module's bytecode, which the Cranelift backend
/// does not implement, so this is true only for an LLVM build.
#[julia]
pub fn serialization_supported() -> bool {
    cfg!(feature = "llvm")
}

/// Name of the JIT backend used when `jit_backend` is left unset, or `""`.
#[julia]
pub fn default_jit_backend() -> String {
    diffsol_c::default_enabled_jit_backend()
        .map(|backend| jit_backend_name(backend).to_string())
        .unwrap_or_default()
}
