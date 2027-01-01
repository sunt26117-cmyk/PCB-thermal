#pragma once
#ifdef AMG_CPU_BUILD
#define AMG_API __declspec(dllexport)
#else
#define AMG_API __declspec(dllimport)
#endif
#ifdef __cplusplus
extern "C" {
#define AMG_THROW noexcept
#else
#define AMG_THROW
#endif
AMG_API void* create(int n, const int *ptr, const int *col, const double *val, int threads) AMG_THROW;
AMG_API void* create_chebyshev(int n, const int *ptr, const int *col, const double *val, int threads) AMG_THROW;
AMG_API int solve(void *handle, const double *rhs, double *x) AMG_THROW;
AMG_API int solve_current(void *handle, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
AMG_API int solve_estimate_current(void *handle, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
/* handle owns only the n-border PCB rows. The current CSR and vectors have n rows. */
AMG_API int solve_border_current(void *handle, int border, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
AMG_API int solve_diagonal(int threads, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
/* Steady thermal conductance graph. Requires a grounded SPD certificate. */
AMG_API int solve_diagonal_steady(int threads, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
AMG_API int solve_diagonal_short(int threads, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
/* Optional scratch storage for one serial solve sequence. Modes: 0 full,
   1 short, 2 steady. All matrix/vector inputs are borrowed for one call.
   Destroy only after the last call returns, using the matching destructor. */
AMG_API void* create_diagonal_workspace(int threads, int n) AMG_THROW;
AMG_API int solve_diagonal_workspace(void *workspace, int mode, int threads, int n, int nnz, const int *ptr, const int *col, const double *val, const double *rhs, double *x) AMG_THROW;
AMG_API void destroy_diagonal_workspace(void *workspace) AMG_THROW;
AMG_API void destroy(void *handle) AMG_THROW;
/* Calling thread's last observed OpenMP team, zero if no solve was sampled. */
AMG_API int last_team_threads(void) AMG_THROW;
/* Minimum OpenMP team inside the accepted solver's preconditioner, or zero
   for a failed solve or an initial guess that needed no iteration. */
AMG_API int last_kernel_threads(void) AMG_THROW;
#ifdef __cplusplus
}
#endif
#undef AMG_THROW
#undef AMG_API
