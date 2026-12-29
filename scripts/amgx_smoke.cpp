// Standalone AMGX C API smoke check for a single GPU. Run as a separate process.
#include <amgx_c.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(AMGX_RC rc, const char *op) {
    if (rc == AMGX_RC_OK) return;
    char msg[4096] = {};
    AMGX_get_error_string(rc, msg, sizeof(msg));
    std::fprintf(stderr, "%s failed (%d) %s\n", op, int(rc), msg);
    std::exit(1);
}
#define CHECK(f) check((f), #f)

int main() {
    constexpr int side = 32, n = side * side;
    std::vector<int> rows{0}, cols;
    std::vector<double> vals, rhs(n), x(n), exact(n);
    for (int i = 0; i < n; ++i) exact[i] = 1.0 + (i % 19) * 0.03125;
    for (int i = 0; i < n; ++i) {
        auto add = [&](int j, double a) {
            cols.push_back(j);
            vals.push_back(a);
            rhs[i] += a * exact[j];
        };
        if (i >= side) add(i - side, -1.0);
        if (i % side) add(i - 1, -1.0);
        add(i, 4.0);
        if (i % side < side - 1) add(i + 1, -1.0);
        if (i + side < n) add(i + side, -1.0);
        rows.push_back(int(cols.size()));
    }

    CHECK(AMGX_initialize());
    AMGX_config_handle cfg;
    AMGX_resources_handle res;
    AMGX_solver_handle solver;
    AMGX_matrix_handle A;
    AMGX_vector_handle b, sol;
    CHECK(AMGX_config_create(&cfg, R"({
      "config_version":2,"determinism_flag":1,"exception_handling":0,
      "solver":{"solver":"PCG","scope":"main","max_iters":150,
        "norm":"L2","convergence":"RELATIVE_INI","monitor_residual":1,"tolerance":1e-10,
        "preconditioner":{"solver":"AMG","scope":"amg","algorithm":"AGGREGATION",
          "selector":"SIZE_2","cycle":"V","max_iters":1,"max_levels":20,
          "presweeps":2,"postsweeps":2,"coarse_solver":"NOSOLVER","print_grid_stats":1,
          "smoother":{"solver":"BLOCK_JACOBI","scope":"jacobi","relaxation_factor":0.8}}}
    })"));
    CHECK(AMGX_resources_create_simple(&res, cfg));
    CHECK(AMGX_matrix_create(&A, res, AMGX_mode_dDDI));
    CHECK(AMGX_vector_create(&b, res, AMGX_mode_dDDI));
    CHECK(AMGX_vector_create(&sol, res, AMGX_mode_dDDI));
    CHECK(AMGX_solver_create(&solver, res, AMGX_mode_dDDI, cfg));
    CHECK(AMGX_matrix_upload_all(A, n, rows.back(), 1, 1, rows.data(), cols.data(), vals.data(), nullptr));
    CHECK(AMGX_vector_upload(b, n, 1, rhs.data()));
    CHECK(AMGX_vector_set_zero(sol, n, 1));
    CHECK(AMGX_solver_setup(solver, A));
    CHECK(AMGX_solver_solve(solver, b, sol));
    AMGX_SOLVE_STATUS status;
    int iterations;
    CHECK(AMGX_solver_get_status(solver, &status));
    CHECK(AMGX_solver_get_iterations_number(solver, &iterations));
    CHECK(AMGX_vector_download(sol, x.data()));
    CHECK(AMGX_solver_destroy(solver));
    CHECK(AMGX_vector_destroy(sol));
    CHECK(AMGX_vector_destroy(b));
    CHECK(AMGX_matrix_destroy(A));
    CHECK(AMGX_resources_destroy(res));
    CHECK(AMGX_config_destroy(cfg));
    CHECK(AMGX_finalize());

    double r2 = 0.0, b2 = 0.0, max_err = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = rhs[i];
        for (int k = rows[i]; k < rows[i+1]; ++k) r -= vals[k] * x[cols[k]];
        r2 += r * r;
        b2 += rhs[i] * rhs[i];
        max_err = std::max(max_err, std::abs(x[i] - exact[i]));
    }
    double relative = std::sqrt(r2 / b2);
    std::printf("dDDI n=%d nnz=%d status=%d iterations=%d relative_residual=%.12g max_error=%.12g\n",
        n, rows.back(), int(status), iterations, relative, max_err);
    return (status == AMGX_SOLVE_SUCCESS && iterations > 0 && relative < 1e-9 && max_err < 1e-7) ? 0 : 2;
}
