#define AMG_CPU_BUILD
#include "amg_cpu.h"
#include <cmath>
#include <algorithm>
#include <atomic>
#include <new>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <locale>
#include <sstream>
#include <string>
#include <stdexcept>
#include <omp.h>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/make_solver.hpp>
#ifndef _OPENMP
#error OpenMP required
#endif
namespace {
// Mirrors the absolute native limits in solver/adaptive/native_amg.py.
// The host checks the selected route and process memory before calling us.
constexpr int max_rows = 3000000;
constexpr int max_nnz = 24000000;
thread_local int measured_team = 0;

struct ThreadScope {
    int old = omp_get_max_threads();
    explicit ThreadScope(int n) { omp_set_num_threads(n); }
    ~ThreadScope() { omp_set_num_threads(old); }
};

// In the default mode both sweeps use omega * D^-1 with
// omega * rho(D^-1 A) <= 4/3 < 2 on every smoothed level.
template<class B>
struct Jacobi : amgcl::relaxation::damped_jacobi<B> {
    using Base = amgcl::relaxation::damped_jacobi<B>;
    struct params { bool polynomial = false; };
    double first = 0., second = 0.;
    template<class M>
    Jacobi(const M& a, const params& opt, const typename B::params& bp)
        : Base(a, typename Base::params((4.0/3.0) / amgcl::backend::spectral_radius<true>(a,0)), bp) {
        if (!(this->prm.damping > 0 && std::isfinite(this->prm.damping)))
            throw std::runtime_error("Invalid diagonal scaling");
        if (opt.polynomial) {
            // L bounds the spectrum of D^(-1/2) A D^(-1/2). Two roots
            // of the shifted T2 on [.2 L,L]. Keep the pair intact:
            // |p(lambda)| < 1 for 0 < lambda <= L, but the second
            // weight would be unstable as a standalone Jacobi sweep.
            const double L = (4.0/3.0) / this->prm.damping;
            const double shift = 0.4 / std::sqrt(2.);
            first  = 1. / (L * (0.6 + shift));
            second = 1. / (L * (0.6 - shift));
            if (!(first > 0 && std::isfinite(second)))
                throw std::runtime_error("Invalid Chebyshev interval");
        }
    }
    template<class M, class R, class X, class T>
    void apply_pre(const M& a, const R& rhs, X& x, T& tmp) const {
        if (!first) return Base::apply_pre(a, rhs, x, tmp);
        // AMGCL apply() clears each level's correction before its one V-cycle.
        amgcl::backend::vmul(first, *this->dia, rhs, 0., x);
        amgcl::backend::residual(rhs, a, x, tmp);
        amgcl::backend::vmul(second, *this->dia, tmp, 1., x);
    }
    template<class M, class R, class X, class T>
    void apply_post(const M& a, const R& rhs, X& x, T& tmp) const {
        if (!first) return Base::apply_post(a, rhs, x, tmp);
        // Reverse order for an adjoint post-sweep and a symmetric preconditioner.
        for (const double weight : {second, first}) {
            amgcl::backend::residual(rhs, a, x, tmp);
            amgcl::backend::vmul(weight, *this->dia, tmp, 1., x);
        }
    }
};
using Backend = amgcl::backend::builtin<double,int,std::ptrdiff_t>;
using Solver = amgcl::make_solver<
    amgcl::amg<Backend,amgcl::coarsening::smoothed_aggregation,Jacobi>,
    amgcl::solver::cg<Backend>>;
Solver::params parameters(bool polynomial) {
    Solver::params p;
    p.solver.tol = 1e-11;
    p.solver.abstol = 1e-14;
    p.solver.maxiter = 5000;
    auto &m = p.precond;
    m.max_levels = 12;
    m.coarse_enough = 256;
    m.direct_coarse = true;
    m.npre = m.npost = m.ncycle = m.pre_cycles = 1;
    m.coarsening.estimate_spectral_radius = true;
    m.coarsening.power_iters = 0;
    m.relax.polynomial = polynomial;
    if (polynomial && (m.npre != 1 || m.npost != 1 || m.pre_cycles != 1 || m.ncycle != 1))
        throw std::logic_error("Chebyshev adapter requires a single symmetric V-cycle");
    return p;
}
// The pinned AMGCL reports complexity rounded to two decimals. Sum the
// exact per-level counts instead, rejecting unexpected report formats.
void check_complexity(const Solver& solver, int fine_nnz) {
    std::stringstream report;
    report.imbue(std::locale::classic());
    report << solver.precond();
    std::string line;
    std::size_t count = 0, total = 0;
    if (!std::getline(report, line) ||
        std::sscanf(line.c_str(), "Number of levels: %zu", &count) != 1 ||
        count < 2 || count > 12)
        throw std::runtime_error("Invalid AMGCL level count");
    while (std::getline(report, line) && line.find("-----") != 0) {}
    for (std::size_t k = 0; k < count; ++k) {
        std::size_t level, rows, nnz;
        if (!std::getline(report, line) ||
            std::sscanf(line.c_str(), "%zu %zu %zu", &level, &rows, &nnz) != 3 ||
            level != k || !rows || !nnz || (!k && nnz != std::size_t(fine_nnz)))
            throw std::runtime_error("Invalid AMGCL level statistics");
        total += nnz;
        if (total > 4 * std::size_t(fine_nnz))
            throw std::runtime_error("AMGCL operator complexity exceeds 4");
    }
}
struct Handle {
    int n;
    // A positive count is idle, its negative means this caller owns the solver.
    std::atomic<int> threads;
    Solver solver;
    Handle(int n, int t, const int *p,const int *c,const double *v, bool polynomial)
      : n(n), threads(t), solver(std::make_tuple(n,
        amgcl::make_iterator_range(p,p+n+1), amgcl::make_iterator_range(c,c+p[n]),
        amgcl::make_iterator_range(v,v+p[n])), parameters(polynomial)) {
        check_complexity(solver, p[n]);
    }
};

struct OriginalHandleLayout { int n, threads; Solver solver; };
static_assert(std::atomic<int>::is_always_lock_free, "requires a lock-free int");
static_assert(sizeof(Handle) == sizeof(OriginalHandleLayout), "unexpected handle overhead");

// The caller owns the handle and must never destroy it while any call is pending.
struct SolverLease {
    Handle &h;
    int count = 0;
    explicit SolverLease(Handle &handle) : h(handle) {
        int idle = h.threads.load(std::memory_order_relaxed);
        if (idle > 0 && h.threads.compare_exchange_strong(idle,-idle,std::memory_order_acquire))
            count = idle;
    }
    ~SolverLease() {
        if (count) h.threads.store(count,std::memory_order_release);
    }
    SolverLease(const SolverLease&) = delete;
};
bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
    auto aa = reinterpret_cast<std::uintptr_t>(a);
    auto bb = reinterpret_cast<std::uintptr_t>(b);
    return aa<=bb ? bb-aa<an : aa-bb<bn;
}
}

static void* build(int n,const int *ptr,const int *col,const double *val,int threads,bool polynomial) noexcept {
    try {
        if (n<=0 || n>max_rows || !ptr || !col || !val || ptr[0]!=0 ||
            ptr[n]<n || ptr[n]>max_nnz || threads<1 || threads>64)
            return nullptr;
        for(int i=0;i<n;++i) {
            if(ptr[i]>=ptr[i+1] || ptr[i+1]>ptr[n]) return nullptr;
            bool diag = false;
            for(int k=ptr[i];k<ptr[i+1];++k) {
                if(col[k]<0 || col[k]>=n || !std::isfinite(val[k])) return nullptr;
                if(col[k]==i) {
                    if(diag || val[k]<=0) return nullptr;
                    diag=true;
                }
            }
            if(!diag) return nullptr;
        }
        ThreadScope scope(threads);
        return new Handle(n,threads,ptr,col,val,polynomial);
    } catch (...) { return nullptr; }
}

void* create(int n,const int *ptr,const int *col,const double *val,int threads) noexcept {
    return build(n,ptr,col,val,threads,false);
}

void* create_chebyshev(int n,const int *ptr,const int *col,const double *val,int threads) noexcept {
    return build(n,ptr,col,val,threads,true);
}

int last_team_threads() noexcept { return measured_team; }

int solve(void *handle,const double *rhs,double *x) noexcept {
    measured_team = 0;
    try {
        if(!handle || !rhs || !x || rhs==x) return -1;
        auto& h = *static_cast<Handle*>(handle);
        SolverLease lease(h);
        if (!lease.count) return -7;
        ThreadScope scope(lease.count);
        auto b = amgcl::make_iterator_range(rhs,rhs+h.n);
        auto y = amgcl::make_iterator_range(x,x+h.n);
        auto [iters,err] = h.solver(b,y);
        if(!std::isfinite(err)) return -2;
        // Capture the actual team, even when the OpenMP runtime dynamically
        // caps it below the requested size. Do not infer it from the host CPU.
        int failed = 0, team = 0;
        const int n = h.n;
        #pragma omp parallel reduction(|:failed)
        {
            #pragma omp master
            { team = omp_get_num_threads(); }
            #pragma omp for
            for (int i=0; i<n; ++i) if (!std::isfinite(x[i])) failed = 1;
        }
        measured_team = team;
        if (failed) return -2;
        return static_cast<int>(iters);
    } catch (...) { return -3; }
}
void destroy(void *handle) noexcept {
    try { delete static_cast<Handle*>(handle); } catch (...) {}
}


namespace {
struct Diagonal {
    std::vector<double> inv;
    explicit Diagonal(int n) : inv(n) {}
    template<class X, class Y> void apply(const X &x, Y &y) const {
        const int n=static_cast<int>(inv.size());
        #pragma omp parallel for
        for (int i=0;i<n;++i) y[i]=inv[i]*x[i];
    }
};

// Borrow the caller's current CSR for one solve. With no hierarchy only five
// length-n vectors are allocated (inverse diagonal and AMGCL CG's r,s,p,q).
int solve_checked(Handle *h, int count, int n, int nnz, const int *ptr, const int *col,
                  const double *val, const double *rhs, double *x, bool trial=false) noexcept {
    measured_team = 0;
    try {
        if (!ptr || !col || !val || !rhs || !x || count<1 || count>64 ||
            n<1 || n>max_rows || nnz<n || nnz>max_nnz) return -1;
        if (reinterpret_cast<std::uintptr_t>(ptr)%alignof(int) ||
            reinterpret_cast<std::uintptr_t>(col)%alignof(int) ||
            reinterpret_cast<std::uintptr_t>(val)%alignof(double) ||
            reinterpret_cast<std::uintptr_t>(rhs)%alignof(double) ||
            reinterpret_cast<std::uintptr_t>(x)%alignof(double)) return -1;
        if (h) {
            const auto &cold=h->solver.system_matrix();
            if (n != h->n || static_cast<size_t>(nnz) != cold.nnz ||
                !std::equal(ptr,ptr+size_t(n)+1,cold.ptr) || !std::equal(col,col+nnz,cold.col))
                return -4;
        } else {
            if (ptr[0]!=0 || ptr[n]!=nnz) return -4;
            for (int i=0;i<n;++i) if (ptr[i]>=ptr[i+1]) return -4;
        }
        const size_t xbytes = size_t(n)*sizeof(double);
        if (overlaps(x,xbytes,rhs,xbytes) || overlaps(x,xbytes,val,size_t(nnz)*sizeof(double)) ||
            overlaps(x,xbytes,col,size_t(nnz)*sizeof(int)) || overlaps(x,xbytes,ptr,(size_t(n)+1)*sizeof(int)))
            return -1;
        ThreadScope threads(count);
        Diagonal diagonal(h ? 0 : n);
        int invalid = 0, team = 0;
        double largest=0., asymmetry=0.;
        #pragma omp parallel reduction(|:invalid)
        {
            double local_max=0., local_error=0.;
            #pragma omp master
            { team = omp_get_num_threads(); }
            #pragma omp for
            for (int i=0; i<n; ++i) {
                bool has_diag=false;
                double diag=0., off=0.;
                if (!std::isfinite(rhs[i]) || !std::isfinite(x[i])) invalid=1;
                for (int k=ptr[i]; k<ptr[i+1]; ++k) {
                    const int j=col[k];
                    if (j<0 || j>=n) { invalid=1; continue; }
                    const double v=val[k];
                    if (i==j && v>0.) {
                        has_diag=true;
                        diag=v;
                        if (!h) {
                            diagonal.inv[i]=1./v;
                            if (!std::isfinite(diagonal.inv[i])) invalid=1;
                        }
                    }
                    if (!std::isfinite(v) || (j==i && v<=0.) ||
                        (k>ptr[i] && col[k-1]>=j)) invalid=1;
                    if (!h && j!=i) off+=std::abs(v);
                    local_max=std::max(local_max,std::abs(v));
                    // Both routes check the actual operator without forming A-A.T.
                    int low=ptr[j], high=ptr[j+1];
                    while (low<high) {
                        const int mid=low+(high-low)/2;
                        if (col[mid]<i) low=mid+1;
                        else high=mid;
                    }
                    const double mirror=(low<ptr[j+1] && col[low]==i) ? val[low] : 0.;
                    local_error=std::max(local_error,std::abs(v-mirror));
                }
                // Standalone diagonal CG is only for positive-mass transient
                // rows. Reject a missing anchor before entering vendor CG.
                if (!has_diag || (!h && !(diag>off))) invalid=1;
            }
            #pragma omp critical(dynamic_max)
            {
                largest=std::max(largest,local_max);
                asymmetry=std::max(asymmetry,local_error);
            }
        }
        measured_team = team;
        if (invalid || asymmetry>1e-12*largest) return -5;
        // The AMGCL tuple adapter stores sizes and iterators inline and enables
        // the native OpenMP sparse operations. It neither owns nor copies CSR.
        const auto A = std::make_tuple(n, amgcl::make_iterator_range(ptr,ptr+size_t(n)+1),
                                          amgcl::make_iterator_range(col,col+nnz),
                                          amgcl::make_iterator_range(val,val+nnz));
        auto b=amgcl::make_iterator_range(rhs,rhs+n);
        auto y=amgcl::make_iterator_range(x,x+n);
        auto limits = parameters(false).solver;
        if (trial) limits.maxiter = 40;
        const auto [iters,err]= h ? h->solver(A,b,y) :
            amgcl::solver::cg<Backend>(n,limits)(A,diagonal,b,y);
        if (!std::isfinite(err) || iters>=limits.maxiter) return -2;
        double r2=0., b2=0.;
        #pragma omp parallel for reduction(+:r2,b2)
        for (int i=0; i<n; ++i) {
            double ax=0.;
            for (int k=ptr[i]; k<ptr[i+1]; ++k) ax+=val[k]*x[col[k]];
            const double residual=rhs[i]-ax;
            r2+=residual*residual;
            b2+=rhs[i]*rhs[i];
        }
        if (!std::isfinite(r2) || !std::isfinite(b2) ||
            std::sqrt(r2)>1e-10*(1.+std::sqrt(b2))) return -6;
        return static_cast<int>(iters);
    } catch (const std::bad_alloc&) { return -8; }
      catch (...) { return -3; }
}
}

int solve_current(void *handle,int n,int nnz,const int *ptr,const int *col,
                  const double *val,const double *rhs,double *x) noexcept {
    if (!handle) return -1;
    auto &h=*static_cast<Handle*>(handle);
    SolverLease lease(h);
    if (!lease.count) return -7;
    return solve_checked(&h,lease.count,n,nnz,ptr,col,val,rhs,x);
}

int solve_diagonal(int threads,int n,int nnz,const int *ptr,const int *col,
                   const double *val,const double *rhs,double *x) noexcept {
    return solve_checked(nullptr,threads,n,nnz,ptr,col,val,rhs,x);
}

// Match FrozenFactor's bounded Jacobi trial before constructing a hierarchy.
// A failed trial discards x and solves the very same step again using AMG.
int solve_diagonal_short(int threads,int n,int nnz,const int *ptr,const int *col,
                         const double *val,const double *rhs,double *x) noexcept {
    return solve_checked(nullptr,threads,n,nnz,ptr,col,val,rhs,x,true);
}
