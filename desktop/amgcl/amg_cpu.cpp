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
#include <limits>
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
// SSE2 is part of the Windows x64 baseline. No AVX or fast-math required.
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif
namespace {
// Mirrors the absolute native limits in solver/adaptive/native_amg.py.
// The host checks the selected route and process memory before calling us.
constexpr int max_rows = 3000000;
constexpr int max_nnz = 24000000;
// Only the primary thread records its team, inside a fine-grid PCG
// preconditioner application. Failed calls and exact initial guesses never
// publish a sample from a validation or setup loop.
struct KernelSample {
    int rows = 0;
    int minimum = 0;
    int published = 0;
    void observe(int n) noexcept {
        if (n != rows) return;
        const int team = omp_get_num_threads();
        if (!minimum || team < minimum) minimum = team;
    }
};
thread_local KernelSample kernel;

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
    template<class M, class X>
    static double dot_row(const M& a, int i, const X& x) {
        // Keep the pinned builtin backend's exact row summation order.
#if !defined(__AVX2__) || !defined(__FMA__)
        const auto b = a.ptr[i], width = a.ptr[i+1] - b;
        if (width == 6 || width == 7) {
            const auto *v = a.val + b;
            const auto *c = a.col + b;
            // Same four partial sums and final binary tree as
            // backend/detail/matrix_ops.hpp (no AVX2/FMA specialization).
            double s0 = 0., s1 = 0., s2 = 0., s3 = 0.;
            s0 += v[0]*x[c[0]];
            s1 += v[1]*x[c[1]];
            s2 += v[2]*x[c[2]];
            s3 += v[3]*x[c[3]];
            s0 += v[4]*x[c[4]];
            s1 += v[5]*x[c[5]];
            if (width == 7) s2 += v[6]*x[c[6]];
            return (s0 + s1) + (s2 + s3);
        }
#endif
        return amgcl::backend::detail::crs_row_dot_impl<double>::apply(
            a.col, a.val, x, a.ptr[i], a.ptr[i+1]);
    }
    template<class M, class R, class X, class T>
    void apply_pre(const M& a, const R& rhs, X& x, T& tmp) const {
        const int n = static_cast<int>(a.nrows);
        const auto& d = *this->dia;
        if (!first) {
            // apply() clears every correction before the single V-cycle,
            // including the coarse correction before restriction recurses.
            // Skip reading an entire CSR and writing tmp to form rhs - A*0.
            const double weight = this->prm.damping;
            #pragma omp parallel
            {
                #pragma omp master
                { kernel.observe(n); }
                #pragma omp for
                for (int i=0; i<n; ++i) x[i] = weight*d[i]*rhs[i];
            }
            return;
        }
        // AMGCL apply() clears each level's correction before its one V-cycle.
        // Alternate the existing buffers. The implicit barrier between sweeps
        // is essential: every row reads its neighbours' previous corrections.
        #pragma omp parallel
        {
            #pragma omp master
            { kernel.observe(n); }
            #pragma omp for
            for (int i=0; i<n; ++i) tmp[i] = first*d[i]*rhs[i];
            #pragma omp for
            for (int i=0; i<n; ++i)
                x[i] = second*d[i]*(rhs[i] - dot_row(a, i, tmp)) + tmp[i];
        }
    }
    template<class M, class R, class X, class T>
    void apply_post(const M& a, const R& rhs, X& x, T& tmp) const {
        if (!first) return Base::apply_post(a, rhs, x, tmp);
        // Reverse order for an adjoint post-sweep and a symmetric preconditioner.
        const int n = static_cast<int>(a.nrows);
        const auto& d = *this->dia;
        #pragma omp parallel
        {
            #pragma omp master
            { kernel.observe(n); }
            #pragma omp for
            for (int i=0; i<n; ++i)
                tmp[i] = second*d[i]*(rhs[i] - dot_row(a, i, x)) + x[i];
            #pragma omp for
            for (int i=0; i<n; ++i)
                x[i] = first*d[i]*(rhs[i] - dot_row(a, i, tmp)) + tmp[i];
        }
    }
};
using Backend = amgcl::backend::builtin<double,int,std::ptrdiff_t>;
using AMG = amgcl::amg<Backend,amgcl::coarsening::smoothed_aggregation,Jacobi>;
#if defined(_M_X64) || defined(__SSE2__)
// The hot loop has four independent Kahan recurrences, all in FP64. The
// order differs from the builtin one-stream sum. Merge the main parts and
// low parts in a fixed order with Neumaier compensation. No omp reduction
// or completion-order dependent accumulation. No changed stopping gates.
struct FourDot {
    struct Partial {
        double sum = 0., correction = 0.;
        void add(double v) noexcept {
            const double t = sum + v;
            correction += std::abs(sum) >= std::abs(v) ?
                (sum - t) + v : (v - t) + sum;
            sum = t;
        }
    };

    static Partial segment(const double *x, const double *y,
                           int first, int last) noexcept {
        __m128d a = _mm_setzero_pd(), b = _mm_setzero_pd();
        __m128d ca = _mm_setzero_pd(), cb = _mm_setzero_pd();
        int i = first;
        for (; i + 4 <= last; i += 4) {
            const __m128d pa = _mm_mul_pd(_mm_loadu_pd(x+i), _mm_loadu_pd(y+i));
            const __m128d pb = _mm_mul_pd(_mm_loadu_pd(x+i+2), _mm_loadu_pd(y+i+2));
            const __m128d da = _mm_sub_pd(pa, ca), db = _mm_sub_pd(pb, cb);
            const __m128d ta = _mm_add_pd(a, da), tb = _mm_add_pd(b, db);
            ca = _mm_sub_pd(_mm_sub_pd(ta, a), da);
            cb = _mm_sub_pd(_mm_sub_pd(tb, b), db);
            a = ta;
            b = tb;
        }
        double high[4], low[4];
        _mm_storeu_pd(high, a);   _mm_storeu_pd(high+2, b);
        _mm_storeu_pd(low, ca);   _mm_storeu_pd(low+2, cb);
        Partial out;
        for (int k=0; k<4; ++k) out.add(high[k]);
        for (int k=0; k<4; ++k) out.add(-low[k]);
        for (; i<last; ++i) out.add(x[i]*y[i]);
        return out;
    }

    // Both vector types used in these CG calls have contiguous storage.
    static const double *data(const Backend::vector &v) noexcept { return v.data(); }
    template<class T>
    static const double *data(const amgcl::iterator_range<T*> &v) noexcept { return v.begin(); }
    template<class X, class Y>
    double operator()(const X& a, const Y& b) const {
        const int count = omp_get_max_threads();
        if (count < 1 || count > 64 || a.size() > static_cast<std::size_t>(max_rows))
            return amgcl::backend::inner_product(a,b);
        const int n = static_cast<int>(a.size());
        const double *x = data(a), *y = data(b);
        Partial sums[64]{};
        // Inherit ThreadScope's team limit. Split by the *actual* team so
        // a smaller dynamic team cannot miss the last part of the input.
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num(), team = omp_get_num_threads();
            sums[tid] = segment(x,y,n*tid/team,n*(tid+1)/team);
        }
        Partial total;
        for (int t=0; t<count; ++t) {
            total.add(sums[t].sum);
            total.add(sums[t].correction);
        }
        return total.sum + total.correction;
    }
    int rank() const noexcept { return 0; }
};
using CG = amgcl::solver::cg<Backend,FourDot>;
#else
using CG = amgcl::solver::cg<Backend>;
#endif
using Solver = amgcl::make_solver<AMG,CG>;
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
    if (m.npre != 1 || m.npost != 1 || m.pre_cycles != 1 || m.ncycle != 1)
        throw std::logic_error("Zero-start adapter requires a single symmetric V-cycle");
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

// A large C/dt on an unrelated row must never mask a one-sided conductance.
// Applying the previous relative tolerance to each pair also satisfies the
// previous global bound. Missing entries have the mathematical value zero.
template<class Offset>
bool symmetric_entry(const Offset *ptr, const int *col, const double *val,
                     int i, int j, double v, bool exact=false) {
    int low=static_cast<int>(ptr[j]), high=static_cast<int>(ptr[j+1]);
    while (low<high) {
        const int mid=low+(high-low)/2;
        if (col[mid]<i) low=mid+1;
        else high=mid;
    }
    const double mirror=(low<ptr[j+1] && col[low]==i) ? val[low] : 0.;
    return v==mirror || (!exact && std::abs(v-mirror) <= 1e-12*std::max(std::abs(v),std::abs(mirror)));
}

// Validate all row pointers before any indirect lookup. Setup and standalone
// diagonal CG share the canonical CSR guard. Only the latter additionally
// requires strict diagonal dominance and a finite reciprocal at every node.
int check_full(int n, int nnz, const int *ptr, const int *col, const double *val,
               const double *rhs=nullptr, const double *x=nullptr, double *inv=nullptr) {
    if (ptr[0]!=0 || ptr[n]!=nnz) return -4;
    for (int i=0; i<n; ++i) if (ptr[i]>=ptr[i+1]) return -4;
    int invalid=0;
    #pragma omp parallel for reduction(|:invalid)
    for (int i=0; i<n; ++i) {
        double diag=0., off=0.;
        if (inv && (!std::isfinite(rhs[i]) || !std::isfinite(x[i]))) invalid=1;
        for (int k=ptr[i]; k<ptr[i+1]; ++k) {
            const int j=col[k];
            const double v=val[k];
            if (j<0 || j>=n || (k>ptr[i] && col[k-1]>=j) || !std::isfinite(v)) {
                invalid=1;
                continue;
            }
            if (i==j) diag=v;
            else {
                if (!symmetric_entry(ptr,col,val,i,j,v)) invalid=1;
                if (inv) off+=std::abs(v);
            }
        }
        if (!(diag>off)) invalid=1;
        else if (inv) {
            inv[i]=1./diag;
            if (!std::isfinite(inv[i])) invalid=1;
        }
    }
    return invalid ? -5 : 0;
}

// The hierarchy privately owns the validated, canonical fine matrix. Compare
// all offsets, columns and values exactly on every call. An unchanged entry
// inherits its checks. If either member of a pair changes, that member looks
// up its mirror in today's values. Never index through untrusted offsets.
int check_current(const Backend::matrix &ref, int n, int nnz, const int *ptr,
                  const int *col, const double *val, const double *rhs, const double *x) {
    if (static_cast<size_t>(nnz)!=ref.nnz || ptr[n]!=nnz) return -4;
    int invalid=0;
    #pragma omp parallel for reduction(|:invalid)
    for (int i=0; i<n; ++i) {
        if (ptr[i]!=ref.ptr[i]) invalid|=1;
        if (!std::isfinite(rhs[i]) || !std::isfinite(x[i])) invalid|=2;
        for (auto k=ref.ptr[i]; k<ref.ptr[i+1]; ++k) {
            const int j=ref.col[k];
            if (col[k]!=j) invalid|=1;
            const double v=val[k];
            if (v==ref.val[k]) continue;
            if (!std::isfinite(v) ||
                (i==j ? !(v>0.) : !symmetric_entry(ref.ptr,ref.col,val,i,j,v)))
                invalid|=2;
        }
    }
    return (invalid&1) ? -4 : (invalid ? -5 : 0);
}
}

static void* build(int n,const int *ptr,const int *col,const double *val,int threads,bool polynomial) noexcept {
    try {
        if (n<=0 || n>max_rows || !ptr || !col || !val || ptr[0]!=0 ||
            ptr[n]<n || ptr[n]>max_nnz || threads<1 || threads>64)
            return nullptr;
        ThreadScope scope(threads);
        if (check_full(n,ptr[n],ptr,col,val)) return nullptr;
        return new Handle(n,threads,ptr,col,val,polynomial);
    } catch (...) { return nullptr; }
}

void* create(int n,const int *ptr,const int *col,const double *val,int threads) noexcept {
    return build(n,ptr,col,val,threads,false);
}

void* create_chebyshev(int n,const int *ptr,const int *col,const double *val,int threads) noexcept {
    return build(n,ptr,col,val,threads,true);
}

extern "C" int last_kernel_threads() noexcept { return kernel.published; }
int last_team_threads() noexcept { return last_kernel_threads(); }

int solve(void *handle,const double *rhs,double *x) noexcept {
    kernel = {};
    try {
        if(!handle || !rhs || !x || rhs==x) return -1;
        auto& h = *static_cast<Handle*>(handle);
        SolverLease lease(h);
        if (!lease.count) return -7;
        ThreadScope scope(lease.count);
        kernel.rows = h.n;
        auto b = amgcl::make_iterator_range(rhs,rhs+h.n);
        auto y = amgcl::make_iterator_range(x,x+h.n);
        auto [iters,err] = h.solver(b,y);
        if(!std::isfinite(err)) return -2;
        int failed = 0;
        const int n = h.n;
        #pragma omp parallel for reduction(|:failed)
        for (int i=0; i<n; ++i) if (!std::isfinite(x[i])) failed = 1;
        if (failed) return -2;
        if (iters && iters < h.solver.solver().prm.maxiter) kernel.published = kernel.minimum;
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
        #pragma omp parallel
        {
            #pragma omp master
            { kernel.observe(n); }
            #pragma omp for
            for (int i=0;i<n;++i) y[i]=inv[i]*x[i];
        }
    }
};

// Only D^-1 and AMGCL's r,s,p,q survive between calls. The current matrix
// check always writes D^-1. CG overwrites r,s,p,q before their first use.
struct DiagonalWorkspace {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Diagonal diagonal;
    CG cg;
    explicit DiagonalWorkspace(int n) : diagonal(n), cg(n,parameters(false).solver) {}
};

// Looking up each PCB-to-enclosure entry in a long macro row would cost
// O(n log n). Instead, match every nonzero below the diagonal to its
// transpose in a short PCB row (or one of at most three D rows). Strictly
// sorted rows make this injective. Equal nonzero counts then exclude any
// unmatched upper entries. Stored zeros still agree with implicit zeros.
int check_border(int n, int nnz, const int *ptr, const int *col, const double *val,
                 const double *rhs, const double *x, bool exact=false) {
    if (ptr[0]!=0 || ptr[n]!=nnz) return -4;
    for (int i=0; i<n; ++i) if (ptr[i]>=ptr[i+1]) return -4;
    int invalid=0, balance=0;
    #pragma omp parallel for reduction(|:invalid) reduction(+:balance)
    for (int i=0; i<n; ++i) {
        if (!std::isfinite(rhs[i]) || !std::isfinite(x[i])) invalid=1;
        double diag=0.;
        for (int k=ptr[i]; k<ptr[i+1]; ++k) {
            const int j=col[k];
            const double v=val[k];
            if (j<0 || j>=n || (k>ptr[i] && col[k-1]>=j) || !std::isfinite(v)) {
                invalid=1;
                continue;
            }
            if (j==i) diag=v;
            else if (v!=0.) {
                balance += j<i ? 1 : -1;
                if (j<i && !symmetric_entry(ptr,col,val,i,j,v,exact)) invalid=1;
            }
        }
        if (!(diag>0.)) invalid=1;
    }
    return invalid || balance ? -5 : 0;
}

// A steady operator has no C/dt. A row can have zero grounding, or a
// small negative row sum from assembly roundoff. A tolerance alone cannot
// prove positivity when two parts of the board share a very weak link.
// Certify a lower bound K >= L(forest) + diag(slack) without changing K.
int check_steady(int n, int nnz, const int *ptr, const int *col, const double *val,
                 const double *rhs, const double *x, double *inv) {
    const int status = check_border(n,nnz,ptr,col,val,rhs,x,true);
    if (status) return status;
    const double inf = std::numeric_limits<double>::infinity();
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> slack(n);
    int invalid = 0;
    #pragma omp parallel for reduction(|:invalid)
    for (int i=0; i<n; ++i) {
        double diag=0., sum=0., corr=0.;
        for (int k=ptr[i]; k<ptr[i+1]; ++k) {
            const double v=val[k];
            if (col[k]==i) diag=v;
            else if (v>0.) invalid=1;
            // FastTwoSum with the larger addend first. Accumulate the
            // low parts toward -infinity, including on long shell rows.
            const double t=sum+v;
            const double error=std::abs(sum)>=std::abs(v) ? (sum-t)+v : (v-t)+sum;
            if (error!=0.) corr=std::nextafter(corr+error,-inf);
            sum=t;
        }
        inv[i]=1./diag;
        const double lower=corr==0. ? sum : std::nextafter(sum+corr,-inf);
        const double noise=8.*eps*(ptr[i+1]-ptr[i])*diag;
        if (!std::isfinite(inv[i]) || !std::isfinite(lower) || lower < -noise) invalid=1;
        // Never count roundoff as an anchor or forgive a negative sum.
        slack[i]=lower>noise ? lower : std::min(lower,0.);
    }
    if (invalid) return -5;

    // Multi-source BFS retains only edges to parents. All omitted edges
    // are positive semidefinite Laplacians. Stored zeros do not connect.
    std::vector<int> parent(n,-1), edge(n), order(n);
    int end=0;
    for (int i=0; i<n; ++i) if (slack[i]>0.) order[end++]=i;
    const int roots=end;
    for (int t=0; t<end; ++t) {
        const int i=order[t];
        for (int k=ptr[i]; k<ptr[i+1]; ++k) {
            const int j=col[k];
            // If the child's own deficit already consumes this edge, it
            // cannot have a positive pivot. Allow a later, stronger path.
            if (slack[j]>val[k] && slack[j]<=0. && parent[j]<0) {
                parent[j]=i;
                edge[j]=k;
                order[end++]=j;
            }
        }
    }
    if (end!=n) return -9;
    // Eliminate leaves first. Removing a child with slack -d over edge w
    // costs its parent d/(1-d/w). Round the cost up and the balance down.
    for (int t=n-1; t>=roots; --t) {
        const int j=order[t];
        const double d=-slack[j];
        if (d==0.) continue;
        const double w=-val[edge[j]];
        const double denominator=std::nextafter(1.-std::nextafter(d/w,inf),-inf);
        if (!(denominator>0.)) return -9;
        const double cost=std::nextafter(d/denominator,inf);
        const int i=parent[j];
        slack[i]=std::nextafter(slack[i]-cost,-inf);
    }
    for (int t=0; t<roots; ++t) if (!(slack[order[t]]>0.)) return -9;
    return 0;
}

// Fixed SPD preconditioner for one PCG solve: one symmetric PCB V-cycle
// and an independent exact solve on the current enclosure principal block.
// All cross-couplings stay in the full, borrowed operator used by CG.
struct BorderBlock {
    const Handle *pcb;
    int width;
    double L[3][3]{};

    bool factor(const int *ptr, const int *col, const double *val) {
        // check_border has verified canonical ordering and pairwise symmetry.
        // Only the last few entries of each dense border row belong to D.
        const int m = pcb->n;
        for (int i=0; i<width; ++i) {
            const int row = m+i;
            for (int k=ptr[row+1]-1; k>=ptr[row] && col[k]>=m; --k)
                L[i][col[k]-m] = val[k];
            for (int j=0; j<=i; ++j) {
                double v = L[i][j];
                for (int k=0; k<j; ++k) v -= L[i][k]*L[j][k];
                if (j == i) {
                    // Cancellation can leave a positive roundoff pivot even
                    // for identical rows. Require a resolved local pivot.
                    if (!(v > 16*std::numeric_limits<double>::epsilon()*L[i][i])) return false;
                    L[i][i] = std::sqrt(v);
                } else {
                    L[i][j] = v/L[j][j];
                }
                if (!std::isfinite(L[i][j])) return false;
            }
        }
        return true;
    }

    template<class X, class Y> void apply(const X &rhs, Y &x) const {
        const int m = pcb->n;
        auto b = amgcl::make_iterator_range(rhs.data(), rhs.data()+m);
        auto y = amgcl::make_iterator_range(x.data(), x.data()+m);
        pcb->solver.precond().apply(b,y);
        for (int i=0; i<width; ++i) {
            double v = rhs[m+i];
            for (int j=0; j<i; ++j) v -= L[i][j]*x[m+j];
            x[m+i] = v/L[i][i];
        }
        for (int i=width-1; i>=0; --i) {
            double v = x[m+i];
            for (int j=i+1; j<width; ++j) v -= L[j][i]*x[m+j];
            x[m+i] = v/L[i][i];
        }
    }
};

// Borrow the caller's current CSR for one solve. With no hierarchy only five
// length-n vectors are allocated (inverse diagonal and AMGCL CG's r,s,p,q).
int solve_checked(Handle *h, int count, int n, int nnz, const int *ptr, const int *col,
                  const double *val, const double *rhs, double *x, bool trial=false, int border=0,
                  bool steady=false, DiagonalWorkspace *workspace=nullptr) noexcept {
    kernel = {};
    try {
        if (!ptr || !col || !val || !rhs || !x || count<1 || count>64 ||
            n<1 || n>max_rows || nnz<n || nnz>max_nnz) return -1;
        if (reinterpret_cast<std::uintptr_t>(ptr)%alignof(int) ||
            reinterpret_cast<std::uintptr_t>(col)%alignof(int) ||
            reinterpret_cast<std::uintptr_t>(val)%alignof(double) ||
            reinterpret_cast<std::uintptr_t>(rhs)%alignof(double) ||
            reinterpret_cast<std::uintptr_t>(x)%alignof(double)) return -1;
        if (h && n-border!=h->n) return -4;
        const size_t xbytes = size_t(n)*sizeof(double);
        if (overlaps(x,xbytes,rhs,xbytes) || overlaps(x,xbytes,val,size_t(nnz)*sizeof(double)) ||
            overlaps(x,xbytes,col,size_t(nnz)*sizeof(int)) || overlaps(x,xbytes,ptr,(size_t(n)+1)*sizeof(int)))
            return -1;
        ThreadScope threads(count);
        Diagonal local(h || workspace ? 0 : n);
        auto &diagonal = workspace ? workspace->diagonal : local;
        BorderBlock block{h,border};
        const int status = steady ? check_steady(n,nnz,ptr,col,val,rhs,x,diagonal.inv.data()) :
            border ? check_border(n,nnz,ptr,col,val,rhs,x) :
            h ? check_current(h->solver.system_matrix(),n,nnz,ptr,col,val,rhs,x) :
                check_full(n,nnz,ptr,col,val,rhs,x,diagonal.inv.data());
        if (status) return status;
        if (border && !block.factor(ptr,col,val)) return -5;
        kernel.rows = n-border;
        // The AMGCL tuple adapter stores sizes and iterators inline and enables
        // the native OpenMP sparse operations. It neither owns nor copies CSR.
        const auto A = std::make_tuple(n, amgcl::make_iterator_range(ptr,ptr+size_t(n)+1),
                                          amgcl::make_iterator_range(col,col+nnz),
                                          amgcl::make_iterator_range(val,val+nnz));
        auto b=amgcl::make_iterator_range(rhs,rhs+n);
        auto y=amgcl::make_iterator_range(x,x+n);
        auto limits = parameters(false).solver;
        if (trial) limits.maxiter = 40;
        if (workspace) workspace->cg.prm.maxiter = limits.maxiter;
        const auto [iters,err] = border ? CG(n,limits)(A,block,b,y) :
            h ? h->solver(A,b,y) : workspace ? workspace->cg(A,diagonal,b,y) :
            CG(n,limits)(A,diagonal,b,y);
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
        if (iters) kernel.published = kernel.minimum;
        return static_cast<int>(iters);
    } catch (const std::bad_alloc&) { return -8; }
      catch (...) { return -3; }
}
}

int solve_current(void *handle,int n,int nnz,const int *ptr,const int *col,
                  const double *val,const double *rhs,double *x) noexcept {
    kernel = {};
    if (!handle) return -1;
    auto &h=*static_cast<Handle*>(handle);
    SolverLease lease(h);
    if (!lease.count) return -7;
    return solve_checked(&h,lease.count,n,nnz,ptr,col,val,rhs,x);
}

// Restricted to exploratory transient loads selected by the CPU caller.
// Keep the native and independent SciPy residual gates unchanged.
int solve_estimate_current(void *handle,int n,int nnz,const int *ptr,const int *col,
                           const double *val,const double *rhs,double *x) noexcept {
    kernel = {};
    if (!handle) return -1;
    auto &h=*static_cast<Handle*>(handle);
    SolverLease lease(h);
    if (!lease.count) return -7;
    auto &tol=h.solver.solver().prm.abstol;
    const double previous=tol;
    tol=2.e-11;
    const int result=solve_checked(&h,lease.count,n,nnz,ptr,col,val,rhs,x);
    tol=previous;
    return result;
}

int solve_border_current(void *handle,int border,int n,int nnz,const int *ptr,const int *col,
                         const double *val,const double *rhs,double *x) noexcept {
    kernel = {};
    const auto limit = std::numeric_limits<std::uintptr_t>::max();
    const auto addr = reinterpret_cast<std::uintptr_t>(handle);
    if (!handle || addr%alignof(Handle) || addr>limit-sizeof(Handle) ||
        (border!=1 && border!=3) || n<=border || n>max_rows || nnz<n || nnz>max_nnz) return -1;
    // A lease writes to the handle, so all buffers must be separate from it.
    const auto separate = [&](const auto *p, size_t count) {
        const size_t bytes = count*sizeof(*p);
        return p && reinterpret_cast<std::uintptr_t>(p)<=limit-bytes &&
               !overlaps(p,bytes,handle,sizeof(Handle));
    };
    if (!separate(ptr,size_t(n)+1) || !separate(col,nnz) || !separate(val,nnz) ||
        !separate(rhs,n) || !separate(x,n)) return -1;
    auto &h=*static_cast<Handle*>(handle);
    SolverLease lease(h);
    if (!lease.count) return -7;
    return solve_checked(&h,lease.count,n,nnz,ptr,col,val,rhs,x,false,border);
}

int solve_diagonal(int threads,int n,int nnz,const int *ptr,const int *col,
                   const double *val,const double *rhs,double *x) noexcept {
    return solve_checked(nullptr,threads,n,nnz,ptr,col,val,rhs,x);
}

int solve_diagonal_steady(int threads,int n,int nnz,const int *ptr,const int *col,
                          const double *val,const double *rhs,double *x) noexcept {
    return solve_checked(nullptr,threads,n,nnz,ptr,col,val,rhs,x,false,0,true);
}

// Match FrozenFactor's bounded Jacobi trial before constructing a hierarchy.
// A failed trial discards x and solves the very same step again using AMG.
int solve_diagonal_short(int threads,int n,int nnz,const int *ptr,const int *col,
                         const double *val,const double *rhs,double *x) noexcept {
    return solve_checked(nullptr,threads,n,nnz,ptr,col,val,rhs,x,true);
}

void *create_diagonal_workspace(int threads,int n) noexcept {
    if (threads<1 || threads>64 || n<1 || n>max_rows) return nullptr;
    try {
        ThreadScope scope(threads);
        return new DiagonalWorkspace(n);
    } catch (...) { return nullptr; }
}

int solve_diagonal_workspace(void *workspace,int mode,int threads,int n,int nnz,
                             const int *ptr,const int *col,const double *val,
                             const double *rhs,double *x) noexcept {
    kernel = {};
    const auto limit = std::numeric_limits<std::uintptr_t>::max();
    const auto addr = reinterpret_cast<std::uintptr_t>(workspace);
    if (!workspace || addr%alignof(DiagonalWorkspace) || addr>limit-sizeof(DiagonalWorkspace) ||
        mode<0 || mode>2 || n<1 || n>max_rows || nnz<n || nnz>max_nnz) return -1;
    const auto separate = [&](const auto *p, size_t count) {
        const size_t bytes = count*sizeof(*p);
        return p && reinterpret_cast<std::uintptr_t>(p)<=limit-bytes &&
               !overlaps(p,bytes,workspace,sizeof(DiagonalWorkspace));
    };
    if (!separate(ptr,size_t(n)+1) || !separate(col,nnz) || !separate(val,nnz) ||
        !separate(rhs,n) || !separate(x,n)) return -1;
    auto &w=*static_cast<DiagonalWorkspace*>(workspace);
    if (w.busy.test_and_set(std::memory_order_acquire)) return -7;
    const int result = w.diagonal.inv.size()!=size_t(n) ? -4 :
        solve_checked(nullptr,threads,n,nnz,ptr,col,val,rhs,x,mode==1,0,mode==2,&w);
    w.busy.clear(std::memory_order_release);
    return result;
}

void destroy_diagonal_workspace(void *workspace) noexcept {
    delete static_cast<DiagonalWorkspace*>(workspace);
}
