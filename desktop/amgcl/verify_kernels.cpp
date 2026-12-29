// Standalone check. Keep the anonymous-namespace kernels out of the public DLL ABI.
#include "amg_cpu.cpp"
#include <cstring>
#include <iostream>
#include <random>

int main() {
    std::mt19937 rng(8);
    std::uniform_real_distribution<double> unit(-1., 1.);
    std::vector<double> x(4101);
    for (auto &v : x) v = unit(rng);
    int idx[22];
    double val[22];
    std::ptrdiff_t ptr[2]{3,3};
    struct Row {
        std::ptrdiff_t *ptr;
        int *col;
        double *val;
    } row{ptr,idx,val};
    for (int trial=0; trial<1000; ++trial) {
        for (int k=0; k<22; ++k) {
            idx[k] = int(rng()%x.size());
            val[k] = std::ldexp(unit(rng),int(rng()%121)-60);
        }
        for (int width=1; width<=18; ++width) {
            ptr[1] = ptr[0] + width;
            const double actual = Jacobi<Backend>::dot_row(row,0,x);
            const double reference = amgcl::backend::detail::crs_row_dot_impl<double>::apply(
                idx,val,x,ptr[0],ptr[1]);
            if (std::memcmp(&actual,&reference,sizeof actual)) return 1;
        }
    }
    std::cout << "CSR row parity: 18000 exact" << std::endl;
#if defined(_M_X64) || defined(__SSE2__)
    // MSVC long double has 53 significand bits. Use exact integer products
    // and an int64 reference even on Windows. 650003 * 2^40 < 2^63.
    constexpr int nmax = 650003;
    std::vector<double> a(nmax+1), b(nmax+1);
    std::vector<std::int64_t> exact(nmax+1), absolute(nmax+1);
    for (int i=1; i<=nmax; ++i) {
        const int u = int(rng() % (1<<21)) - (1<<20);
        // Force the long case through opposite-sign partials larger than
        // 2^53 instead of only testing exactly representable partial sums.
        const int v = i <= 4097 ? int(rng() % (1<<21)) - (1<<20)
                                : (i < nmax/3 ? -u : u);
        const auto term = std::int64_t(u)*v;
        a[i] = u;
        b[i] = v;
        exact[i] = exact[i-1] + term;
        absolute[i] = absolute[i-1] + std::abs(term);
    }
    if (exact[nmax] < (std::int64_t(1)<<53)) return 4;
    double worst = 0.;
    omp_set_dynamic(0);
    for (int threads : {1,2,4,8}) {
        omp_set_num_threads(threads);
        for (int n : {1,2,3,4,5,7,8,9,15,19,31,65,99,511,4097,nmax}) {
            // Unaligned arrays, uneven splits and empty segments.
            auto lhs = amgcl::make_iterator_range(a.data()+1,a.data()+1+n);
            auto rhs = amgcl::make_iterator_range(b.data()+1,b.data()+1+n);
            const double dot = FourDot{}(lhs,rhs);
            if (!std::isfinite(dot) || dot != FourDot{}(lhs,rhs) ||
                    dot != FourDot{}(rhs,lhs) || !(FourDot{}(lhs,lhs)>0.)) return 2;
            worst = std::max(worst,std::abs(dot-double(exact[n]))/double(absolute[n]));
        }
    }
    std::cout << "FP64 dot max absolute error / sum absolute products: " << worst << std::endl;
    if (worst > 4*std::numeric_limits<double>::epsilon()) return 3;
#endif
    return 0;
}
