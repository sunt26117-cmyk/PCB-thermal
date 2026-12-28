// Independent FP64 reductions over raster faces and thermal leaves.
// Build with /fp:precise. Never reduce the intervals of a single face in parallel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

using Index = std::int64_t;
using Byte = std::uint8_t;

struct Raster {
    int layers, rows, cols;
    double pixel, y0, dx, dy;
    const int* labels;
    const Byte *blockedX, *blockedY;
    const Index *origin, *sizes;
    double step(int a) const { return a == 0 ? dx : dy; }
    int dim(int a) const { return a == 0 ? cols : rows; }
    Index offset(int layer, int x, int y) const {
        return (Index(layer) * rows + y) * cols + x;
    }

    bool crosses(int layer, int axis, int side, int t, bool boundary) const {
        const int x = axis ? t : side;
        const int y = axis ? side : t;
        const Index id = offset(layer, x, y);
        const int label = labels[id];
        if (label <= 0 || !boundary) return label > 0;
        if (axis)
            return labels[id - cols] == label &&
                   !blockedY[(Index(layer) * (rows - 1) + y - 1) * cols + x];
        return labels[id - 1] == label &&
               !blockedX[(Index(layer) * rows + y) * (cols - 1) + x - 1];
    }

    // Label comparisons are within the layer, never between layers.
    bool mixed(Index i) const {
        const Index x = origin[2*i], y = origin[2*i+1], s = sizes[i];
        const auto clip = [](double value, int limit) {
            return int(std::clamp(value, 0., double(limit)));
        };
        const int x0 = clip(std::ceil(x * dx / pixel - 1e-9), cols);
        const int x1 = clip(std::floor((x+s) * dx / pixel + 1e-9), cols);
        const int y1 = clip(std::ceil((y * dy - y0) / pixel - 1e-9), rows);
        const int y2 = clip(std::floor(((y+s) * dy - y0) / pixel + 1e-9), rows);
        if (x0 >= x1 || y1 >= y2 || (x0+1 == x1 && y1+1 == y2)) return false;
        for (int k=0; k<layers; ++k) {
            int first = 0;
            for (int r=y1; r<y2; ++r) {
                const int* line = labels + offset(k, 0, r);
                for (int c=x0; c<x1; ++c) {
                    const int label = line[c];
                    if (label <= 0) continue;
                    if (first && first != label) return true;
                    first = label;
                }
            }
        }
        return false;
    }

    void face(Index i, Index j, int a, double* out, int stride) const {
        const int b = 1-a;
        const double normal = std::max(origin[2*i+a], origin[2*j+a]) * step(a) - (a ? y0 : 0.);
        const double low = origin[2*j+b] * step(b) - (b ? y0 : 0.);
        const double width = sizes[j] * step(b);
        const double u = normal/pixel, t0 = low/pixel, t1 = (low+width)/pixel;
        const double tol = 1e-7 * pixel;
        const double nearest = std::nearbyint(u);
        const bool boundary = std::abs(u-nearest)*pixel <= tol;
        const double pos = boundary ? nearest : std::floor(u);
        if (pos < (boundary ? 1 : 0) || pos >= dim(a)) return;
        const int side = int(pos);
        const double start = std::nearbyint(t0);
        if (boundary && std::abs(t0-start)*pixel <= tol && std::abs(width-pixel) <= tol) {
            if (start < 0 || start >= dim(b)) return;
            for (int k=0; k<layers; ++k)
                if (crosses(k, a, side, int(start), true)) out[Index(k)*stride] = width;
            return;
        }
        const int begin = int(std::clamp(std::floor(t0 + 1e-12), 0., double(dim(b))));
        const int end = int(std::clamp(std::ceil(t1 - 1e-12), 0., double(dim(b))));
        for (int k=0; k<layers; ++k) {
            double sum = 0.;
            for (int t=begin; t<end; ++t) {
                if (crosses(k, a, side, t, boundary)) {
                    const double overlap = std::min(t1, t+1.) - std::max(t0, double(t));
                    if (overlap > 0.) sum += overlap;
                }
            }
            out[Index(k)*stride] = sum * pixel;
        }
    }
};

// A null output requests the mixed-island count. Every index is range checked
// before a face can refer to a leaf. Negative return codes trigger CPU fallback.
extern "C" __declspec(dllexport) int raster_v2(
    int threads, int layers, int rows, int cols, double pixel, double y0, double dx, double dy,
    const int* labels, const Byte* bx, const Byte* by, int count,
    const Index* origin, const Index* sizes, int nfaces, const Index* faces, double* widths, int stride) {
    if (threads < 1 || threads > 8 || layers < 1 || rows < 1 || cols < 1 ||
        !labels || !origin || !sizes || count < 1 || nfaces < 0 ||
        pixel <= 0 || dx <= 0 || dy <= 0) return -1;
    const Raster raster{layers, rows, cols, pixel, y0, dx, dy, labels, bx, by, origin, sizes};
    if (!widths) {
        int mixed = 0;
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:mixed)
        for (int i=0; i<count; ++i) mixed += int(raster.mixed(i));
        return mixed;
    }
    if (!faces || !bx || !by || stride < nfaces) return -1;
    int invalid = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:invalid)
    for (int f=0; f<nfaces; ++f) {
        const Index *row = faces + Index(3)*f;
        if (row[0]<0 || row[0]>=count || row[1]<0 || row[1]>=count || row[2]<0 || row[2]>1)
            ++invalid;
        else raster.face(row[0], row[1], int(row[2]), widths+f, stride);
    }
    return invalid ? -2 : 0;
}
