// Continuous 2D DDA matching generate_dual_costmap.raytrace_free.
// Inputs are a square int8 grid and finite, range-limited double XY endpoints.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" void trace_v1(int8_t* grid, int n, double x, double y,
                         const double* ends, size_t count, uint8_t* visited) {
    const double inf = std::numeric_limits<double>::infinity();
    const double upper = std::nextafter(double(n), 0.);
    if (!(x >= 0 && x < n && y >= 0 && y < n)) return;
    auto index = [n](int i, int j) { return size_t(j)*n + i; };
    for (size_t k = 0; k < count; ++k) {
        double dx = ends[2*k] - x, dy = ends[2*k+1] - y;
        if (!std::isfinite(dx) || !std::isfinite(dy)) continue;
        double leave = 1.;
        if (dx) leave = std::min(leave, ((dx > 0 ? n : 0) - x) * (1./dx));
        if (dy) leave = std::min(leave, ((dy > 0 ? n : 0) - y) * (1./dy));
        if (leave <= 0) continue;
        double ex = std::clamp(x + dx*leave, 0., upper);
        double ey = std::clamp(y + dy*leave, 0., upper);
        int end_x = int(ex), end_y = int(ey);
        auto& seen = visited[index(end_x, end_y)];
        if (seen) continue;
        seen = 1;
        dx = ex-x;
        dy = ey-y;
        int i = int(x), j = int(y);
        int sx = (dx > 0)-(dx < 0), sy = (dy > 0)-(dy < 0);
        double tx = dx ? (i + (sx > 0) - x)/dx : inf;
        double ty = dy ? (j + (sy > 0) - y)/dy : inf;
        double ix = dx ? 1./std::abs(dx) : inf;
        double iy = dy ? 1./std::abs(dy) : inf;
        while (i != end_x || j != end_y) {
            auto& cell = grid[index(i,j)];
            if (cell == 100) break;
            cell = 0;
            double a = i == end_x ? inf : tx, b = j == end_y ? inf : ty;
            bool step_x = i != end_x && a <= b + 1e-10;
            bool step_y = j != end_y && b <= a + 1e-10;
            if (step_x && step_y &&
                (grid[index(i+sx,j)] == 100 || grid[index(i,j+sy)] == 100)) break;
            if (step_x) { i += sx; tx += ix; }
            if (step_y) { j += sy; ty += iy; }
        }
    }
}
