// FdCore.hpp - image analysis / rotation core for Fd Auto Level OFX plugin
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fd {

constexpr double kPi = 3.14159265358979323846;

struct DetectResult {
    double angleDeg = 0.0;
    double confidence = 0.0;
    bool valid = false;
    double angleV = 0.0, angleH = 0.0;
    double confV = 0.0, confH = 0.0;
    bool validV = false, validH = false;
    double distV = 0.0, distH = 0.0;
};

static inline float lumaAt(const float* p) {
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

// Detect camera roll from long straight line segments (Canny-like edge chains).
// Straight architectural/text lines are measured individually instead of voting every
// noisy edge pixel, so moving people and clutter no longer pull the angle around.
static inline DetectResult detectHorizon(const float* data, int w, int h, int rowBytes,
                                         double maxAngleDeg) {
    DetectResult res;
    if (!data || w < 32 || h < 32) return res;
    maxAngleDeg = std::clamp(maxAngleDeg, 1.0, 30.0);

    // Downsample so the longest side is around 960 px (enough for long line detail).
    int step = std::max(1, (int)std::floor(std::max(w, h) / 960.0));
    int sw = (w + step - 1) / step;
    int sh = (h + step - 1) / step;
    if (sw < 24 || sh < 24) return res;

    std::vector<float> gray((size_t)sw * sh, 0.0f);
    for (int y = 0; y < sh; ++y) {
        int sy0 = y * step;
        int sy1 = std::min(h, sy0 + step);
        if (sy0 >= h) break;
        for (int x = 0; x < sw; ++x) {
            int sx0 = x * step;
            int sx1 = std::min(w, sx0 + step);
            if (sx0 >= w) break;
            double sum = 0.0;
            int count = 0;
            for (int sy = sy0; sy < sy1; ++sy) {
                const float* row = (const float*)((const char*)data + (size_t)sy * rowBytes);
                for (int sx = sx0; sx < sx1; ++sx) {
                    const float* p = row + (size_t)sx * 4;
                    float v = lumaAt(p);
                    if (!std::isfinite(v)) v = 0.0f;
                    sum += std::clamp(v, 0.0f, 1.0f);
                    ++count;
                }
            }
            gray[(size_t)y * sw + x] = count > 0 ? (float)(sum / count) : 0.0f;
        }
    }

    // Small 3x3 binomial blur.
    std::vector<float> blur((size_t)sw * sh, 0.0f);
    for (int y = 0; y < sh; ++y) {
        int y0 = std::max(0, y - 1), y1 = y, y2 = std::min(sh - 1, y + 1);
        for (int x = 0; x < sw; ++x) {
            int x0 = std::max(0, x - 1), x1 = x, x2 = std::min(sw - 1, x + 1);
            blur[(size_t)y * sw + x] =
                (gray[(size_t)y0 * sw + x0] + 2.0f * gray[(size_t)y0 * sw + x1] + gray[(size_t)y0 * sw + x2] +
                 2.0f * gray[(size_t)y1 * sw + x0] + 4.0f * gray[(size_t)y1 * sw + x1] + 2.0f * gray[(size_t)y1 * sw + x2] +
                 gray[(size_t)y2 * sw + x0] + 2.0f * gray[(size_t)y2 * sw + x1] + gray[(size_t)y2 * sw + x2]) /
                16.0f;
        }
    }

    const size_t n = (size_t)sw * sh;
    std::vector<float> mag(n, 0.0f), tangX(n, 0.0f), tangY(n, 0.0f);
    std::vector<float> gradX(n, 0.0f), gradY(n, 0.0f);
    for (int y = 1; y < sh - 1; ++y) {
        for (int x = 1; x < sw - 1; ++x) {
            size_t i = (size_t)y * sw + x;
            float gx = (blur[i - sw + 1] + 2.0f * blur[i + 1] + blur[i + sw + 1]) -
                       (blur[i - sw - 1] + 2.0f * blur[i - 1] + blur[i + sw - 1]);
            float gy = (blur[i + sw - 1] + 2.0f * blur[i + sw] + blur[i + sw + 1]) -
                       (blur[i - sw - 1] + 2.0f * blur[i - sw] + blur[i - sw + 1]);
            gx *= 0.125f;
            gy *= 0.125f;
            float m = std::sqrt(gx * gx + gy * gy);
            mag[i] = m;
            gradX[i] = gx;
            gradY[i] = gy;
            if (m > 1e-8f) {
                tangX[i] = -gy / m;
                tangY[i] = gx / m;
            }
        }
    }

    // Non-maximum suppression + hysteresis (Canny-like) to get 1-px straight edges.
    std::vector<float> nms(n, 0.0f);
    for (int y = 2; y < sh - 2; ++y) {
        for (int x = 2; x < sw - 2; ++x) {
            size_t i = (size_t)y * sw + x;
            float m = mag[i];
            if (m <= 0.0f) continue;
            float gx = gradX[i];
            float gy = gradY[i];
            int dx = 0, dy = 0;
            if (std::abs(gx) > std::abs(gy) * 2.41421356f) {
                dx = 1;
            } else if (std::abs(gy) > std::abs(gx) * 2.41421356f) {
                dy = 1;
            } else if ((gx > 0) == (gy > 0)) {
                dx = 1; dy = 1;
            } else {
                dx = 1; dy = -1;
            }
            float m1 = mag[(size_t)(y + dy) * sw + (x + dx)];
            float m2 = mag[(size_t)(y - dy) * sw + (x - dx)];
            if (m >= m1 && m >= m2) nms[i] = m;
        }
    }

    const float lowThr = 0.020f;
    const float highThr = 0.050f;
    std::vector<uint8_t> edge(n, 0);
    std::vector<int> stack;
    stack.reserve(n / 4);
    for (size_t i = 0; i < n; ++i) {
        if (nms[i] >= highThr) {
            edge[i] = 1;
            stack.push_back((int)i);
        }
    }
    while (!stack.empty()) {
        int idx = stack.back();
        stack.pop_back();
        int y = idx / sw, x = idx % sw;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xx = x + dx, yy = y + dy;
                if (xx < 1 || xx >= sw - 1 || yy < 1 || yy >= sh - 1) continue;
                size_t j = (size_t)yy * sw + xx;
                if (!edge[j] && nms[j] >= lowThr && nms[j] > 0.0f) {
                    edge[j] = 1;
                    stack.push_back((int)j);
                }
            }
        }
    }

    // Group edge pixels into orientation-coherent chains, fit each chain with PCA.
    // Weight long straight segments by length^2 so architecture wins over short clutter.
    const double binDeg = 0.25;
    const double histLimit = maxAngleDeg + 1.5;
    int nBins = (int)std::llround(2.0 * histLimit / binDeg) + 1;
    if (nBins < 3) nBins = 3;
    std::vector<double> histV(nBins, 0.0), histH(nBins, 0.0);
    // Vertical segments are used to estimate the vertical vanishing point (VP).
    // In a wide-angle shot, left/right verticals lean in opposite directions due
    // to perspective; only the VP encodes the real camera roll. Each segment is
    // stored as a line in centered coordinates: a*u + b*v + c = 0.
    struct LineSeg {
        double a = 0.0, b = 0.0, c = 0.0;
        double dx = 0.0, dy = 0.0;   // unit direction along the segment
        double mx = 0.0, my = 0.0;   // midpoint relative to frame center
        double w = 0.0;              // length^2 weight
        double roll = 0.0;
    };
    std::vector<LineSeg> vSegs, hSegs;
    double vWeightSum = 0.0, hWeightSum = 0.0;
    const double frameCx = sw * 0.5, frameCy = sh * 0.5;
    // Favor peripheral/background architecture and suppress central lower-body
    // edges (jacket folds, zipper, arms, tickets) which otherwise dominate.
    auto spatialFactor = [&](double mx, double my) {
        double nx = std::abs(mx) / (sw * 0.5);
        double ny = my / (sh * 0.5);
        double rr = std::min(1.0, std::hypot(nx, std::max(0.0, ny)));
        double f = 0.35 + 0.9 * rr;
        if (nx < 0.65 && ny > -0.15) f *= 0.35;
        return f;
    };
    const double cosCoherent = std::cos(20.0 * kPi / 180.0);
    std::vector<uint8_t> visited(n, 0);
    std::vector<int> q, pts;
    q.reserve(1024);
    pts.reserve(1024);

    for (int y0 = 2; y0 < sh - 2; ++y0) {
        for (int x0 = 2; x0 < sw - 2; ++x0) {
            size_t start = (size_t)y0 * sw + x0;
            if (!edge[start] || visited[start]) continue;

            q.clear();
            pts.clear();
            q.push_back((int)start);
            visited[start] = 1;
            double tx0 = tangX[start], ty0 = tangY[start];
            while (!q.empty()) {
                int idx = q.back();
                q.pop_back();
                pts.push_back(idx);
                int y = idx / sw, x = idx % sw;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int xx = x + dx, yy = y + dy;
                        if (xx < 2 || xx >= sw - 2 || yy < 2 || yy >= sh - 2) continue;
                        size_t j = (size_t)yy * sw + xx;
                        if (!edge[j] || visited[j]) continue;
                        double dot = std::abs((double)tangX[j] * tx0 + (double)tangY[j] * ty0);
                        if (dot >= cosCoherent) {
                            visited[j] = 1;
                            q.push_back((int)j);
                        }
                    }
                }
            }

            int cnt = (int)pts.size();
            if (cnt < 20) continue;
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
            for (int idx : pts) {
                double px = idx % sw;
                double py = idx / sw;
                sx += px; sy += py;
                sxx += px * px; syy += py * py; sxy += px * py;
            }
            double inv = 1.0 / cnt;
            double mx = sx * inv, my = sy * inv;
            double cxx = sxx * inv - mx * mx;
            double cyy = syy * inv - my * my;
            double cxy = sxy * inv - mx * my;
            double trace = cxx + cyy;
            double det = cxx * cyy - cxy * cxy;
            double disc = std::sqrt(std::max(0.0, trace * trace * 0.25 - det));
            double l1 = trace * 0.5 + disc;
            double l2 = std::max(1e-9, trace * 0.5 - disc);
            if (l1 / l2 < 10.0) continue;

            double length = std::sqrt(std::max(0.0, 12.0 * l1));
            if (length < 45.0) continue;

            double ang = 0.5 * std::atan2(2.0 * cxy, cxx - cyy) * 180.0 / kPi;
            if (ang > 90.0) ang -= 180.0;
            if (ang <= -90.0) ang += 180.0;

            double weight = length * length;
            if (std::abs(std::abs(ang) - 90.0) <= maxAngleDeg + 2.0) {
                double roll = ang > 0.0 ? ang - 90.0 : ang + 90.0;
                if (std::abs(roll) <= histLimit) {
                    int b = (int)std::llround((roll + histLimit) / binDeg);
                    if (b >= 0 && b < nBins) histV[b] += weight;
                    double rad = ang * kPi / 180.0;
                    double ux = std::cos(rad), uy = std::sin(rad);
                    double na = -uy, nb = ux;
                    double mx = (sx * inv) - frameCx;
                    double my = (sy * inv) - frameCy;
                    LineSeg seg;
                    seg.a = na;
                    seg.b = nb;
                    seg.c = -(na * mx + nb * my);
                    seg.dx = ux;
                    seg.dy = uy;
                    seg.mx = mx;
                    seg.my = my;
                    // Down-weight central subject edges, favor peripheral architecture.
                    seg.w = weight * spatialFactor(mx, my);
                    seg.roll = roll;
                    vSegs.push_back(seg);
                    vWeightSum += seg.w;
                }
            } else if (std::abs(ang) <= maxAngleDeg + 2.0) {
                if (std::abs(ang) <= histLimit) {
                    int b = (int)std::llround((ang + histLimit) / binDeg);
                    if (b >= 0 && b < nBins) histH[b] += weight;
                    double rad = ang * kPi / 180.0;
                    double ux = std::cos(rad), uy = std::sin(rad);
                    double na = -uy, nb = ux;
                    double mx = (sx * inv) - frameCx;
                    double my = (sy * inv) - frameCy;
                    LineSeg seg;
                    seg.a = na;
                    seg.b = nb;
                    seg.c = -(na * mx + nb * my);
                    seg.dx = ux;
                    seg.dy = uy;
                    seg.mx = mx;
                    seg.my = my;
                    seg.w = weight * spatialFactor(mx, my);
                    seg.roll = ang;
                    hSegs.push_back(seg);
                    hWeightSum += seg.w;
                }
            }
        }
    }

    // Estimate vanishing point from a family of line segments (vertical or
    // horizontal) with robust IRLS fitting. All parallel architectural lines
    // intersect at the VP; its direction from the frame center encodes roll.
    auto solveVP = [&](const std::vector<LineSeg>& segs, double totalWeight, bool vertical,
                       double& outAngle, double& outConf, double& outDist) -> bool {
        if (segs.size() < 2 || totalWeight < 8000.0) return false;
        outDist = 0.0;
        std::vector<double> rw(segs.size());
        for (size_t i = 0; i < segs.size(); ++i) rw[i] = segs[i].w;

        double tpar = 0.0, wpar = 0.0;
        bool ok = false;
        double finalInlier = 0.0;
        for (int iter = 0; iter < 5; ++iter) {
            // Normalize homogeneous VP as (t,1,w) for vertical lines or (1,t,w)
            // for horizontal lines, so the equation is linear in (t,w).
            double Spp = 0.0, Spq = 0.0, Sqq = 0.0, R1 = 0.0, R2 = 0.0;
            for (size_t i = 0; i < segs.size(); ++i) {
                const LineSeg& s = segs[i];
                const double P = vertical ? s.a : s.b;
                const double Q = s.c;
                const double R = -(vertical ? s.b : s.a);
                const double wi = rw[i];
                Spp += wi * P * P;
                Spq += wi * P * Q;
                Sqq += wi * Q * Q;
                R1 += wi * P * R;
                R2 += wi * Q * R;
            }
            const double det = Spp * Sqq - Spq * Spq;
            const double scaleRef = Spp * Sqq + 1e-18;
            if (det <= 1e-9 * scaleRef) {
                // Degenerate geometry (all lines effectively parallel):
                // weighted mean tilt is the best available estimate.
                double sw = 0.0, sr = 0.0;
                for (size_t i = 0; i < segs.size(); ++i) {
                    sw += rw[i];
                    sr += rw[i] * segs[i].roll;
                }
                if (sw <= 1e-9) return false;
                outAngle = sr / sw;
                outConf = std::min(1.0, sw / 30000.0);
                outDist = 100.0;
                return true;
            }
            tpar = (R1 * Sqq - R2 * Spq) / det;
            wpar = (Spp * R2 - Spq * R1) / det;
            ok = true;

            // Down-weight segments that do not pass through this VP (clutter,
            // moving people, non-architectural edges).
            const double sigma = (iter == 0 ? 4.0 : (iter == 1 ? 2.5 : 1.5)) * kPi / 180.0;
            finalInlier = 0.0;
            for (size_t i = 0; i < segs.size(); ++i) {
                const LineSeg& s = segs[i];
                double vx, vy;
                if (vertical) {
                    vx = tpar - s.mx * wpar;
                    vy = 1.0 - s.my * wpar;
                } else {
                    vx = 1.0 - s.mx * wpar;
                    vy = tpar - s.my * wpar;
                }
                const double cross = s.dx * vy - s.dy * vx;
                const double dot = s.dx * vx + s.dy * vy;
                const double resid = std::atan2(std::abs(cross), std::abs(dot));
                const double r = resid / sigma;
                const double loss = 1.0 / (1.0 + r * r);
                rw[i] = s.w * loss * loss;
                finalInlier += rw[i];
            }
        }
        if (!ok || finalInlier < 4000.0) return false;

        // Reject vanishing points that fall inside / very near the frame.
        // A close VP means the camera is looking steeply down/up at a planar
        // surface (menu, table, wall grid); its line directions describe that
        // surface's perspective, not camera roll, and following them causes
        // wild swinging. Real upright architecture has its VP far outside frame.
        double distNorm = 1000.0;
        if (std::abs(wpar) > 1e-9) {
            const double vpx = (vertical ? tpar : 1.0) / wpar;
            const double vpy = (vertical ? 1.0 : tpar) / wpar;
            distNorm = std::hypot(vpx, vpy) / std::hypot((double)sw, (double)sh);
        }
        if (distNorm < 1.0) return false;

        double ang = (vertical ? -std::atan(tpar) : std::atan(tpar)) * 180.0 / kPi;
        while (ang > 90.0) ang -= 180.0;
        while (ang <= -90.0) ang += 180.0;
        outDist = distNorm;
        outAngle = ang;
        outConf = std::min(1.0, finalInlier / 20000.0) * std::min(1.0, distNorm / 3.0);
        return true;
    };

    double angleV = 0.0, angleH = 0.0, confV = 0.0, confH = 0.0;
    double distV = 0.0, distH = 0.0;
    bool validV = solveVP(vSegs, vWeightSum, true, angleV, confV, distV);
    bool validH = solveVP(hSegs, hWeightSum, false, angleH, confH, distH);

    double angle = 0.0;
    double confidence = 0.0;
    bool resolved = false;

    auto angDiff = [](double a, double b) {
        double d = std::fmod(std::abs(a - b), 180.0);
        return d > 90.0 ? 180.0 - d : d;
    };

    if (validV && validH && angDiff(angleV, angleH) <= 2.5) {
        // Both architectural families agree: very reliable.
        angle = (angleV * confV + angleH * confH) / std::max(1e-9, confV + confH);
        confidence = std::min(1.0, std::max(confV, confH) + 0.3);
        resolved = true;
    } else if (validV) {
        // Vertical architecture is the gravity reference for camera roll.
        // Horizontal lines alone are NOT trusted: table/menu/sign edges can
        // have far-away vanishing points too, but they are not level references
        // and would make tabletop closeups swing wildly.
        angle = angleV;
        confidence = confV;
        resolved = true;
    } else {
        // No credible vertical architecture (e.g. top-down menu/food closeup):
        // report invalid so the plugin holds a steady angle instead of guessing.
        return res;
    }
    if (!resolved) return res;

    res.angleV = angleV;
    res.angleH = angleH;
    res.confV = confV;
    res.confH = confH;
    res.validV = validV;
    res.validH = validH;
    res.distV = distV;
    res.distH = distH;

    // Soft threshold: suppress tiny residual angle noise.
    angle = std::clamp(angle, -maxAngleDeg, maxAngleDeg);
    if (std::abs(angle) < 0.08) angle = 0.0;

    res.angleDeg = angle;
    res.confidence = confidence;
    res.valid = true;
    return res;
}

// Minimum scale needed to cover a W x H frame rotated by angleDeg around its center.
static inline double computeAutoScale(double w, double h, double angleDeg) {
    double r = std::abs(angleDeg) * kPi / 180.0;
    double c = std::cos(r);
    double s = std::sin(r);
    if (w <= 1.0 || h <= 1.0) return 1.0;
    double sx = (w * c + h * s) / w;
    double sy = (w * s + h * c) / h;
    return std::max(1.0, std::max(sx, sy));
}

struct Sampler {
    const float* src;
    int w, h;
    int rowBytes;

    inline void sample(double fx, double fy, float* out) const {
        if (!src || fx < -0.5 || fy < -0.5 || fx > w - 0.5 || fy > h - 0.5) {
            out[0] = out[1] = out[2] = 0.0f;
            out[3] = 0.0f;
            return;
        }
        fx = std::clamp(fx, 0.0, (double)(w - 1));
        fy = std::clamp(fy, 0.0, (double)(h - 1));
        int x0 = (int)std::floor(fx);
        int y0 = (int)std::floor(fy);
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);
        float ax = (float)(fx - x0);
        float ay = (float)(fy - y0);

        const float* p00 = (const float*)((const char*)src + (size_t)y0 * rowBytes) + (size_t)x0 * 4;
        const float* p10 = (const float*)((const char*)src + (size_t)y0 * rowBytes) + (size_t)x1 * 4;
        const float* p01 = (const float*)((const char*)src + (size_t)y1 * rowBytes) + (size_t)x0 * 4;
        const float* p11 = (const float*)((const char*)src + (size_t)y1 * rowBytes) + (size_t)x1 * 4;

        for (int c = 0; c < 4; ++c) {
            float top = p00[c] * (1.0f - ax) + p10[c] * ax;
            float bot = p01[c] * (1.0f - ax) + p11[c] * ax;
            out[c] = top * (1.0f - ay) + bot * ay;
        }
    }
};

// Render the rotated/scaled source into the output buffer.
// All coordinates are full-frame host coordinates, pixel centers are +0.5.
static inline void renderRotated(const float* src,
                                 int srcX1, int srcY1, int srcW, int srcH, int srcRowBytes,
                                 float* dst,
                                 int dstBoundsX1, int dstBoundsY1, int dstRowBytes,
                                 int winX1, int winY1, int winX2, int winY2,
                                 double angleDeg, double scale, bool showGuides) {
    if (!src || !dst || srcW <= 0 || srcH <= 0) return;
    if (scale < 0.05) scale = 0.05;

    const double r = angleDeg * kPi / 180.0;
    const double ca = std::cos(r);
    const double sa = std::sin(r);
    const double cx = srcW * 0.5;
    const double cy = srcH * 0.5;

    Sampler sampler{src, srcW, srcH, srcRowBytes};
    float px[4];

    const double guide1 = srcY1 + srcH / 3.0;
    const double guide2 = srcY1 + 2.0 * srcH / 3.0;

    for (int y = winY1; y < winY2; ++y) {
        int localY = y - dstBoundsY1;
        if (localY < 0) continue;
        char* dstRow = (char*)dst + (size_t)localY * dstRowBytes;

        // Output pixel center in source-local coordinate space.
        double oy = (double)(y - srcY1) + 0.5 - cy;

        for (int x = winX1; x < winX2; ++x) {
            int localX = x - dstBoundsX1;
            if (localX < 0) continue;
            float* outPix = (float*)(dstRow + (size_t)localX * 16);

            double ox = (double)(x - srcX1) + 0.5 - cx;
            // Inverse rotation (visual clockwise) used for sampling.
            double sx = (ca * ox - sa * oy) / scale + cx - 0.5;
            double sy = (sa * ox + ca * oy) / scale + cy - 0.5;
            sampler.sample(sx, sy, px);

            if (showGuides && (std::abs(y - guide1) < 1.0 || std::abs(y - guide2) < 1.0)) {
                px[0] = std::min(1.0f, px[0] * 0.5f + 0.50f);
                px[1] = std::min(1.0f, px[1] * 0.5f + 0.42f);
                px[2] = px[2] * 0.5f;
                px[3] = std::min(1.0f, px[3] + 0.35f);
            }

            outPix[0] = px[0];
            outPix[1] = px[1];
            outPix[2] = px[2];
            outPix[3] = px[3];
        }
    }
}

} // namespace fd