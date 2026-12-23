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
};

static inline float lumaAt(const float* p) {
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

// Detect the dominant near-horizontal line orientation of an RGBA float image.
// Positive angle means the line goes down towards the right in image coordinates.
static inline DetectResult detectHorizon(const float* data, int w, int h, int rowBytes,
                                         double maxAngleDeg) {
    DetectResult res;
    if (!data || w < 16 || h < 16) return res;
    if (maxAngleDeg < 1.0) maxAngleDeg = 1.0;
    if (maxAngleDeg > 30.0) maxAngleDeg = 30.0;

    // Downsample so the longest side is around 384 px.
    int step = std::max(1, (int)std::floor(std::max(w, h) / 384.0));
    int sw = (w + step - 1) / step;
    int sh = (h + step - 1) / step;
    if (sw < 12 || sh < 12) return res;

    // Area-average downsample so tilted lines stay anti-aliased (point sampling causes
    // stair-step aliasing that biases edge orientation toward 0/90 degrees).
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

    // Small 3x3 blur to suppress noise, with clamped borders.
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

    size_t n = (size_t)sw * sh;
    std::vector<float> mag(n, 0.0f);
    std::vector<float> tangent(n, 0.0f);
    double sumMag = 0.0;
    int cnt = 0;

    for (int y = 2; y < sh - 2; ++y) {
        for (int x = 2; x < sw - 2; ++x) {
            size_t i = (size_t)y * sw + x;
            float gx = (blur[i - sw + 1] + 2.0f * blur[i + 1] + blur[i + sw + 1]) -
                       (blur[i - sw - 1] + 2.0f * blur[i - 1] + blur[i + sw - 1]);
            float gy = (blur[i + sw - 1] + 2.0f * blur[i + sw] + blur[i + sw + 1]) -
                       (blur[i - sw - 1] + 2.0f * blur[i - sw] + blur[i - sw + 1]);
            gx *= 0.125f;
            gy *= 0.125f;
            float m = std::sqrt(gx * gx + gy * gy);
            mag[i] = m;
            sumMag += m;
            ++cnt;

            // Edge tangent = gradient rotated by 90 degrees.
            float tx = -gy;
            float ty = gx;
            float ang = std::atan2(ty, tx); // [-pi, pi]
            if (ang > (float)(kPi * 0.5)) ang -= (float)kPi;
            if (ang <= (float)(-kPi * 0.5)) ang += (float)kPi;
            tangent[i] = ang;
        }
    }

    double meanMag = cnt > 0 ? sumMag / cnt : 0.0;
    float thr = std::max(0.018f, (float)(meanMag * 1.10));

    // Orientation histogram around horizontal and vertical axes.
    // Vertical lines are weighted higher: with a tilted-up/down phone, horizontals
    // suffer perspective convergence while verticals still indicate camera roll.
    const double binDeg = 0.25;
    int nBins = (int)std::llround(2.0 * maxAngleDeg / binDeg) + 1;
    if (nBins < 3) nBins = 3;
    std::vector<double> histH(nBins, 0.0), histV(nBins, 0.0);
    std::vector<double> binAngles(nBins, 0.0);
    for (int b = 0; b < nBins; ++b) binAngles[b] = -maxAngleDeg + b * binDeg;

    double totalH = 0.0, totalV = 0.0;
    for (int y = 2; y < sh - 2; ++y) {
        for (int x = 2; x < sw - 2; ++x) {
            size_t i = (size_t)y * sw + x;
            float m = mag[i];
            if (m < thr) continue;

            double tangDeg = tangent[i] * 180.0 / kPi; // [-90, 90]
            float wgt = std::sqrt(std::min(m, 1.0f));

            if (std::abs(tangDeg) <= maxAngleDeg + 2.0) {
                double roll = tangDeg;
                int b = (int)std::llround((roll + maxAngleDeg) / binDeg);
                if (b >= 0 && b < nBins) {
                    histH[b] += wgt;
                    totalH += wgt;
                }
            } else if (std::abs(tangDeg) >= 90.0 - (maxAngleDeg + 2.0)) {
                // Deviation from vertical: vertical line direction is +/-90 degrees.
                double roll = tangDeg > 0.0 ? tangDeg - 90.0 : tangDeg + 90.0;
                int b = (int)std::llround((roll + maxAngleDeg) / binDeg);
                if (b >= 0 && b < nBins) {
                    histV[b] += wgt;
                    totalV += wgt;
                }
            }
        }
    }

    double sumWeighted = totalV + 0.55 * totalH;
    if (sumWeighted <= 1e-3) return res;

    auto findPeak = [&](const std::vector<double>& hist, double& outAngle, double& outBest) {
        double bestVal = 0.0;
        int bestIdx = 0;
        for (int b = 0; b < nBins; ++b) {
            if (hist[b] > bestVal) {
                bestVal = hist[b];
                bestIdx = b;
            }
        }
        outBest = bestVal;
        double sum = 0.0, wsum = 0.0;
        for (int b = std::max(0, bestIdx - 3); b <= std::min(nBins - 1, bestIdx + 3); ++b) {
            double w = std::max(0.0, hist[b] - 0.5 * bestVal);
            sum += w * binAngles[b];
            wsum += w;
        }
        outAngle = wsum > 1e-9 ? sum / wsum : binAngles[bestIdx];
    };

    double bestV = 0.0, angleV = 0.0, bestH = 0.0, angleH = 0.0;
    findPeak(histV, angleV, bestV);
    findPeak(histH, angleH, bestH);

    // Decision policy:
    // 1) Strong vertical + strong horizontal that agree -> use their weighted average.
    // 2) They disagree: one axis is likely perspective/clutter. Choose the candidate
    //    closer to level (conservative: avoids making an already-plumb frame crooked).
    // 3) Only verticals are strong -> use verticals (verticals stay plumb under
    //    upward/downward camera tilt, unlike converging horizontals).
    // 4) Only horizontals are strong -> accept only if there is no vertical structure
    //    in the frame, or the horizontal angle is small (<= 2 deg).
    // 5) Otherwise leave untouched.
    bool strongV = bestV >= 5.0;
    bool strongH = bestH >= 8.0;
    bool hasVerticalStructure = totalV >= 0.12 * totalH;

    if (strongV && strongH) {
        if (std::abs(angleV - angleH) <= 2.0) {
            res.angleDeg = angleV;
            res.confidence = std::min(1.0, std::max(bestV, bestH) / 18.0);
        } else {
            res.angleDeg = std::abs(angleV) <= std::abs(angleH) ? angleV : angleH;
            res.confidence = std::min(1.0, std::max(bestV, bestH) / 28.0);
        }
        res.valid = true;
    } else if (strongV && !strongH) {
        res.angleDeg = angleV;
        res.confidence = std::min(1.0, bestV / 18.0);
        res.valid = true;
    } else if (strongH && !hasVerticalStructure) {
        res.angleDeg = angleH;
        res.confidence = std::min(1.0, bestH / 18.0);
        res.valid = true;
    } else if (strongH && std::abs(angleH) <= 2.0) {
        res.angleDeg = angleH;
        res.confidence = std::min(1.0, bestH / 24.0);
        res.valid = true;
    } else {
        res.angleDeg = 0.0;
        res.confidence = std::min(0.25, std::max(bestV, bestH) / 40.0);
        res.valid = false;
    }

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