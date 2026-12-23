// test_core.cpp - standalone test for FdCore.hpp
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <string>
#include "FdCore.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: test_core <raw_rgba_float> <w> <h> [out_raw] [angle_override] [scale_override]\n");
        return 2;
    }
    const char* inPath = argv[1];
    int w = std::atoi(argv[2]);
    int h = std::atoi(argv[3]);
    const int rowBytes = w * 4 * (int)sizeof(float);
    std::vector<float> img((size_t)w * h * 4);
    std::ifstream in(inPath, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", inPath); return 1; }
    in.read((char*)img.data(), (std::streamsize)img.size() * sizeof(float));
    if (!in) { std::fprintf(stderr, "short read\n"); return 1; }

    fd::DetectResult r = fd::detectHorizon(img.data(), w, h, rowBytes, 10.0);
    std::printf("valid=%d angle=%.3f conf=%.3f angV=%.2f(v%d,c%.2f,d%.1f) angH=%.2f(h%d,c%.2f,d%.1f) autoScale=%.4f\n",
                r.valid ? 1 : 0, r.angleDeg, r.confidence,
                r.angleV, r.validV ? 1 : 0, r.confV, r.distV,
                r.angleH, r.validH ? 1 : 0, r.confH, r.distH,
                fd::computeAutoScale(w, h, r.angleDeg));

    if (argc >= 5) {
        double angle = r.angleDeg;
        double scale = fd::computeAutoScale(w, h, angle) * 1.002;
        if (argc >= 6) angle = std::atof(argv[5]);
        if (argc >= 7) scale = std::atof(argv[6]);
        std::vector<float> out((size_t)w * h * 4);
        fd::renderRotated(img.data(), 0, 0, w, h, rowBytes, out.data(), 0, 0, rowBytes,
                          0, 0, w, h, angle, scale, false);
        std::ofstream of(argv[4], std::ios::binary);
        of.write((const char*)out.data(), (std::streamsize)out.size() * sizeof(float));
        std::printf("wrote %s angle=%.3f scale=%.4f\n", argv[4], angle, scale);
    }
    return 0;
}