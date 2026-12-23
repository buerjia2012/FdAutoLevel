// FdAutoLevel.cpp - OpenFX plugin for DaVinci Resolve (Windows)
// Implements automatic horizon levelling with manual fine tune and auto zoom-to-fill.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMultiThread.h"
#include "ofxTimeLine.h"
#include "FdCore.hpp"
#include "FdCurveData.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define FD_EXPORT extern "C" __declspec(dllexport)
#else
#define FD_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static OfxHost* gHost = nullptr;
static OfxImageEffectSuiteV1* gEffectHost = nullptr;
static OfxPropertySuiteV1* gPropHost = nullptr;
static OfxParameterSuiteV1* gParamHost = nullptr;
static OfxMemorySuiteV1* gMemoryHost = nullptr;
static OfxMultiThreadSuiteV1* gThreadHost = nullptr;
static OfxTimeLineSuiteV1* gTimelineHost = nullptr;

struct RawSample {
    double angle = 0.0;
    bool valid = false;
};

struct CurveData {
    std::string path;
    bool attempted = false;
    bool loaded = false;
    unsigned long long mtime = 0;
    std::vector<double> t;
    std::vector<double> a;
};

struct InstanceData {
    OfxImageClipHandle sourceClip = nullptr;
    OfxImageClipHandle outputClip = nullptr;

    OfxParamHandle autoLevelParam = nullptr;
    OfxParamHandle fineTuneParam = nullptr;
    OfxParamHandle strengthParam = nullptr;
    OfxParamHandle smoothingParam = nullptr;
    OfxParamHandle autoZoomParam = nullptr;
    OfxParamHandle zoomParam = nullptr;
    OfxParamHandle maxAngleParam = nullptr;
    OfxParamHandle showGuidesParam = nullptr;
    OfxParamHandle curveFileParam = nullptr;
    OfxParamHandle curveOffsetParam = nullptr;

    bool haveTimelineBounds = false;
    double timelineFirst = 0.0;
    double timelineLast = 0.0;

    std::mutex mtx;
    // Raw per-frame detections keyed by time (microseconds). The smoothed angle
    // for any frame is recomputed deterministically from samples up to that time,
    // so Resolve re-rendering a frame or rendering out of order cannot drift/jitter.
    std::map<long long, RawSample> rawCache;
    CurveData curve;
};

static InstanceData* getInstanceData(OfxImageEffectHandle effect) {
    if (!gEffectHost || !gPropHost) return nullptr;
    OfxPropertySetHandle props = nullptr;
    if (gEffectHost->getPropertySet(effect, &props) != kOfxStatOK || !props) return nullptr;
    InstanceData* data = nullptr;
    gPropHost->propGetPointer(props, kOfxPropInstanceData, 0, (void**)&data);
    return data;
}

static void resetTracker(InstanceData* data) {
    if (!data) return;
    std::lock_guard<std::mutex> lock(data->mtx);
    data->rawCache.clear();
}

// Recompute the angle for frame `uptoKey` deterministically from cached raw
// detections up to that frame. A rolling median (0.65 s) rejects isolated bad
// line families, then a low-pass follows genuine tilt smoothly. Because it
// replays cached samples, Resolve re-rendering or rendering out of order is safe.
static double computeFilteredAngle(InstanceData* data, long long uptoKey, double smoothing) {
    bool hasAngle = false;
    double filteredAngle = 0.0;
    double prevTime = 0.0;
    std::deque<std::pair<double, double>> win; // (time, raw angle)
    std::vector<double> vals;

    for (auto it = data->rawCache.begin(); it != data->rawCache.end(); ++it) {
        if (it->first > uptoKey) break;
        const double t = it->first / 1000000.0;
        const RawSample& s = it->second;

        if (hasAngle && t - prevTime > 0.6) {
            hasAngle = false;
            win.clear();
        }
        if (!hasAngle) {
            if (s.valid) {
                filteredAngle = s.angle;
                hasAngle = true;
                win.push_back({t, s.angle});
            }
            prevTime = t;
            continue;
        }

        const double dt = t - prevTime;
        if (s.valid) {
            win.push_back({t, s.angle});
            while (!win.empty() && t - win.front().first > 0.65) win.pop_front();

            vals.clear();
            vals.reserve(win.size());
            for (const auto& kv : win) vals.push_back(kv.second);
            std::sort(vals.begin(), vals.end());
            const size_t n = vals.size();
            const double med = (n & 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);

            double diff = med - filteredAngle;
            if (smoothing <= 0.05) {
                filteredAngle = med;
            } else if (std::abs(diff) > 0.05) {
                double tau = 0.06 + smoothing * 0.45; // 0.7 -> 0.375 s
                double alpha = 1.0 - std::exp(-std::max(dt, 0.001) / tau);
                double newAngle = filteredAngle + alpha * diff;
                double maxStep = std::max(dt, 0.001) * 25.0; // slew limit 25 deg/s
                newAngle = std::clamp(newAngle, filteredAngle - maxStep, filteredAngle + maxStep);
                filteredAngle = newAngle;
            }
        }
        prevTime = t;
    }
    return hasAngle ? filteredAngle : 0.0;
}

static void setStringProp(OfxPropertySetHandle props, const char* name, int index, const char* value) {
    if (gPropHost && props) gPropHost->propSetString(props, name, index, value);
}

static void defineBoolParam(OfxParamSetHandle paramSet, const char* name, const char* label,
                            int defaultValue, const char* hint) {
    OfxPropertySetHandle props = nullptr;
    if (gParamHost->paramDefine(paramSet, kOfxParamTypeBoolean, name, &props) != kOfxStatOK) return;
    setStringProp(props, kOfxPropLabel, 0, label);
    setStringProp(props, kOfxParamPropHint, 0, hint);
    setStringProp(props, kOfxParamPropScriptName, 0, name);
    gPropHost->propSetInt(props, kOfxParamPropDefault, 0, defaultValue);
}

static void defineStringParam(OfxParamSetHandle paramSet, const char* name, const char* label,
                              const char* defaultValue, const char* hint) {
    OfxPropertySetHandle props = nullptr;
    if (gParamHost->paramDefine(paramSet, kOfxParamTypeString, name, &props) != kOfxStatOK) return;
    setStringProp(props, kOfxPropLabel, 0, label);
    setStringProp(props, kOfxParamPropHint, 0, hint);
    setStringProp(props, kOfxParamPropScriptName, 0, name);
    setStringProp(props, kOfxParamPropDefault, 0, defaultValue);
    setStringProp(props, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
}

static void defineDoubleParam(OfxParamSetHandle paramSet, const char* name, const char* label,
                              double defaultValue, double minValue, double maxValue,
                              const char* hint) {
    OfxPropertySetHandle props = nullptr;
    if (gParamHost->paramDefine(paramSet, kOfxParamTypeDouble, name, &props) != kOfxStatOK) return;
    setStringProp(props, kOfxPropLabel, 0, label);
    setStringProp(props, kOfxParamPropHint, 0, hint);
    setStringProp(props, kOfxParamPropScriptName, 0, name);
    gPropHost->propSetDouble(props, kOfxParamPropDefault, 0, defaultValue);
    gPropHost->propSetDouble(props, kOfxParamPropMin, 0, minValue);
    gPropHost->propSetDouble(props, kOfxParamPropMax, 0, maxValue);
    gPropHost->propSetDouble(props, kOfxParamPropDisplayMin, 0, minValue);
    gPropHost->propSetDouble(props, kOfxParamPropDisplayMax, 0, maxValue);
}

static double getDoubleParam(OfxParamHandle param, OfxTime time) {
    double value = 0.0;
    if (param) gParamHost->paramGetValueAtTime(param, time, &value);
    return value;
}

static int getIntParam(OfxParamHandle param, OfxTime time) {
    int value = 0;
    if (param) gParamHost->paramGetValueAtTime(param, time, &value);
    return value;
}

static std::string getStringParam(OfxParamHandle param, OfxTime time) {
    if (!param || !gParamHost) return std::string();
    char* value = nullptr;
    if (gParamHost->paramGetValueAtTime(param, time, &value) != kOfxStatOK || !value) {
        return std::string();
    }
    return std::string(value);
}

static const char* kDefaultCurvePath =
    "C:\\Users\\20124\\Doubao\\chats\\2026-12-23\\new-chat-3\\费大厨探店_90秒原声版_9x16_angle.csv";

static void debugLog(const std::string& line) {
    static std::mutex logMtx;
    std::lock_guard<std::mutex> lock(logMtx);
    static int count = 0;
    if (count > 400) return;
    ++count;
    const char* logPath = "C:\\Users\\20124\\Doubao\\chats\\2026-12-23\\new-chat-3\\FdAutoLevel_debug.log";
    FILE* fp = nullptr;
#ifdef _WIN32
    if (fopen_s(&fp, logPath, "a") != 0) fp = nullptr;
#else
    fp = std::fopen(logPath, "a");
#endif
    if (fp) {
        std::fprintf(fp, "%s\n", line.c_str());
        std::fclose(fp);
    }
}

static void loadEmbeddedCurveLocked(InstanceData* data) {
    CurveData& cv = data->curve;
    cv = CurveData();
    cv.path = "<embedded>";
    cv.attempted = true;
    if (kFdEmbeddedCurveCount <= 0) return;
    cv.t.assign(kFdEmbeddedCurveT, kFdEmbeddedCurveT + kFdEmbeddedCurveCount);
    cv.a.assign(kFdEmbeddedCurveA, kFdEmbeddedCurveA + kFdEmbeddedCurveCount);
    cv.loaded = !cv.t.empty();
}

static unsigned long long fileMtimeUtf8(const std::string& path) {
#ifdef _WIN32
    int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 1) return 0;
    std::wstring wp((size_t)wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wp[0], wn);
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExW(wp.c_str(), GetFileExInfoStandard, &fad)) return 0;
    ULARGE_INTEGER ul;
    ul.LowPart = fad.ftLastWriteTime.dwLowDateTime;
    ul.HighPart = fad.ftLastWriteTime.dwHighDateTime;
    return ul.QuadPart;
#else
    return 0;
#endif
}

static void loadCurveLocked(InstanceData* data, const std::string& path) {
    CurveData& cv = data->curve;
    if (cv.attempted && cv.path == path) {
        unsigned long long mt = fileMtimeUtf8(path);
        if (cv.mtime == mt) return;
    }
    cv = CurveData();
    cv.path = path;
    cv.attempted = true;
    if (path.empty()) return;

    cv.mtime = fileMtimeUtf8(path);
    std::string content;
#ifdef _WIN32
    int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 1) return;
    std::wstring wp((size_t)wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wp[0], wn);
    FILE* fp = nullptr;
    if (_wfopen_s(&fp, wp.c_str(), L"rb") != 0 || !fp) return;
#else
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return;
#endif
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz > 0 && sz < 50 * 1024 * 1024) {
        content.resize((size_t)sz);
        size_t got = std::fread(&content[0], 1, (size_t)sz, fp);
        content.resize(got);
    }
    std::fclose(fp);
    if (content.size() >= 3 && (unsigned char)content[0] == 0xEF &&
        (unsigned char)content[1] == 0xBB && (unsigned char)content[2] == 0xBF) {
        content.erase(0, 3);
    }

    size_t pos = 0;
    double lastT = -1e300;
    while (pos < content.size()) {
        size_t eol = content.find('\n', pos);
        if (eol == std::string::npos) eol = content.size();
        std::string line = content.substr(pos, eol - pos);
        pos = eol + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        double t = 0.0, a = 0.0;
        if (std::sscanf(line.c_str(), "%lf , %lf", &t, &a) == 2 && std::isfinite(t) && std::isfinite(a)) {
            if (t > lastT) {
                cv.t.push_back(t);
                cv.a.push_back(a);
                lastT = t;
            }
        }
    }
    cv.loaded = !cv.t.empty();
}

static double sampleCurveLocked(const InstanceData* data, double t, bool* ok) {
    const CurveData& cv = data->curve;
    if (!cv.loaded || cv.t.empty()) {
        *ok = false;
        return 0.0;
    }
    *ok = true;
    if (t <= cv.t.front()) {
        if (t < cv.t.front() - 0.5) return 0.0;
        return cv.a.front();
    }
    if (t >= cv.t.back()) {
        return cv.a.back();
    }
    auto it = std::upper_bound(cv.t.begin(), cv.t.end(), t);
    size_t j = (size_t)(it - cv.t.begin());
    size_t i = j - 1;
    double dt = cv.t[j] - cv.t[i];
    double u = dt > 1e-9 ? (t - cv.t[i]) / dt : 0.0;
    u = std::clamp(u, 0.0, 1.0);
    return cv.a[i] + u * (cv.a[j] - cv.a[i]);
}

static double mapCurveTime(const InstanceData* data, double timeFrames, double offset, double fps) {
    if (fps < 1.0 || fps > 240.0) fps = 24.0;
    if (!std::isfinite(offset)) offset = 0.0;
    // Extreme offsets are almost always an accidental slider drag (e.g. 36000 s)
    // and would freeze the curve at its last sample. Ignore them.
    if (std::abs(offset) > 600.0) offset = 0.0;
    const double timeSec = timeFrames / fps;
    if (data->haveTimelineBounds) {
        double cand = (timeFrames - data->timelineFirst) / fps + offset;
        double dur = data->curve.loaded && !data->curve.t.empty() ? data->curve.t.back() : 1e9;
        if (cand >= -1.0 && cand <= dur + 5.0) return cand;
    }
    // v3 verified Resolve passes frame numbers here; no hourly wrap-around.
    return timeSec + offset;
}

static double getHostFrameRate(OfxImageEffectHandle effect, InstanceData* data,
                               OfxPropertySetHandle srcImg) {
    double fps = 0.0;
    if (srcImg && gPropHost &&
        gPropHost->propGetDouble(srcImg, kOfxImageEffectPropFrameRate, 0, &fps) == kOfxStatOK &&
        fps > 1.0 && fps < 240.0) {
        return fps;
    }
    OfxPropertySetHandle props = nullptr;
    if (data && data->sourceClip && gEffectHost &&
        gEffectHost->clipGetPropertySet(data->sourceClip, &props) == kOfxStatOK && props &&
        gPropHost->propGetDouble(props, kOfxImageEffectPropFrameRate, 0, &fps) == kOfxStatOK &&
        fps > 1.0 && fps < 240.0) {
        return fps;
    }
    if (effect && gEffectHost &&
        gEffectHost->getPropertySet(effect, &props) == kOfxStatOK && props &&
        gPropHost->propGetDouble(props, kOfxImageEffectPropFrameRate, 0, &fps) == kOfxStatOK &&
        fps > 1.0 && fps < 240.0) {
        return fps;
    }
    return 24.0;
}

static OfxStatus onLoad() {
    return kOfxStatOK;
}

static OfxStatus onUnload() {
    return kOfxStatOK;
}

static OfxStatus describe(OfxImageEffectHandle effect) {
    if (!gHost) return kOfxStatErrUnknown;

    gEffectHost = (OfxImageEffectSuiteV1*)gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1);
    gPropHost = (OfxPropertySuiteV1*)gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1);
    gParamHost = (OfxParameterSuiteV1*)gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1);
    gMemoryHost = (OfxMemorySuiteV1*)gHost->fetchSuite(gHost->host, kOfxMemorySuite, 1);
    gThreadHost = (OfxMultiThreadSuiteV1*)gHost->fetchSuite(gHost->host, kOfxMultiThreadSuite, 1);
    gTimelineHost = (OfxTimeLineSuiteV1*)gHost->fetchSuite(gHost->host, kOfxTimeLineSuite, 1);
    if (!gEffectHost || !gPropHost || !gParamHost) return kOfxStatErrUnknown;

    OfxPropertySetHandle effectProps = nullptr;
    if (gEffectHost->getPropertySet(effect, &effectProps) != kOfxStatOK || !effectProps) return kOfxStatFailed;

    setStringProp(effectProps, kOfxPropLabel, 0, "Fd 自动调平");
    setStringProp(effectProps, kOfxImageEffectPluginPropGrouping, 0, "Fd 工具");

    setStringProp(effectProps, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);

    // Float RGBA only; the host converts the input/output to this format.
    setStringProp(effectProps, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gPropHost->propSetInt(effectProps, kOfxImageEffectPropSupportsMultipleClipDepths, 0, 0);
    gPropHost->propSetInt(effectProps, kOfxImageEffectPropSupportsTiles, 0, 0);
    gPropHost->propSetInt(effectProps, kOfxImageEffectPluginPropFieldRenderTwiceAlways, 0, 0);
    setStringProp(effectProps, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);

    return kOfxStatOK;
}

static OfxStatus describeInContext(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    char* context = nullptr;
    if (gPropHost && inArgs) gPropHost->propGetString(inArgs, kOfxImageEffectPropContext, 0, &context);
    if (!context || std::strcmp(context, kOfxImageEffectContextFilter) != 0) {
        // Accept filter context only.
        return kOfxStatOK;
    }

    OfxPropertySetHandle props = nullptr;
    gEffectHost->clipDefine(effect, kOfxImageEffectOutputClipName, &props);
    if (props) {
        setStringProp(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    }

    gEffectHost->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &props);
    if (props) {
        setStringProp(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    }

    OfxParamSetHandle paramSet = nullptr;
    if (gEffectHost->getParamSet(effect, &paramSet) != kOfxStatOK || !paramSet) return kOfxStatFailed;

    defineBoolParam(paramSet, "autoLevel", "自动调平", 1,
                    "自动检测画面倾斜角并旋转调平。");
    defineDoubleParam(paramSet, "fineTune", "微调角度 (°)", 0.0, -15.0, 15.0,
                      "在自动角度基础上手动增减角度，正值=逆时针校正。");
    defineDoubleParam(paramSet, "strength", "调平强度", 1.0, 0.0, 1.0,
                      "自动角度的采用比例，0=不自动校正。");
    defineDoubleParam(paramSet, "smoothing", "动态平滑", 0.70, 0.0, 0.95,
                      "逐帧跟随画面倾斜并平滑防抖：越大越稳，跟随转动越慢；0=不防抖直接逐帧调平。");
    defineBoolParam(paramSet, "autoZoom", "自动放大填满", 1,
                    "自动放大画面，遮住旋转后露出的黑边。");
    defineDoubleParam(paramSet, "zoom", "额外缩放", 1.0, 1.0, 2.0,
                      "在自动放大基础上再额外缩放。");
    defineDoubleParam(paramSet, "maxAngle", "最大检测角度 (°)", 10.0, 3.0, 20.0,
                      "自动检测时考虑的最大倾斜角度。");
    defineBoolParam(paramSet, "showGuides", "显示参考线", 0,
                    "叠加两条水平参考线，方便确认画面是否水平。");
    defineStringParam(paramSet, "curveFile", "角度曲线 CSV 文件", kDefaultCurvePath,
                      "第一遍生成的时间-角度曲线。留空同样使用默认/内置曲线；填 - 使用内置逐帧检测。");
    defineDoubleParam(paramSet, "curveOffset", "曲线时间偏移 (秒，保持 0)", 0.0, -36000.0, 36000.0,
                      "一般保持 0 即可；异常大值会被自动忽略。只有片段不在时间线 0 点时才用于手动对齐。");

    gParamHost->paramDefine(paramSet, kOfxParamTypePage, "MainPage", &props);
    if (props) {
        setStringProp(props, kOfxPropLabel, 0, "Fd 自动调平");
        const char* children[] = {"autoLevel", "fineTune", "strength", "smoothing",
                                  "autoZoom", "zoom", "maxAngle", "showGuides",
                                  "curveFile", "curveOffset"};
        for (int i = 0; i < 10; ++i) {
            setStringProp(props, kOfxParamPropPageChild, i, children[i]);
        }
    }

    return kOfxStatOK;
}

static OfxStatus createInstance(OfxImageEffectHandle effect) {
    OfxPropertySetHandle effectProps = nullptr;
    if (gEffectHost->getPropertySet(effect, &effectProps) != kOfxStatOK || !effectProps) return kOfxStatFailed;

    OfxParamSetHandle paramSet = nullptr;
    gEffectHost->getParamSet(effect, &paramSet);

    InstanceData* data = new (std::nothrow) InstanceData();
    if (!data) return kOfxStatErrMemory;

    gEffectHost->clipGetHandle(effect, kOfxImageEffectSimpleSourceClipName, &data->sourceClip, nullptr);
    gEffectHost->clipGetHandle(effect, kOfxImageEffectOutputClipName, &data->outputClip, nullptr);

    gParamHost->paramGetHandle(paramSet, "autoLevel", &data->autoLevelParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "fineTune", &data->fineTuneParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "strength", &data->strengthParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "smoothing", &data->smoothingParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "autoZoom", &data->autoZoomParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "zoom", &data->zoomParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "maxAngle", &data->maxAngleParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "showGuides", &data->showGuidesParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "curveFile", &data->curveFileParam, nullptr);
    gParamHost->paramGetHandle(paramSet, "curveOffset", &data->curveOffsetParam, nullptr);

    if (gTimelineHost) {
        double first = 0.0, last = 0.0;
        if (gTimelineHost->getTimeBounds(effect, &first, &last) == kOfxStatOK && std::isfinite(first) && std::isfinite(last)) {
            data->timelineFirst = first;
            data->timelineLast = last;
            data->haveTimelineBounds = true;
        }
    }

    gPropHost->propSetPointer(effectProps, kOfxPropInstanceData, 0, (void*)data);
    {
        char buf[300];
        std::snprintf(buf, sizeof(buf), "v4 createInstance bounds=%d first=%.2f last=%.2f",
                      data->haveTimelineBounds ? 1 : 0, data->timelineFirst, data->timelineLast);
        debugLog(buf);
    }
    return kOfxStatOK;
}

static OfxStatus destroyInstance(OfxImageEffectHandle effect) {
    InstanceData* data = getInstanceData(effect);
    if (data) delete data;
    return kOfxStatOK;
}

static OfxStatus getSpatialRoD(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs,
                               OfxPropertySetHandle outArgs) {
    InstanceData* data = getInstanceData(effect);
    if (!data) return kOfxStatFailed;
    OfxTime time = 0.0;
    gPropHost->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    OfxRectD rod = {0.0, 0.0, 0.0, 0.0};
    if (gEffectHost->clipGetRegionOfDefinition(data->sourceClip, time, &rod) != kOfxStatOK) {
        return kOfxStatFailed;
    }
    gPropHost->propSetDoubleN(outArgs, kOfxImageEffectPropRegionOfDefinition, 4, &rod.x1);
    return kOfxStatOK;
}

static OfxStatus getSpatialRoI(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs,
                               OfxPropertySetHandle outArgs) {
    OfxRectD roi = {0.0, 0.0, 0.0, 0.0};
    gPropHost->propGetDoubleN(inArgs, kOfxImageEffectPropRegionOfInterest, 4, &roi.x1);
    gPropHost->propSetDoubleN(outArgs, "OfxImageClipPropRoI_Source", 4, &roi.x1);
    return kOfxStatOK;
}

static OfxStatus getClipPreferences(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs,
                                    OfxPropertySetHandle outArgs) {
    setStringProp(outArgs, "OfxImageClipPropComponents_Output", 0, kOfxImageComponentRGBA);
    setStringProp(outArgs, "OfxImageClipPropDepth_Output", 0, kOfxBitDepthFloat);
    return kOfxStatOK;
}

static OfxStatus isIdentity(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs,
                            OfxPropertySetHandle outArgs) {
    InstanceData* data = getInstanceData(effect);
    if (!data) return kOfxStatReplyDefault;
    OfxTime time = 0.0;
    gPropHost->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    int autoLevel = getIntParam(data->autoLevelParam, time);
    double fineTune = getDoubleParam(data->fineTuneParam, time);
    double zoom = getDoubleParam(data->zoomParam, time);
    int showGuides = getIntParam(data->showGuidesParam, time);

    if (!autoLevel && std::abs(fineTune) < 1e-6 && std::abs(zoom - 1.0) < 1e-6 && !showGuides) {
        setStringProp(outArgs, kOfxPropName, 0, kOfxImageEffectSimpleSourceClipName);
        return kOfxStatOK;
    }
    return kOfxStatReplyDefault;
}

static OfxStatus instanceChanged(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs,
                                 OfxPropertySetHandle outArgs) {
    (void)outArgs;
    InstanceData* data = getInstanceData(effect);
    if (!data || !inArgs || !gPropHost) return kOfxStatOK;

    char* changed = nullptr;
    gPropHost->propGetString(inArgs, kOfxPropName, 0, &changed);
    if (changed && (std::strcmp(changed, "autoLevel") == 0 ||
                    std::strcmp(changed, "maxAngle") == 0 ||
                    std::strcmp(changed, "smoothing") == 0)) {
        resetTracker(data);
    }
    if (changed && std::strcmp(changed, "curveFile") == 0) {
        std::lock_guard<std::mutex> lock(data->mtx);
        data->curve = CurveData();
    }
    return kOfxStatOK;
}

static OfxStatus purgeCaches(OfxImageEffectHandle effect) {
    // Keep the current level angle across Resolve cache purges; otherwise
    // playback can snap to a fresh detection and make the frame jump.
    (void)effect;
    return kOfxStatOK;
}

static OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs,
                        OfxPropertySetHandle outArgs) {
    InstanceData* data = getInstanceData(effect);
    if (!data || !data->sourceClip || !data->outputClip) return kOfxStatFailed;

    OfxTime time = 0.0;
    OfxRectI renderWindow = {0, 0, 0, 0};
    gPropHost->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    gPropHost->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, &renderWindow.x1);

    // Fetch source and output buffers.
    OfxPropertySetHandle srcImg = nullptr;
    OfxPropertySetHandle dstImg = nullptr;
    if (gEffectHost->clipGetImage(data->sourceClip, time, nullptr, &srcImg) != kOfxStatOK || !srcImg) {
        return kOfxStatFailed;
    }
    if (gEffectHost->clipGetImage(data->outputClip, time, nullptr, &dstImg) != kOfxStatOK || !dstImg) {
        gEffectHost->clipReleaseImage(srcImg);
        return kOfxStatFailed;
    }

    OfxStatus status = kOfxStatOK;
    void* srcPtr = nullptr;
    void* dstPtr = nullptr;
    int srcRowBytes = 0, dstRowBytes = 0;
    OfxRectI srcRect = {0, 0, 0, 0}, dstRect = {0, 0, 0, 0};
    char* srcDepth = nullptr;
    char* dstDepth = nullptr;

    gPropHost->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
    gPropHost->propGetInt(srcImg, kOfxImagePropRowBytes, 0, &srcRowBytes);
    gPropHost->propGetIntN(srcImg, kOfxImagePropBounds, 4, &srcRect.x1);
    gPropHost->propGetString(srcImg, kOfxImageEffectPropPixelDepth, 0, &srcDepth);

    gPropHost->propGetPointer(dstImg, kOfxImagePropData, 0, &dstPtr);
    gPropHost->propGetInt(dstImg, kOfxImagePropRowBytes, 0, &dstRowBytes);
    gPropHost->propGetIntN(dstImg, kOfxImagePropBounds, 4, &dstRect.x1);
    gPropHost->propGetString(dstImg, kOfxImageEffectPropPixelDepth, 0, &dstDepth);

    bool srcFloat = srcDepth && std::strcmp(srcDepth, kOfxBitDepthFloat) == 0;
    bool dstFloat = dstDepth && std::strcmp(dstDepth, kOfxBitDepthFloat) == 0;

    if (!srcPtr || !dstPtr || !srcFloat || !dstFloat ||
        srcRect.x2 <= srcRect.x1 || srcRect.y2 <= srcRect.y1) {
        status = kOfxStatErrImageFormat;
    } else {
        const float* src = (const float*)srcPtr;
        float* dst = (float*)dstPtr;
        const int srcW = srcRect.x2 - srcRect.x1;
        const int srcH = srcRect.y2 - srcRect.y1;

        int autoLevel = getIntParam(data->autoLevelParam, time);
        double fineTune = getDoubleParam(data->fineTuneParam, time);
        double strength = std::clamp(getDoubleParam(data->strengthParam, time), 0.0, 1.0);
        double smoothing = std::clamp(getDoubleParam(data->smoothingParam, time), 0.0, 0.95);
        int autoZoom = getIntParam(data->autoZoomParam, time);
        double zoom = std::clamp(getDoubleParam(data->zoomParam, time), 1.0, 2.0);
        double maxAngle = std::clamp(getDoubleParam(data->maxAngleParam, time), 3.0, 20.0);
        int showGuides = getIntParam(data->showGuidesParam, time);

        double hostFps = getHostFrameRate(effect, data, srcImg);
        if (hostFps < 1.0 || hostFps > 240.0) hostFps = 24.0;
        double timeSec = time / hostFps;
        double autoAngle = 0.0;
        double curveLocalT = 0.0;
        double curveOffset = 0.0;
        bool curveUsed = false;
        std::string rawCurvePath;
        std::string curveSource = "detector";
        if (autoLevel) {
            rawCurvePath = getStringParam(data->curveFileParam, time);
            curveOffset = getDoubleParam(data->curveOffsetParam, time);
            if (!std::isfinite(curveOffset) || std::abs(curveOffset) > 600.0) curveOffset = 0.0;
            bool forceDetector = (rawCurvePath == "-");
            std::string curvePath = rawCurvePath.empty() ? std::string(kDefaultCurvePath) : rawCurvePath;
            if (!forceDetector) {
                std::lock_guard<std::mutex> lock(data->mtx);
                loadCurveLocked(data, curvePath);
                if (!data->curve.loaded) {
                    // Loaded fallback: the default curve is embedded in the DLL
                    // so this project works even if the external CSV path fails
                    // or the host truncates non-ASCII path strings.
                    loadEmbeddedCurveLocked(data);
                }
                if (data->curve.loaded) {
                    curveLocalT = mapCurveTime(data, time, curveOffset, hostFps);
                    bool ok = false;
                    double a = sampleCurveLocked(data, curveLocalT, &ok);
                    if (ok) {
                        autoAngle = a;
                        curveUsed = true;
                        curveSource = data->curve.path;
                    }
                }
            }
            if (!curveUsed) {
                const long long key = (long long)std::llround(timeSec * 1000000.0);
                bool needDetect = false;
                {
                    std::lock_guard<std::mutex> lock(data->mtx);
                    needDetect = data->rawCache.find(key) == data->rawCache.end();
                }
                if (needDetect) {
                    // Raw detection depends only on this frame's pixels, so it is
                    // cached by frame time. Duplicate renders reuse it directly.
                    fd::DetectResult det = fd::detectHorizon(src, srcW, srcH, srcRowBytes, maxAngle);
                    std::lock_guard<std::mutex> lock(data->mtx);
                    data->rawCache.emplace(key, RawSample{det.angleDeg, det.valid});
                }
                {
                    std::lock_guard<std::mutex> lock(data->mtx);
                    autoAngle = computeFilteredAngle(data, key, smoothing);
                }
            }
        }

        double finalAngle = std::clamp(autoAngle * strength + fineTune, -35.0, 35.0);
        {
            static int renderLogCount = 0;
            int rc = renderLogCount++;
            if (rc < 80 || (rc % 500) == 0) {
                char buf[700];
                std::snprintf(buf, sizeof(buf),
                    "v4 render#%d t=%.3f fps=%.2f sec=%.3f off=%.2f bounds=%d first=%.2f last=%.2f raw=[%s] usedCurve=%d src=[%s] curveT=%.3f auto=%.3f final=%.3f",
                    rc, time, hostFps, timeSec, curveOffset, data->haveTimelineBounds ? 1 : 0, data->timelineFirst, data->timelineLast,
                    rawCurvePath.c_str(), curveUsed ? 1 : 0, curveSource.c_str(),
                    curveLocalT, autoAngle, finalAngle);
                debugLog(buf);
            }
        }
        double scale = zoom;
        if (autoZoom) {
            scale *= fd::computeAutoScale((double)srcW, (double)srcH, finalAngle);
            scale *= 1.002; // tiny safety margin against rounding at corners
        }

        int winX1 = std::max(renderWindow.x1, dstRect.x1);
        int winY1 = std::max(renderWindow.y1, dstRect.y1);
        int winX2 = std::min(renderWindow.x2, dstRect.x2);
        int winY2 = std::min(renderWindow.y2, dstRect.y2);

        fd::renderRotated(src, srcRect.x1, srcRect.y1, srcW, srcH, srcRowBytes,
                          dst, dstRect.x1, dstRect.y1, dstRowBytes,
                          winX1, winY1, winX2, winY2,
                          finalAngle, scale, showGuides != 0);
    }

    gEffectHost->clipReleaseImage(srcImg);
    gEffectHost->clipReleaseImage(dstImg);
    return status;
}

static OfxStatus pluginMain(const char* action, const void* handle,
                            OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    if (!action) return kOfxStatErrUnknown;
    OfxImageEffectHandle effect = (OfxImageEffectHandle)handle;

    try {
        if (std::strcmp(action, kOfxActionLoad) == 0) return onLoad();
        if (std::strcmp(action, kOfxActionUnload) == 0) return onUnload();
        if (std::strcmp(action, kOfxActionDescribe) == 0) return describe(effect);
        if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0)
            return describeInContext(effect, inArgs);
        if (std::strcmp(action, kOfxActionCreateInstance) == 0) return createInstance(effect);
        if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return destroyInstance(effect);
        if (std::strcmp(action, kOfxActionInstanceChanged) == 0)
            return instanceChanged(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxActionPurgeCaches) == 0) return purgeCaches(effect);
        if (std::strcmp(action, kOfxImageEffectActionIsIdentity) == 0)
            return isIdentity(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionRender) == 0)
            return render(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionGetRegionOfDefinition) == 0)
            return getSpatialRoD(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionGetRegionsOfInterest) == 0)
            return getSpatialRoI(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionGetClipPreferences) == 0)
            return getClipPreferences(effect, inArgs, outArgs);
    } catch (const std::bad_alloc&) {
        return kOfxStatErrMemory;
    } catch (...) {
        return kOfxStatErrUnknown;
    }
    return kOfxStatReplyDefault;
}

static void setHost(OfxHost* host) {
    gHost = host;
}

static OfxPlugin fdAutoLevelPlugin = {
    kOfxImageEffectPluginApi,
    1,
    "com.buerjia.FdAutoLevel",
    4,
    0,
    setHost,
    pluginMain
};

FD_EXPORT int OfxGetNumberOfPlugins(void) {
    return 1;
}

FD_EXPORT OfxPlugin* OfxGetPlugin(int nth) {
    if (nth == 0) return &fdAutoLevelPlugin;
    return nullptr;
}