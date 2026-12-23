// FdAutoLevel.cpp - OpenFX plugin for DaVinci Resolve (Windows)
// Implements automatic horizon levelling with manual fine tune and auto zoom-to-fill.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <string>

#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMultiThread.h"
#include "FdCore.hpp"

#if defined(_WIN32)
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

struct RawSample {
    double angle = 0.0;
    bool valid = false;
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

    std::mutex mtx;
    // Raw per-frame detections keyed by time (microseconds). The smoothed angle
    // for any frame is recomputed deterministically from samples up to that time,
    // so Resolve re-rendering a frame or rendering out of order cannot drift/jitter.
    std::map<long long, RawSample> rawCache;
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

// Recompute the smoothed angle for frame `uptoKey` from all cached detections
// up to that frame. Always starts from the last timeline gap (> 0.6 s), so the
// result is a pure function of time and already-cached samples.
static double computeFilteredAngle(InstanceData* data, long long uptoKey, double smoothing) {
    bool hasAngle = false;
    double filteredAngle = 0.0;
    double prevTime = 0.0;
    double pendingAngle = 0.0;
    int pendingCount = 0;
    double pendingStart = 0.0;

    for (auto it = data->rawCache.begin(); it != data->rawCache.end(); ++it) {
        if (it->first > uptoKey) break;
        const double t = it->first / 1000000.0;
        const RawSample& s = it->second;

        if (hasAngle && t - prevTime > 0.6) {
            hasAngle = false;
            pendingCount = 0;
            pendingStart = 0.0;
        }
        if (!hasAngle) {
            if (s.valid) {
                filteredAngle = s.angle;
                hasAngle = true;
            }
            prevTime = t;
            continue;
        }

        const double dt = t - prevTime;
        if (s.valid) {
            double diff = s.angle - filteredAngle;
            bool accept = true;
            bool acceptedPending = false;

            if (smoothing > 0.05 && std::abs(diff) > 2.0) {
                // Sudden large jump: likely a wrong line family on this frame.
                // Only follow it after several consecutive frames agree.
                if (pendingCount > 0 &&
                    std::abs(s.angle - pendingAngle) < 1.5) {
                    pendingCount++;
                    pendingAngle = 0.5 * (pendingAngle + s.angle);
                } else {
                    pendingAngle = s.angle;
                    pendingCount = 1;
                    pendingStart = t;
                }
                if (pendingCount < 3 || (t - pendingStart) < 0.35) {
                    accept = false;
                } else {
                    acceptedPending = true;
                    pendingCount = 0;
                    pendingStart = t;
                    diff = pendingAngle - filteredAngle;
                }
            } else {
                pendingCount = 0;
            }

            if (accept) {
                if (smoothing <= 0.05) {
                    filteredAngle = s.angle;
                } else if (std::abs(diff) > 0.06) {
                    // Stronger low-pass to suppress per-frame detection noise.
                    double tau = 0.05 + smoothing * 0.60;
                    double alpha = 1.0 - std::exp(-dt / tau);
                    if (acceptedPending) {
                        alpha = std::max(alpha, 0.30);
                    } else if (std::abs(diff) > 1.2) {
                        alpha = std::min(0.55, alpha + std::min(0.25, 0.03 * (std::abs(diff) - 1.2)));
                    }
                    double newAngle = filteredAngle + alpha * diff;
                    double maxStep = dt * 40.0; // slew limit 40 deg/s
                    newAngle = std::clamp(newAngle, filteredAngle - maxStep, filteredAngle + maxStep);
                    filteredAngle = newAngle;
                }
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

    gParamHost->paramDefine(paramSet, kOfxParamTypePage, "MainPage", &props);
    if (props) {
        setStringProp(props, kOfxPropLabel, 0, "Fd 自动调平");
        const char* children[] = {"autoLevel", "fineTune", "strength", "smoothing",
                                  "autoZoom", "zoom", "maxAngle", "showGuides"};
        for (int i = 0; i < 8; ++i) {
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

    gPropHost->propSetPointer(effectProps, kOfxPropInstanceData, 0, (void*)data);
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

        double autoAngle = 0.0;
        if (autoLevel) {
            const long long key = (long long)std::llround(time * 1000000.0);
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

        double finalAngle = std::clamp(autoAngle * strength + fineTune, -35.0, 35.0);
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
    1,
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