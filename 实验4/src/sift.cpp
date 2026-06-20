#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<cmath>
#include<queue>
#include <unordered_map>
#include <unordered_set>
#include <cfloat>
#include "feature_match_utils.h"

using namespace std;
using namespace cv;

// 高斯金字塔参数
struct GaussianPyramidParams {
    int octaves;      // 金字塔组数
    int intervals;    // 每组尺度间隔数 S
    float sigma;     // 初始 sigma
};

// 极值点
struct ExtremaPoint {
    int octave;   // 所在组
    int layer;    // 所在 DoG 层
    int x;        // 列坐标
    int y;        // 行坐标
    float value;  // 当前点的 DoG 响应值
};

// 偏移极值点
struct KeyPointInfo {
    int octave;      // 所在组
    int layer;       // 所在层（DoG 层）
    float x;         // 精定位后的列坐标
    float y;         // 精定位后的行坐标
    float sigma;     // 该点对应的尺度
    float response;  // 插值后的 DoG 响应
    float angle;     // 主方向
};

// 描述子
struct SIFTDescriptor {
    KeyPointInfo kp;
    vector<float> desc;   // 128 维
};

// --------------------- 工具函数 ------------------------
void loadGrayFloat(string path, Mat& img) {
    // 读取灰度图

    img = imread(path, IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "ImageRead Failure!" << endl;
        return;
    }
    img.convertTo(img, CV_32F, 1.0 / 255.0);

    return;
}
void drawExtremaPoints(const Mat& img, const vector<ExtremaPoint>& points, int octave) {
    // 绘制极值点

    Mat vis;
    img.convertTo(vis, CV_8U, 255.0);
    cvtColor(vis, vis, COLOR_GRAY2BGR);

    for (const auto& pt : points) {
        if (pt.octave != octave) continue;

        circle(vis, Point(pt.x, pt.y), 2, Scalar(0, 0, 255), 1);
    }

    imshow("Extrema", vis);
    waitKey();
}
void drawKeyPoints(const Mat& img, const vector<KeyPointInfo>& keyPoints, int octave) {
    // 绘制精确定位后的关键点

    Mat vis;
    img.convertTo(vis, CV_8U, 255.0);
    cvtColor(vis, vis, COLOR_GRAY2BGR);

    for (const auto& kp : keyPoints) {
        if (kp.octave != octave) continue;

        circle(vis, Point(cvRound(kp.x), cvRound(kp.y)), 2, Scalar(0, 255, 0), 1);
    }

    imshow("Localized KeyPoints", vis);
    waitKey(0);
    destroyAllWindows();
}
void saveGaussainPyramid(const vector<vector<Mat>>& gaussPyr) {
    // 保存高斯金字塔图像

    for (int o = 0; o < (int)gaussPyr.size(); ++o) {
        for (int s = 0; s < (int)gaussPyr[o].size(); ++s) {
            Mat out;
            gaussPyr[o][s].convertTo(out, CV_8U, 255.0); // 保存前转回 8 位图

            string filename = "./output/images/E4/gauss_octave_" + to_string(o) +
                "_level_" + to_string(s) + ".png";

            imwrite(filename, out);

            cout << "Saved: " << filename
                << "  size = " << out.cols << "x" << out.rows << endl;
        }
    }
}
void saveDoGPyramid(const vector<vector<Mat>>& dogPyr) {
    // 保存 DoG 金字塔图像

    for (int o = 0; o < (int)dogPyr.size(); ++o) {
        for (int s = 0; s < (int)dogPyr[o].size(); ++s) {
            Mat normImg, out;
            normalize(dogPyr[o][s], normImg, 0, 255, NORM_MINMAX);
            normImg.convertTo(out, CV_8U);

            string filename = "./output/images/E4/dog_octave_" + to_string(o) +
                "_level_" + to_string(s) + ".png";
            imwrite(filename, out);
        }
    }
}
float normalizeAngle(float angle) {
    // 角度映射到 [0, 360]
    while (angle < 0.0f) angle += 360.0f;
    while (angle >= 360.0f) angle -= 360.0f;
    return angle;
}
Mat descriptorsToMat(const vector<SIFTDescriptor>& descriptors) {
    // 描述子格式转换

    if (descriptors.empty()) {
        return Mat();
    }

    int n = static_cast<int>(descriptors.size());
    int dim = 128;
    Mat mat(n, dim, CV_32F);

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < dim; k++) {
            mat.at<float>(i, k) = descriptors[i].desc[k];
        }
    }

    return mat;
}
vector<KeyPoint> convertToCvKeyPoints(const vector<KeyPointInfo>& keyPoints) {
    // 关键点格式转换

    vector<KeyPoint> cvKeyPoints;
    cvKeyPoints.reserve(keyPoints.size());

    for (const auto& kp : keyPoints) {
        KeyPoint cvkp;

        // kp.x/kp.y 是组内坐标，需乘以 2^octave 映射回原图坐标
        float scale = pow(2.0f, (float)kp.octave);
        cvkp.pt = Point2f(kp.x * scale, kp.y * scale);

        // kp.sigma 是全局尺度，直接用于原图空间，diameter = 2 * sigma
        cvkp.size = 2.0f * kp.sigma;

        cvkp.angle = kp.angle;
        cvkp.response = kp.response;

        cvkp.octave = kp.octave;

        cvkp.class_id = -1;

        cvKeyPoints.push_back(cvkp);
    }

    return cvKeyPoints;
}
// --------------------- 工具函数 ------------------------

vector<vector<float>> buildGaussianKernel2D(float sigma) {
    // 构建 2D 高斯核

    int radius = static_cast<int>(ceil(3.0 * sigma)); // 核半径 ceil(3σ)
    int ksize = 2 * radius + 1;                       // 核大小取奇数

    vector<vector<float>> kernel(ksize, vector<float>(ksize, 0.0));
    float sum = 0.0;
    float sigma2 = sigma * sigma;

    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            float value = exp(-(x * x + y * y) / (2.0 * sigma2));
            kernel[y + radius][x + radius] = value;
            sum += value;
        }
    }

    // 归一化权重
    for (int y = 0; y < ksize; ++y) {
        for (int x = 0; x < ksize; ++x) {
            kernel[y][x] /= sum;
        }
    }

    return kernel;
}

Mat gaussianBlurManual2D(const Mat& src, float sigma) {
    // 高斯模糊

    vector<vector<float>> kernel = buildGaussianKernel2D(sigma);

    int rows = src.rows;
    int cols = src.cols;
    int r = static_cast<int>(kernel.size() / 2);

    Mat dst(rows, cols, CV_32F, Scalar(0));

    // 边界填充
    Mat padded;
    copyMakeBorder(src, padded, r, r, r, r, BORDER_REPLICATE);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float sum = 0.0;

            for (int u = -r; u <= r; u++) {
                for (int v = -r; v <= r; v++) {
                    float pixel = padded.at<float>(i + r + u, j + r + v);
                    float weight = kernel[u + r][v + r];

                    sum += pixel * weight;
                }
            }

            dst.at<float>(i, j) = sum;
        }
    }

    return dst;
}

vector<float> computeIncrementalSigmas(int intervals, float sigma) {
    // 计算当前层增量模糊参数

    int numLevels = intervals + 3;          // 每组 S+3 张高斯图
    vector<float> sig(numLevels, 0.0);

    float k = pow(2.0, 1.0 / intervals);   // 组内相邻层总尺度倍率

    sig[0] = sigma;                                                     // 第 0 层基础 sigma

    for (int i = 1; i < numLevels; ++i) {
        float sigmaPrev = sigma * pow(k, i - 1);                        // 上一层 sigma
        float sigmaTotal = sigmaPrev * k;                               // 当前层 sigma
        sig[i] = sqrt(sigmaTotal * sigmaTotal - sigmaPrev * sigmaPrev); // 层间增量 sigma
    }

    return sig;
}

Mat downsampleBy2(const Mat& src) {
    // 2 倍降采样

    int newRows = src.rows / 2;
    int newCols = src.cols / 2;

    if (newRows <= 0 || newCols <= 0) {
        throw invalid_argument("Image too small to downsample.");
    }

    Mat dst(newRows, newCols, CV_32F, Scalar(0));

    for (int y = 0; y < newRows; ++y) {
        for (int x = 0; x < newCols; ++x) {
            dst.at<float>(y, x) = src.at<float>(2 * y, 2 * x); // 隔点采样
        }
    }

    return dst;
}

vector<vector<Mat>> buildGaussianPyramid(const Mat& baseGrayFloat,
                                         const GaussianPyramidParams& params) {
    // 构建高斯金字塔

    vector<vector<Mat>> pyramid(params.octaves);
    vector<float> sig = computeIncrementalSigmas(params.intervals, params.sigma);

    Mat currentBase = baseGrayFloat.clone();    // 当前 octave 的基图

    // 构建每一组
    for (int o = 0; o < params.octaves; ++o) {
        // 每组层数
        int numLevels = params.intervals + 3;
        pyramid[o].resize(numLevels);

        if (o == 0) {
            // 对第 0 组第 0 层进行初始模糊
            pyramid[o][0] = gaussianBlurManual2D(currentBase, params.sigma);
        } else {
            pyramid[o][0] = currentBase.clone();
        }

        for (int s = 1; s < numLevels; ++s) {
            pyramid[o][s] = gaussianBlurManual2D(pyramid[o][s - 1], sig[s]);    // 在上一层基础上进行增量模糊
        }

        if (o < params.octaves - 1) {
            currentBase = downsampleBy2(pyramid[o][params.intervals]);          // 用本组第 S 层降采样生成下一组基图
        }
    }

    return pyramid;
}

vector<vector<Mat>> buildDoGPyramid(const vector<vector<Mat>>& gaussPyr) {
    // 构建 DoG 金字塔

    int octaves = gaussPyr.size();
    vector<vector<Mat>> dogPyr(octaves);

    for (int o = 0; o < octaves; ++o) {
        int numGauss = gaussPyr[o].size();
        int numDoG = numGauss - 1;                              // 每组 DoG 图数 = 高斯图数 - 1
        dogPyr[o].resize(numDoG);

        for (int s = 0; s < numDoG; ++s) {
            dogPyr[o][s] = gaussPyr[o][s] - gaussPyr[o][s + 1]; // 相邻高斯层差分
        }
    }

    return dogPyr;
}

bool isExtrema(const vector<vector<Mat>>& dogPyr, int o, int s, int y, int x) {
    // 是否为邻域内极值点

    float val = dogPyr[o][s].at<float>(y, x);

    bool isMax = true;
    bool isMin = true;

    // 18 + 8 邻域
    for (int ds = -1; ds <= 1; ++ds) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                // 跳过自身
                if (ds == 0 && dy == 0 && dx == 0) continue;

                float neighbor = dogPyr[o][s + ds].at<float>(y + dy, x + dx);

                if (val <= neighbor) isMax = false;
                if (val >= neighbor) isMin = false;

                if (!isMax && !isMin) return false;
            }
        }
    }

    return isMax || isMin;
}
vector<ExtremaPoint> detectExtremaPoints(const vector<vector<Mat>>& dogPyr, float contrastThresh) {
    // 极值点检测

    vector<ExtremaPoint> extremaPoints;

    int octaves = dogPyr.size();

    // 遍历每一组
    for (int o = 0; o < octaves; ++o) {
        int numLayers = dogPyr[o].size();

        // 遍历除底/顶层以外的层
        for (int s = 1; s < numLayers - 1; ++s) {
            int rows = dogPyr[o][s].rows;
            int cols = dogPyr[o][s].cols;

            // 跳过没有完整 3*3 邻域的边缘
            for (int y = 1; y < rows - 1; ++y) {
                for (int x = 1; x < cols - 1; ++x) {
                    float val = dogPyr[o][s].at<float>(y, x);

                    if (fabs(val) < contrastThresh) continue;

                    // 记录极值点
                    if (isExtrema(dogPyr, o, s, y, x)) {
                        ExtremaPoint pt;
                        pt.octave = o;
                        pt.layer = s;
                        pt.x = x;
                        pt.y = y;
                        pt.value = val;

                        extremaPoints.push_back(pt);
                    }
                }
            }
        }
    }

    return extremaPoints;
}

Vec3f calcGradient3D(const vector<vector<Mat>>& dogPyr, int o, int s, int y, int x) {
    // x 方向一阶导(离散近似)
    float dx = (dogPyr[o][s].at<float>(y, x + 1) - dogPyr[o][s].at<float>(y, x - 1)) * 0.5f;

    // y 方向一阶导(离散近似)
    float dy = (dogPyr[o][s].at<float>(y + 1, x) - dogPyr[o][s].at<float>(y - 1, x)) * 0.5f;

    // 尺度方向一阶导(离散近似)
    float ds = (dogPyr[o][s + 1].at<float>(y, x) - dogPyr[o][s - 1].at<float>(y, x)) * 0.5f;

    return Vec3f(dx, dy, ds);
}
Matx33f calcHessian3D(const vector<vector<Mat>>& dogPyr, int o, int s, int y, int x) {
    // Hessain 矩阵: 描述某个点附近的弯曲情况

    float center = dogPyr[o][s].at<float>(y, x);

    // 三个主方向上的二阶导
    float dxx = dogPyr[o][s].at<float>(y, x + 1) + dogPyr[o][s].at<float>(y, x - 1) - 2.0f * center;
    float dyy = dogPyr[o][s].at<float>(y + 1, x) + dogPyr[o][s].at<float>(y - 1, x) - 2.0f * center;
    float dss = dogPyr[o][s + 1].at<float>(y, x) + dogPyr[o][s - 1].at<float>(y, x) - 2.0f * center;

    // 三个混合二阶导
    float dxy = (
        dogPyr[o][s].at<float>(y + 1, x + 1) - dogPyr[o][s].at<float>(y + 1, x - 1) -
        dogPyr[o][s].at<float>(y - 1, x + 1) + dogPyr[o][s].at<float>(y - 1, x - 1)
        ) * 0.25f;

    float dxs = (
        dogPyr[o][s + 1].at<float>(y, x + 1) - dogPyr[o][s + 1].at<float>(y, x - 1) -
        dogPyr[o][s - 1].at<float>(y, x + 1) + dogPyr[o][s - 1].at<float>(y, x - 1)
        ) * 0.25f;

    float dys = (
        dogPyr[o][s + 1].at<float>(y + 1, x) - dogPyr[o][s + 1].at<float>(y - 1, x) -
        dogPyr[o][s - 1].at<float>(y + 1, x) + dogPyr[o][s - 1].at<float>(y - 1, x)
        ) * 0.25f;

    return Matx33f(
        dxx, dxy, dxs,
        dxy, dyy, dys,
        dxs, dys, dss
    );
}
bool isEdgeLike(const vector<vector<Mat>>& dogPyr, int o, int s, int y, int x, float edgeThresh) {
    // 是否边缘响应点（利用 Hessain 矩阵）

    float center = dogPyr[o][s].at<float>(y, x);

    float dxx = dogPyr[o][s].at<float>(y, x + 1) + dogPyr[o][s].at<float>(y, x - 1) - 2.0f * center;
    float dyy = dogPyr[o][s].at<float>(y + 1, x) + dogPyr[o][s].at<float>(y - 1, x) - 2.0f * center;

    float dxy = (
        dogPyr[o][s].at<float>(y + 1, x + 1) - dogPyr[o][s].at<float>(y + 1, x - 1) -
        dogPyr[o][s].at<float>(y - 1, x + 1) + dogPyr[o][s].at<float>(y - 1, x - 1)
        ) * 0.25f;

    float tr = dxx + dyy;                 // Hessian 的迹
    float det = dxx * dyy - dxy * dxy;    // Hessian 的行列式

    if (det <= 0.0f) return true;         // det <= 0 说明局部形状不稳定，直接视为坏点

    float r = edgeThresh;
    float edgeLimit = (r + 1.0f) * (r + 1.0f) / r;

    return (tr * tr / det) >= edgeLimit;  // 主曲率比过大，说明更像边缘点
}
bool refineExtremaPoint(const vector<vector<Mat>>& dogPyr,
                        const GaussianPyramidParams& params,
                        const ExtremaPoint& candidate,
                        KeyPointInfo& kp,
                        float contrastThresh,
                        float edgeThresh,
                        int maxIters = 5) {
    // 插值关键点

    int o = candidate.octave;
    int s = candidate.layer;
    int x = candidate.x;
    int y = candidate.y;

    int numLayers = dogPyr[o].size();
    int rows = dogPyr[o][0].rows;
    int cols = dogPyr[o][0].cols;

    Vec3f offset(0, 0, 0);

    // 泰勒插值
    for (int iter = 0; iter < maxIters; ++iter) {
        // 保证当前点有完整的 3x3x3 邻域
        if (s <= 0 || s >= numLayers - 1 || y <= 0 || y >= rows - 1 || x <= 0 || x >= cols - 1) {
            return false;
        }

        Vec3f grad = calcGradient3D(dogPyr, o, s, y, x);       // 计算一阶导
        Matx33f hessian = calcHessian3D(dogPyr, o, s, y, x);   // 计算 3D Hessian

        // Hessain 逆矩阵
        Matx33f invHessian;
        double det = determinant(hessian);
        if (fabs(det) < 1e-10) return false;                   // Hessian 不可逆，说明拟合不稳定

        invert(hessian, invHessian, DECOMP_LU);
        offset = -(invHessian * grad);                         // 解出偏移量：-H^{-1}g

        // 若偏移量都落在当前网格单元内部，则认为收敛
        if (fabs(offset[0]) < 0.5f && fabs(offset[1]) < 0.5f && fabs(offset[2]) < 0.5f) {
            break;
        }

        // 将候选点移动到更接近真实极值的位置
        x += cvRound(offset[0]);
        y += cvRound(offset[1]);
        s += cvRound(offset[2]);
    }

    // 最终位置仍需满足邻域完整
    if (s <= 0 || s >= numLayers - 1 || y <= 0 || y >= rows - 1 || x <= 0 || x >= cols - 1) {
        return false;
    }

    Vec3f grad = calcGradient3D(dogPyr, o, s, y, x);
    Matx33f hessian = calcHessian3D(dogPyr, o, s, y, x);

    Matx33f invHessian;
    double det = determinant(hessian);
    if (fabs(det) < 1e-10) return false;

    invert(hessian, invHessian, DECOMP_LU);
    offset = -(invHessian * grad);                                 // 再算一次最终偏移

    // 若最终偏移仍然太大，说明没有稳定收敛
    if (fabs(offset[0]) >= 1.5f || fabs(offset[1]) >= 1.5f || fabs(offset[2]) >= 1.5f) {
        return false;
    }

    float val = dogPyr[o][s].at<float>(y, x);

    // 插值后的 DoG 响应值
    float contrast = val + 0.5f * (grad[0] * offset[0] + grad[1] * offset[1] + grad[2] * offset[2]);

    if (fabs(contrast) < contrastThresh) return false;            // 去除低对比度点

    if (isEdgeLike(dogPyr, o, s, y, x, edgeThresh)) return false; // 去除边缘响应点

    // 计算该点对应的尺度
    float k = pow(2.0f, 1.0f / params.intervals);
    float sigma = params.sigma * pow(2.0f, (float)o) * pow(k, s + offset[2]);

    // 记录关键点信息
    kp.octave = o;
    kp.layer = s;
    kp.x = x + offset[0];
    kp.y = y + offset[1];
    kp.sigma = sigma;
    kp.response = contrast;

    return true;
}
vector<KeyPointInfo> localizeKeyPoints(const vector<vector<Mat>>& dogPyr,
                                       const GaussianPyramidParams& params,
                                       const vector<ExtremaPoint>& extremaPoints,
                                       float contrastThresh,
                                       float edgeThresh) {
    // 关键点定位

    vector<KeyPointInfo> keyPoints;

    // 遍历每个极值点
    for (const auto& pt : extremaPoints) {
        KeyPointInfo kp;

        // 精确定位与筛选
        if (refineExtremaPoint(dogPyr, params, pt, kp, contrastThresh, edgeThresh)) {
            keyPoints.push_back(kp);
        }
    }

    return keyPoints;
}

// 计算方向直方图，返回平滑后的直方图
bool computeOrientationHist(const vector<vector<Mat>>& gaussPyr,
                             const KeyPointInfo& kp,
                             vector<float>& smoothHist,
                             int numBins = 36) {
    int o = kp.octave;
    int s = kp.layer;

    const Mat& img = gaussPyr[o][s];

    int cx = cvRound(kp.x);
    int cy = cvRound(kp.y);

    if (cx <= 0 || cx >= img.cols - 1 || cy <= 0 || cy >= img.rows - 1) {
        return false;
    }

    float localSigma = kp.sigma / pow(2.0f, (float)kp.octave);
    float sigma_ori = 1.5f * localSigma;
    int radius = cvRound(3.0f * sigma_ori);

    vector<float> hist(numBins, 0.0f);

    for (int dy = -radius; dy <= radius; ++dy) {
        int y = cy + dy;
        if (y <= 0 || y >= img.rows - 1) continue;

        for (int dx = -radius; dx <= radius; ++dx) {
            int x = cx + dx;
            if (x <= 0 || x >= img.cols - 1) continue;

            float dist2 = (float)(dx * dx + dy * dy);
            if (dist2 > (float)(radius * radius)) continue;

            float gx = img.at<float>(y, x + 1) - img.at<float>(y, x - 1);
            float gy = img.at<float>(y - 1, x) - img.at<float>(y + 1, x);

            float magnitude = sqrt(gx * gx + gy * gy);
            float angle = atan2(gy, gx) * 180.0f / CV_PI;
            angle = normalizeAngle(angle);

            float weight = exp(-dist2 / (2.0f * sigma_ori * sigma_ori));
            float vote = weight * magnitude;

            float binFloat = angle * numBins / 360.0f;
            int bin0 = cvFloor(binFloat);
            float frac = binFloat - bin0;

            int b0 = (bin0 + numBins) % numBins;
            int b1 = (bin0 + 1) % numBins;

            hist[b0] += (1.0f - frac) * vote;
            hist[b1] += frac * vote;
        }
    }

    // 直方图平滑
    smoothHist.assign(numBins, 0.0f);
    for (int iter = 0; iter < 6; ++iter) {
        vector<float> tmp(numBins);
        for (int i = 0; i < numBins; ++i) {
            tmp[i] = (hist[(i - 1 + numBins) % numBins] + hist[i] + hist[(i + 1) % numBins]) / 3.0f;
        }
        hist = tmp;
    }
    smoothHist = hist;

    return true;
}

vector<KeyPointInfo> assignOrientations(const vector<vector<Mat>>& gaussPyr,
                                        const vector<KeyPointInfo>& localizedKeyPoints,
                                        int numBins = 36) {
    // 给所有关键点分配主方向

    vector<KeyPointInfo> finalKeyPoints;

    for (const auto& kpBase : localizedKeyPoints) {
        vector<float> smoothHist;
        if (!computeOrientationHist(gaussPyr, kpBase, smoothHist, numBins)) continue;

        // 找主峰值
        float bestVal = *max_element(smoothHist.begin(), smoothHist.end());
        if (bestVal <= 1e-8f) continue;

        float peakThresh = 0.8f * bestVal;

        for (int i = 0; i < numBins; ++i) {
            float val = smoothHist[i];
            float prev = smoothHist[(i - 1 + numBins) % numBins];
            float next = smoothHist[(i + 1) % numBins];

            // 必须是局部极大值且超过阈值
            if (val < peakThresh || val <= prev || val <= next) continue;

            // 抛物线插值精确定位峰值
            float denom = prev - 2.0f * val + next;
            float offset = (fabs(denom) > 1e-8f) ? 0.5f * (prev - next) / denom : 0.0f;
            float angle = normalizeAngle(360.0f * (i + offset) / numBins);

            KeyPointInfo kp = kpBase;
            kp.angle = angle;
            finalKeyPoints.push_back(kp);
        }
    }

    return finalKeyPoints;
}

bool computeSIFTDescriptorOne(const vector<vector<Mat>>& gaussPyr,
                              const KeyPointInfo& kp,
                              vector<float>& descriptor,
                              int gridSize = 4,
                              int numBins = 8,
                              float clipValue = 0.2f) {
    // 生成单个特征描述子

    int o = kp.octave;
    int s = kp.layer;

    const Mat& img = gaussPyr[o][s];

    float cx = kp.x;
    float cy = kp.y;
    float angle = kp.angle * CV_PI / 180.0f;

    float cos_t = cos(angle);
    float sin_t = sin(angle);

    // descriptor 窗口覆盖 4x4 个子区域
    float localSigma = kp.sigma / pow(2.0f, (float)kp.octave);        // 局部尺度
    float histWidth = 3.0f * localSigma;                              // 子块的尺度宽度
    // 在描述子坐标系枚举整数格点，半径覆盖 gridSize/2 个子块
    int radius = cvRound(histWidth * (gridSize / 2.0f) * sqrt(2.0f) + 1.0f);

    // 三维直方图 hist[4][4][8]
    vector<float> hist(gridSize * gridSize * numBins, 0.0f);

    // 在图像空间按单位像素采样
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            // 将图像空间偏移旋转到主方向坐标系（以子块宽度为单位）
            // ! 务必注意旋转矩阵
            float rotX = ( cos_t * dx - sin_t * dy) / histWidth;
            float rotY = ( sin_t * dx + cos_t * dy) / histWidth;

            // 转换为 4x4 网格局部坐标（原点在网格中心）
            float binX = rotX + gridSize / 2.0f - 0.5f;
            float binY = rotY + gridSize / 2.0f - 0.5f;

            if (binX < -1.0f || binX >= (float)gridSize ||
                binY < -1.0f || binY >= (float)gridSize) continue;

            // 图像空间采样坐标
            float sampleX = cx + dx;
            float sampleY = cy + dy;

            // 双线性插值取像素梯度
            int x0 = cvFloor(sampleX);
            int y0 = cvFloor(sampleY);
            int x1 = x0 + 1;
            int y1 = y0 + 1;

            if (x0 <= 0 || x1 >= img.cols - 1 || y0 <= 0 || y1 >= img.rows - 1) continue;

            float wx = sampleX - x0;
            float wy = sampleY - y0;

            // 对四邻域梯度做双线性插值
            auto grad = [&](int py, int px) -> pair<float,float> {
                float gx = img.at<float>(py, px + 1) - img.at<float>(py, px - 1);
                float gy = img.at<float>(py - 1, px) - img.at<float>(py + 1, px);
                return {gx, gy};
            };
            auto [gx00, gy00] = grad(y0, x0);
            auto [gx10, gy10] = grad(y1, x0);
            auto [gx01, gy01] = grad(y0, x1);
            auto [gx11, gy11] = grad(y1, x1);

            float gx = (1-wy)*((1-wx)*gx00 + wx*gx01) + wy*((1-wx)*gx10 + wx*gx11);
            float gy = (1-wy)*((1-wx)*gy00 + wx*gy01) + wy*((1-wx)*gy10 + wx*gy11);

            float magnitude = sqrt(gx * gx + gy * gy);
            float theta = atan2(gy, gx) * 180.0f / CV_PI;
            theta = normalizeAngle(theta);

            // 旋转到相对于主方向的角度
            float relTheta = theta - kp.angle;
            relTheta = normalizeAngle(relTheta);

            // 映射到方向 bin
            float binOri = relTheta * numBins / 360.0f;

            // 高斯加权（以描述子坐标系距离为准，sigma = gridSize/2 个子块）
            float weight = exp(-(rotX * rotX + rotY * rotY) /
                (2.0f * (gridSize / 2.0f) * (gridSize / 2.0f)));

            float vote = weight * magnitude;

            // -------- 三线性插值 --------
            x0 = cvFloor(binX);
            y0 = cvFloor(binY);
            int o0 = cvFloor(binOri);

            float dxBin = binX - x0;
            float dyBin = binY - y0;
            float doBin = binOri - o0;

            // 分配到 (x,y,s) 三个维度上的 8 个格子
            for (int ix = 0; ix <= 1; ++ix) {
                int xb = x0 + ix;
                if (xb < 0 || xb >= gridSize) continue;

                float wx = (ix == 0) ? (1.0f - dxBin) : dxBin;

                for (int iy = 0; iy <= 1; ++iy) {
                    int yb = y0 + iy;
                    if (yb < 0 || yb >= gridSize) continue;

                    float wy = (iy == 0) ? (1.0f - dyBin) : dyBin;

                    for (int io = 0; io <= 1; ++io) {
                        int ob = (o0 + io) % numBins;
                        float wo = (io == 0) ? (1.0f - doBin) : doBin;

                        float w = wx * wy * wo;

                        // 确定索引
                        int idx = (yb * gridSize + xb) * numBins + ob;
                        hist[idx] += w * vote;
                    }
                }
            }
        }
    }

    // 拷贝到输出描述子
    descriptor = hist;

    // L2 归一化
    float norm = 0.0f;
    for (float v : descriptor) norm += v * v;
    norm = sqrt(norm);
    if (norm < 1e-12f) return false;

    for (float& v : descriptor) v /= norm;

    // 截断
    for (float& v : descriptor) {
        if (v > clipValue) v = clipValue;
    }

    // 再归一化
    norm = 0.0f;
    for (float v : descriptor) norm += v * v;
    norm = sqrt(norm);
    if (norm < 1e-12f) return false;

    for (float& v : descriptor) v /= norm;

    return true;
}
vector<SIFTDescriptor> computeSIFTDescriptors(const vector<vector<Mat>>& gaussPyr,
                                              const vector<KeyPointInfo>& keyPoints) {
    // 批量生成特征描述子

    vector<SIFTDescriptor> descriptors;

    // 遍历每个特征点
    for (const auto& kp : keyPoints) {
        vector<float> desc;
        if (computeSIFTDescriptorOne(gaussPyr, kp, desc)) {
            SIFTDescriptor item;
            item.kp = kp;
            item.desc = desc;
            descriptors.push_back(item);
        }
    }

    return descriptors;
}

int main() {
    // 读取图像
    Mat imgGray1;
    Mat imgGray2;
    string file1 = "data/images/E3/feature_little1.jpg";
    string file2 = "data/images/E3/feature_little2.jpg";

    loadGrayFloat(file1, imgGray1);
    loadGrayFloat(file2, imgGray2);

    int rows = imgGray1.rows;
    int cols = imgGray1.cols;

    // 构建高斯金字塔
    GaussianPyramidParams params;
    // params.octaves = log(min(rows, cols)) - 3;
    params.octaves = 4;
    params.intervals = 3;
    params.sigma = 1.6;

    vector<vector<Mat>> gaussPyr1 = buildGaussianPyramid(imgGray1, params);
    vector<vector<Mat>> gaussPyr2 = buildGaussianPyramid(imgGray2, params);
    cout << "Gaussian pyramid built successfully." << endl;

    // 构建 DoG 金字塔
    vector<vector<Mat>> dogPyr1 = buildDoGPyramid(gaussPyr1);
    vector<vector<Mat>> dogPyr2 = buildDoGPyramid(gaussPyr2);
    cout << "DoG pyramid built successfully." << endl;

    // // 保存 Gauss 图像
    // saveGaussainPyramid(gaussPyr1);
    // saveGaussainPyramid(gaussPyr2);
    // // 保存 DoG 图像
    // saveDoGPyramid(dogPyr1);
    // saveDoGPyramid(dogPyr2);

    // 极值点检测
    float contrastThresh = 0.01f;
    vector<ExtremaPoint> extremaPoints1 = detectExtremaPoints(dogPyr1, contrastThresh);
    vector<ExtremaPoint> extremaPoints2 = detectExtremaPoints(dogPyr2, contrastThresh);
    cout << "Img1 Candidate extrema number: " << extremaPoints1.size() << endl;
    cout << "Img2 Candidate extrema number: " << extremaPoints2.size() << endl;

    // 关键点精定位与筛选
    float edgeThresh = 15.0f;
    vector<KeyPointInfo> keyPoints1 = localizeKeyPoints(dogPyr1, params, extremaPoints1, contrastThresh, edgeThresh);
    vector<KeyPointInfo> keyPoints2 = localizeKeyPoints(dogPyr2, params, extremaPoints2, contrastThresh, edgeThresh);
    cout << "Img1 Localized keypoints number: " << keyPoints1.size() << endl;
    cout << "Img2 Localized keypoints number: " << keyPoints2.size() << endl;

    // 主方向分配
    vector<KeyPointInfo> finalKeyPoints1 = assignOrientations(gaussPyr1, keyPoints1);
    vector<KeyPointInfo> finalKeyPoints2 = assignOrientations(gaussPyr2, keyPoints2);
    cout << "Img1 Final keypoints number(with orientation): " << finalKeyPoints1.size() << endl;
    cout << "Img2 Final keypoints number(with orientation): " << finalKeyPoints2.size() << endl;

    // 特征描述子
    vector<SIFTDescriptor> descriptors1 = computeSIFTDescriptors(gaussPyr1, finalKeyPoints1);
    vector<SIFTDescriptor> descriptors2 = computeSIFTDescriptors(gaussPyr2, finalKeyPoints2);
    cout << "Descriptor1 number: " << descriptors1.size() << endl;
    cout << "Descriptor2 number: " << descriptors2.size() << endl;

    // 在第 0 组基图上画出关键点
    drawKeyPoints(gaussPyr1[0][0], keyPoints1, 0);
    drawKeyPoints(gaussPyr2[0][0], keyPoints2, 0);

    // ========================= 特征匹配
    Mat descMat1 = descriptorsToMat(descriptors1);
    Mat descMat2 = descriptorsToMat(descriptors2);

    vector<DMatch> matches12 = bruteForceMatchRatioTest(descMat1, descMat2);
    cout << "matches12 size: " << matches12.size() << endl;

    // GMS 匹配过滤
    vector<KeyPoint> cvKeyPoints1 = convertToCvKeyPoints(finalKeyPoints1);
    vector<KeyPoint> cvKeyPoints2 = convertToCvKeyPoints(finalKeyPoints2);
    vector<DMatch> gms_matches = gmsFilter(
        imgGray1.size(),
        imgGray2.size(),
        cvKeyPoints1,
        cvKeyPoints2,
        matches12,
        GMS_GRID_ROWS,
        GMS_GRID_COLS,
        GMS_SUPPORT_THR,
        GMS_RATIO_THR
    );
    cout << "gms_matches size: " << gms_matches.size() << endl;

    // 筛选前 k 个匹配点
    // sort(gms_matches.begin(), gms_matches.end(), cmpMatch);
    // vector<DMatch> goodMatches;
    // int numToDraw = min((int)gms_matches.size(), DRAW_MAX_MATCHES);
    // for (int i = 0; i < numToDraw; i++) {
    //     goodMatches.push_back(gms_matches[i]);
    // }

    // 绘制特征匹配图
    Mat img_match;
    Mat vis1, vis2;
    imgGray1.convertTo(vis1, CV_8U, 255.0);
    imgGray2.convertTo(vis2, CV_8U, 255.0);
    drawMatches(vis1, cvKeyPoints1, vis2, cvKeyPoints2, gms_matches, img_match);
    imshow("GMS Matches", img_match);
    waitKey(0);

    cout << "Extrema detection finished." << endl;
}