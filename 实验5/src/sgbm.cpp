#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <cfloat>
#include <cstdint>

using namespace std;
using namespace cv;

// --------------------- 工具函数 ------------------------
void loadGray(string path, Mat& img) {
    // 读取灰度图
    img = imread(path, IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "ImageRead Failure!" << endl;
        return;
    }
}
inline int volIdx(int x, int y, int d, int cols, int maxDisp) {
    // 快速访问像素 (x,y) 在视差 d 下的代价
    return (y * cols + x) * maxDisp + d;
}
void disparityToVis(const Mat& dispRaw, Mat& dispVis, int maxDisp) {
    // 16 位视差图转换为 8 位可视化图

    dispVis = Mat::zeros(dispRaw.size(), CV_8UC1);

    for (int y = 0; y < dispRaw.rows; ++y) {
        for (int x = 0; x < dispRaw.cols; ++x) {
            uint16_t d = dispRaw.at<uint16_t>(y, x);
            dispVis.at<uchar>(y, x) = static_cast<uchar>(d * 255 / (maxDisp - 1));
        }
    }
}
void disparityFloatToVis(const Mat& dispFloat, Mat& dispVis, int maxDisp) {
    // 32 位视差图转换为 8 位可视化图

    dispVis = Mat::zeros(dispFloat.size(), CV_8UC1);

    for (int y = 0; y < dispFloat.rows; ++y) {
        for (int x = 0; x < dispFloat.cols; ++x) {
            float d = dispFloat.at<float>(y, x);
            if (d < 0.0f) d = 0.0f;
            if (d > maxDisp - 1) d = (float)(maxDisp - 1);

            dispVis.at<uchar>(y, x) = static_cast<uchar>(d * 255.0f / (maxDisp - 1));
        }
    }
}
vector<Point> getPathStartPoints(int rows, int cols, int dx, int dy) {
    // 获取方向路径起点
    
    vector<Point> startPoints;

    if (dx == 1 && dy == 0) { // 左 -> 右
        for (int y = 0; y < rows; ++y) startPoints.emplace_back(0, y);
    }
    else if (dx == -1 && dy == 0) { // 右 -> 左
        for (int y = 0; y < rows; ++y) startPoints.emplace_back(cols - 1, y);
    }
    else if (dx == 0 && dy == 1) { // 上 -> 下
        for (int x = 0; x < cols; ++x) startPoints.emplace_back(x, 0);
    }
    else if (dx == 0 && dy == -1) { // 下 -> 上
        for (int x = 0; x < cols; ++x) startPoints.emplace_back(x, rows - 1);
    }
    else if (dx == 1 && dy == 1) { // 左上 -> 右下
        for (int x = 0; x < cols; ++x) startPoints.emplace_back(x, 0);
        for (int y = 1; y < rows; ++y) startPoints.emplace_back(0, y);
    }
    else if (dx == -1 && dy == -1) { // 右下 -> 左上
        for (int x = 0; x < cols; ++x) startPoints.emplace_back(x, rows - 1);
        for (int y = rows - 2; y >= 0; --y) startPoints.emplace_back(cols - 1, y);
    }
    else if (dx == 1 && dy == -1) { // 左下 -> 右上
        for (int x = 0; x < cols; ++x) startPoints.emplace_back(x, rows - 1);
        for (int y = rows - 2; y >= 0; --y) startPoints.emplace_back(0, y);
    }
    else if (dx == -1 && dy == 1) { // 右上 -> 左下
        for (int x = 0; x < cols; ++x) startPoints.emplace_back(x, 0);
        for (int y = 1; y < rows; ++y) startPoints.emplace_back(cols - 1, y);
    }
    else {
        cout << "Unsupported direction." << endl;
    }

    return startPoints;
}
void disparity16SToVis(const Mat& disp16S, Mat& dispVis, int minDisp, int numDisp) {
    dispVis = Mat::zeros(disp16S.size(), CV_8UC1);

    for (int y = 0; y < disp16S.rows; ++y) {
        for (int x = 0; x < disp16S.cols; ++x) {
            short v = disp16S.at<short>(y, x);   // OpenCV StereoSGBM 输出 CV_16S
            float d = static_cast<float>(v) / 16.0f;   // 去掉 4 位小数缩放

            if (d <= minDisp) {
                dispVis.at<uchar>(y, x) = 0;
            } else {
                float normVal = (d - minDisp) * 255.0f / numDisp;
                normVal = std::max(0.0f, std::min(255.0f, normVal));
                dispVis.at<uchar>(y, x) = static_cast<uchar>(normVal);
            }
        }
    }
}
void computeOpenCVSGBM(const Mat& imgL, const Mat& imgR,
                       Mat& disp16S, Mat& dispVis,
                       int minDisp, int numDisp) {
    // OpenCV SGBM
    int blockSize = 3;

    
    int P1 = 8 * imgL.channels() * blockSize * blockSize;
    int P2 = 32 * imgL.channels() * blockSize * blockSize;

    Ptr<StereoSGBM> sgbm = StereoSGBM::create(
        minDisp,                    // minDisparity
        numDisp,                    // numDisparities，必须是 16 的倍数
        blockSize,                  // blockSize
        P1,                         // P1
        P2,                         // P2
        1,                          // disp12MaxDiff
        31,                         // preFilterCap
        10,                         // uniquenessRatio
        100,                        // speckleWindowSize
        2,                          // speckleRange
        StereoSGBM::MODE_HH         // 更接近“全 SGM”一点；也可改成 MODE_SGBM_3WAY 更快
    );

    sgbm->compute(imgL, imgR, disp16S);
    disparity16SToVis(disp16S, dispVis, minDisp, numDisp);
}
// --------------------- 工具函数 ------------------------

void sobelX_compute(const Mat& img, Mat& gradX) {
    // sobel 算子

    gradX = Mat::zeros(img.rows, img.cols, CV_16SC1);

    int kernel[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    for (int y = 1; y < img.rows - 1; ++y) {
        for (int x = 1; x < img.cols - 1; ++x) {
            int sumX = 0;

            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int pixel = static_cast<int>(img.at<uchar>(y + dy, x + dx));
                    sumX += kernel[dy + 1][dx + 1] * pixel;
                }
            }

            gradX.at<short>(y, x) = static_cast<short>(sumX);
        }
    }
}

inline int btPixelCost(int vL, int vLm, int vLp,
                           int vR, int vRm, int vRp) {
    // BT 代价体

    // 左值到右区间
    int r1 = (vRm + vR) / 2;
    int r2 = vR;
    int r3 = (vR + vRp) / 2;
    int rMin = std::min(r1, std::min(r2, r3));
    int rMax = std::max(r1, std::max(r2, r3));

    int costLtoR = 0;
    if (vL < rMin) costLtoR = rMin - vL;
    else if (vL > rMax) costLtoR = vL - rMax;

    // 右值到左区间
    int l1 = (vLm + vL) / 2;
    int l2 = vL;
    int l3 = (vL + vLp) / 2;
    int lMin = std::min(l1, std::min(l2, l3));
    int lMax = std::max(l1, std::max(l2, l3));

    int costRtoL = 0;
    if (vR < lMin) costRtoL = lMin - vR;
    else if (vR > lMax) costRtoL = vR - lMax;

    // 取较小者
    return std::min(costLtoR, costRtoL);
}
void computeBTCostVolumeLeftGray(const Mat& imgL, const Mat& imgR,
                                 vector<uint8_t>& costVolume, int maxDisp) {
    // 左灰度图 BT 代价

    int rows = imgL.rows;
    int cols = imgL.cols;
    costVolume.assign(rows * cols * maxDisp, 0);

    const uint8_t INVALID_COST = 255;

    for (int y = 0; y < rows; ++y) {
        for (int x = 1; x < cols - 1; ++x) {
            int vL  = imgL.at<uchar>(y, x);
            int vLm = imgL.at<uchar>(y, x - 1);
            int vLp = imgL.at<uchar>(y, x + 1);

            for (int d = 0; d < maxDisp; ++d) {
                int idx = volIdx(x, y, d, cols, maxDisp);
                int xr = x - d;

                if (xr <= 0 || xr >= cols - 1) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                int vR  = imgR.at<uchar>(y, xr);
                int vRm = imgR.at<uchar>(y, xr - 1);
                int vRp = imgR.at<uchar>(y, xr + 1);

                costVolume[idx] = static_cast<uint8_t>(btPixelCost(vL, vLm, vLp, vR, vRm, vRp));
            }
        }
    }
}
void computeBTCostVolumeLeftGrad(const Mat& gradL, const Mat& gradR,
                                 vector<uint8_t>& costVolume, int maxDisp) {
    // 左梯度图 BT 代价

    int rows = gradL.rows;
    int cols = gradL.cols;
    costVolume.assign(rows * cols * maxDisp, 0);

    const uint8_t INVALID_COST = 255;

    for (int y = 0; y < rows; ++y) {
        for (int x = 1; x < cols - 1; ++x) {
            int vL  = gradL.at<short>(y, x);
            int vLm = gradL.at<short>(y, x - 1);
            int vLp = gradL.at<short>(y, x + 1);

            for (int d = 0; d < maxDisp; ++d) {
                int idx = volIdx(x, y, d, cols, maxDisp);
                int xr = x - d;

                if (xr <= 0 || xr >= cols - 1) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                int vR  = gradR.at<short>(y, xr);
                int vRm = gradR.at<short>(y, xr - 1);
                int vRp = gradR.at<short>(y, xr + 1);

                int c = (int)btPixelCost(vL, vLm, vLp, vR, vRm, vRp);
                if (c > 255) c = 255;
                costVolume[idx] = static_cast<uint8_t>(c);
            }
        }
    }
}
void computeBTCostVolumeRightGray(const Mat& imgL, const Mat& imgR,
                                  vector<uint8_t>& costVolume, int maxDisp) {
    // 右灰度图 BT 代价

    int rows = imgR.rows;
    int cols = imgR.cols;
    costVolume.assign(rows * cols * maxDisp, 0);

    const uint8_t INVALID_COST = 255;

    for (int y = 0; y < rows; ++y) {
        for (int x = 1; x < cols - 1; ++x) {
            int vR  = imgR.at<uchar>(y, x);
            int vRm = imgR.at<uchar>(y, x - 1);
            int vRp = imgR.at<uchar>(y, x + 1);

            for (int d = 0; d < maxDisp; ++d) {
                int idx = volIdx(x, y, d, cols, maxDisp);
                int xl = x + d;

                if (xl <= 0 || xl >= cols - 1) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                int vL  = imgL.at<uchar>(y, xl);
                int vLm = imgL.at<uchar>(y, xl - 1);
                int vLp = imgL.at<uchar>(y, xl + 1);

                costVolume[idx] = static_cast<uint8_t>(btPixelCost(vL, vLm, vLp, vR, vRm, vRp));
            }
        }
    }
}
void computeBTCostVolumeRightGrad(const Mat& gradL, const Mat& gradR,
                                  vector<uint8_t>& costVolume, int maxDisp) {
    // 右梯度图代价

    int rows = gradR.rows;
    int cols = gradR.cols;
    costVolume.assign(rows * cols * maxDisp, 0);

    const uint8_t INVALID_COST = 255;

    for (int y = 0; y < rows; ++y) {
        for (int x = 1; x < cols - 1; ++x) {
            int vR  = gradR.at<short>(y, x);
            int vRm = gradR.at<short>(y, x - 1);
            int vRp = gradR.at<short>(y, x + 1);

            for (int d = 0; d < maxDisp; ++d) {
                int idx = volIdx(x, y, d, cols, maxDisp);
                int xl = x + d;

                if (xl <= 0 || xl >= cols - 1) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                int vL  = gradL.at<short>(y, xl);
                int vLm = gradL.at<short>(y, xl - 1);
                int vLp = gradL.at<short>(y, xl + 1);

                int c = (int)btPixelCost(vL, vLm, vLp, vR, vRm, vRp);
                if (c > 255) c = 255;
                costVolume[idx] = static_cast<uint8_t>(c);
            }
        }
    }
}
void combineCostVolumes(const vector<uint8_t>& costGray,
                        const vector<uint8_t>& costGrad,
                        vector<uint32_t>& costCombined,
                        int rows, int cols, int maxDisp,
                        int tauGray, int tauGrad, int lambdaGrad) {
    // 代价融合

    int total = rows * cols * maxDisp;
    costCombined.assign(total, 0);

    for (int i = 0; i < total; ++i) {
        int cg = std::min((int)costGray[i], tauGray);
        int cx = std::min((int)costGrad[i], tauGrad);
        costCombined[i] = static_cast<uint32_t>(cg + lambdaGrad * cx);
    }
}
void boxFilterCostVolume(const vector<uint32_t>& costIn,
                         vector<uint32_t>& costOut,
                         int rows, int cols, int maxDisp,
                         int blockRadius) {
    costOut.assign(rows * cols * maxDisp, 0);

    for (int d = 0; d < maxDisp; ++d) {
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                uint32_t sum = 0;

                for (int dy = -blockRadius; dy <= blockRadius; ++dy) {
                    int yy = y + dy;
                    if (yy < 0 || yy >= rows) continue;

                    for (int dx = -blockRadius; dx <= blockRadius; ++dx) {
                        int xx = x + dx;
                        if (xx < 0 || xx >= cols) continue;

                        sum += costIn[volIdx(xx, yy, d, cols, maxDisp)];
                    }
                }

                costOut[volIdx(x, y, d, cols, maxDisp)] = sum;
            }
        }
    }
}

void aggregateOnePath(const vector<uint32_t>& costVolume,
                      const Mat& refImg,
                      vector<uint32_t>& pathVolume,
                      int rows, int cols, int maxDisp,
                      int dx, int dy,
                      int P1, int P2_small, int P2_large,
                      int intensityThreshold) {
    // 单路径代价聚合

    // 一次性计算所有像素对各候选视差在当前方向路径上的路径代价
    pathVolume.assign(rows * cols * maxDisp, 0);

    // 方向路径起点（一次性考虑所有平行路径）
    vector<Point> startPoints = getPathStartPoints(rows, cols, dx, dy);
    if (startPoints.empty()) {
        cout << "Unsupported direction." << endl;
        return;
    }

    vector<uint32_t> prev(maxDisp, 0), curr(maxDisp, 0);

    // 遍历每条平行路径
    for (const auto& sp : startPoints) {
        // 起点
        int x = sp.x;
        int y = sp.y;

        // 路径起点代价 Lr(p,d) = C(p,d)
        for (int d = 0; d < maxDisp; ++d) {
            int idx = volIdx(x, y, d, cols, maxDisp);
            pathVolume[idx] = costVolume[idx];
            prev[d] = pathVolume[idx];
        }

        // 下一个位置
        x += dx;
        y += dy;

        while (x >= 0 && x < cols && y >= 0 && y < rows) {
            int prevX = x - dx;
            int prevY = y - dy;

            // 方向路径上前后灰度差
            int diffI = std::abs(
                (int)refImg.at<uchar>(y, x) - (int)refImg.at<uchar>(prevY, prevX)
            );
            // 自适应 P2 惩罚
            int currP2 = (diffI < intensityThreshold) ? P2_large : P2_small;

            // 方向路径上前一个像素在任意视差下的最小代价
            uint32_t prevMin = prev[0];
            for (int d = 1; d < maxDisp; ++d) {
                prevMin = min(prevMin, prev[d]);
            }

            // 计算该像素在所有候选视差下的最小路径代价
            for (int d = 0; d < maxDisp; ++d) {
                uint32_t l1 = prev[d];
                uint32_t l2 = (d > 0) ? (prev[d - 1] + P1) : UINT32_MAX;
                uint32_t l3 = (d < maxDisp - 1) ? (prev[d + 1] + P1) : UINT32_MAX;
                uint32_t l4 = prevMin + currP2;

                uint32_t bestPrev = min(min(l1, l2), min(l3, l4));

                int idx = volIdx(x, y, d, cols, maxDisp);
                curr[d] = costVolume[idx] + bestPrev - prevMin;
                pathVolume[idx] = curr[d];
            }

            prev.swap(curr);
            x += dx;
            y += dy;
        }
    }
}

void aggregateCost8Path(const vector<uint32_t>& costVolume,
                        const Mat& refImg,
                        vector<uint32_t>& aggrVolume,
                        int rows, int cols, int maxDisp,
                        int P1, int P2_small, int P2_large,
                        int intensityThreshold) {
    // 8 路视差聚合

    aggrVolume.assign(rows * cols * maxDisp, 0);

    vector<uint32_t> pathVolume;

    vector<Point> directions = {
        Point(1, 0),    // 左->右
        Point(-1, 0),   // 右->左
        Point(0, 1),    // 上->下
        Point(0, -1),   // 下->上
        Point(1, 1),    // 左上->右下
        Point(-1, -1),  // 右下->左上
        Point(1, -1),   // 左下->右上
        Point(-1, 1)    // 右上->左下
    };

    for (const auto& dir : directions) {
        aggregateOnePath(costVolume, refImg, pathVolume,
                         rows, cols, maxDisp,
                         dir.x, dir.y,
                         P1, P2_small, P2_large,
                         intensityThreshold);

        for (size_t i = 0; i < aggrVolume.size(); ++i) {
            aggrVolume[i] += pathVolume[i];
        }
    }
}

void computeDisparityWTAIntLeft(const vector<uint32_t>& aggrVolume,
                                Mat& dispRaw,
                                int rows, int cols, int maxDisp,
                                uint32_t uniquenessThresh) {
    // 左视差计算

    dispRaw = Mat::zeros(rows, cols, CV_16UC1);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            int dMax = std::min(maxDisp - 1, x);

            int bestDisp = 0;
            uint32_t bestCost = aggrVolume[volIdx(x, y, 0, cols, maxDisp)];
            uint32_t secondBestCost = UINT32_MAX;

            // WTA
            for (int d = 1; d <= dMax; ++d) {
                uint32_t cost = aggrVolume[volIdx(x, y, d, cols, maxDisp)];

                if (cost < bestCost) {
                    secondBestCost = bestCost;
                    bestCost = cost;
                    bestDisp = d;
                } else if (cost < secondBestCost) {
                    secondBestCost = cost;
                }
            }

            // Uniqueness Check
            if (secondBestCost == UINT32_MAX ||
                secondBestCost - bestCost <= uniquenessThresh) {
                dispRaw.at<uint16_t>(y, x) = 0;
            } else {
                dispRaw.at<uint16_t>(y, x) = static_cast<uint16_t>(bestDisp);
            }
        }
    }
}
void computeDisparityWTAIntRight(const vector<uint32_t>& aggrVolume,
                                 Mat& dispRaw,
                                 int rows, int cols, int maxDisp,
                                 uint32_t uniquenessThresh) {
    // 右视差计算

    dispRaw = Mat::zeros(rows, cols, CV_16UC1);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            int dMax = std::min(maxDisp - 1, cols - 1 - x);

            int bestDisp = 0;
            uint32_t bestCost = aggrVolume[volIdx(x, y, 0, cols, maxDisp)];
            uint32_t secondBestCost = UINT32_MAX;

            for (int d = 1; d <= dMax; ++d) {
                uint32_t cost = aggrVolume[volIdx(x, y, d, cols, maxDisp)];

                if (cost < bestCost) {
                    secondBestCost = bestCost;
                    bestCost = cost;
                    bestDisp = d;
                } else if (cost < secondBestCost) {
                    secondBestCost = cost;
                }
            }

            if (secondBestCost == UINT32_MAX ||
                secondBestCost - bestCost <= uniquenessThresh) {
                dispRaw.at<uint16_t>(y, x) = 0;
            } else {
                dispRaw.at<uint16_t>(y, x) = static_cast<uint16_t>(bestDisp);
            }
        }
    }
}

void leftRightConsistencyCheck(const Mat& dispL,
                               const Mat& dispR,
                               Mat& dispChecked,
                               int thresh = 1) {
    // 左右一致性检查

    int rows = dispL.rows;
    int cols = dispL.cols;

    dispChecked = Mat::zeros(rows, cols, CV_16UC1);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            uint16_t d = dispL.at<uint16_t>(y, x);

            int xr = x - static_cast<int>(d);
            if (xr < 0 || xr >= cols) {
                dispChecked.at<uint16_t>(y, x) = 0;
                continue;
            }

            uint16_t dr = dispR.at<uint16_t>(y, xr);

            // 同一位置左右视差的差异过大则标记为无效
            if (std::abs((int)d - (int)dr) <= thresh) {
                dispChecked.at<uint16_t>(y, x) = d;
            } else {
                dispChecked.at<uint16_t>(y, x) = 0; // 标记为无效
            }
        }
    }
}

void fillInvalidDisparity(const Mat& dispIn, Mat& dispOut) {
    // 空洞填补

    int rows = dispIn.rows;
    int cols = dispIn.cols;

    dispOut = dispIn.clone();

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            uint16_t d = dispIn.at<uint16_t>(y, x);
            // 跳过有效点
            if (d != 0) continue; 

            // 左最近有效视差
            int leftX = x - 1;
            while (leftX >= 0 && dispIn.at<uint16_t>(y, leftX) == 0) {
                leftX--;
            }

            // 右最近有效视差
            int rightX = x + 1;
            while (rightX < cols && dispIn.at<uint16_t>(y, rightX) == 0) {
                rightX++;
            }

            bool hasLeft = (leftX >= 0);
            bool hasRight = (rightX < cols);

            if (hasLeft && hasRight) {
                // 如果左右均存在最近有效视差则取较小值
                uint16_t dl = dispIn.at<uint16_t>(y, leftX);
                uint16_t dr = dispIn.at<uint16_t>(y, rightX);
                dispOut.at<uint16_t>(y, x) = std::min(dl, dr);
            }
            else if (hasLeft) {
                dispOut.at<uint16_t>(y, x) = dispIn.at<uint16_t>(y, leftX);
            }
            else if (hasRight) {
                dispOut.at<uint16_t>(y, x) = dispIn.at<uint16_t>(y, rightX);
            }
            else {
                dispOut.at<uint16_t>(y, x) = 0;
            }
        }
    }
}

void removeSmallConnectedComponents(const Mat& dispIn, Mat& dispOut,
                                    int maxSpeckleSize = 100,
                                    int diffThreshold = 2) {
    // 小连通域去噪

    int rows = dispIn.rows;
    int cols = dispIn.cols;

    dispOut = dispIn.clone();

    Mat visited = Mat::zeros(rows, cols, CV_8UC1);

    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            if (visited.at<uchar>(y, x)) continue;

            uint16_t seedDisp = dispOut.at<uint16_t>(y, x);
            if (seedDisp == 0) {
                visited.at<uchar>(y, x) = 1;
                continue;
            }

            vector<Point> component;
            queue<Point> q;

            // BFS
            q.push(Point(x, y));
            visited.at<uchar>(y, x) = 1;

            while (!q.empty()) {
                Point p = q.front();
                q.pop();
                component.push_back(p);

                uint16_t curDisp = dispOut.at<uint16_t>(p.y, p.x);

                for (int k = 0; k < 4; ++k) {
                    int nx = p.x + dx[k];
                    int ny = p.y + dy[k];

                    if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) continue;
                    if (visited.at<uchar>(ny, nx)) continue;

                    uint16_t nextDisp = dispOut.at<uint16_t>(ny, nx);

                    if (nextDisp == 0) {
                        visited.at<uchar>(ny, nx) = 1;
                        continue;
                    }

                    // 像素值相近且空间相连则认为连通
                    if (std::abs((int)nextDisp - (int)curDisp) <= diffThreshold) {
                        visited.at<uchar>(ny, nx) = 1;
                        q.push(Point(nx, ny));
                    }
                }
            }

            // 对小连通域进行去噪（设置为无效）
            if ((int)component.size() < maxSpeckleSize) {
                for (const auto& p : component) {
                    dispOut.at<uint16_t>(p.y, p.x) = 0;
                }
            }
        }
    }
}

void subpixelRefine(const vector<uint32_t>& aggrVolume,
                        const Mat& dispRaw,
                        Mat& dispSubpix,
                        int rows, int cols, int maxDisp) {
    // 亚像素插值

    dispSubpix = Mat::zeros(rows, cols, CV_32FC1);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            int d = static_cast<int>(dispRaw.at<uint16_t>(y, x));

            if (d <= 0 || d >= maxDisp - 1) {
                dispSubpix.at<float>(y, x) = static_cast<float>(d);
                continue;
            }

            uint32_t c1 = aggrVolume[volIdx(x, y, d - 1, cols, maxDisp)];
            uint32_t c2 = aggrVolume[volIdx(x, y, d,     cols, maxDisp)];
            uint32_t c3 = aggrVolume[volIdx(x, y, d + 1, cols, maxDisp)];

            float denom = 2.0f * ((float)c1 - 2.0f * (float)c2 + (float)c3);

            if (std::fabs(denom) < 1e-5f) {
                dispSubpix.at<float>(y, x) = static_cast<float>(d);
                continue;
            }

            float delta = ((float)c1 - (float)c3) / denom;

            // 防止异常大偏移
            if (delta < -1.0f) delta = -1.0f;
            if (delta >  1.0f) delta =  1.0f;

            dispSubpix.at<float>(y, x) = static_cast<float>(d) + delta;
        }
    }
}


int main() {
    // 读取图像
    Mat imgGray1;
    Mat imgGray2;
    string file1 = "data/images/E5/cones/im2.png";
    string file2 = "data/images/E5/cones/im6.png";
    loadGray(file1, imgGray1);
    loadGray(file2, imgGray2);

    if (imgGray1.empty() || imgGray2.empty()) {
        return -1;
    }

    // 梯度图
    Mat gradX1, gradX2;
    sobelX_compute(imgGray1, gradX1);
    sobelX_compute(imgGray2, gradX2);

    int maxDisp = 64;

    // 灰度 BT cost
    vector<uint8_t> costGrayL;
    computeBTCostVolumeLeftGray(imgGray1, imgGray2, costGrayL, maxDisp);

    // 梯度 BT cost
    vector<uint8_t> costGradL;
    computeBTCostVolumeLeftGrad(gradX1, gradX2, costGradL, maxDisp);

    // 融合
    vector<uint32_t> costCombinedL;
    int tauGray = 15;
    int tauGrad = 8;
    int lambdaGrad = 1;
    combineCostVolumes(costGrayL, costGradL, costCombinedL,
                       imgGray1.rows, imgGray1.cols, maxDisp,
                       tauGray, tauGrad, lambdaGrad);

    // block cost
    vector<uint32_t> costBlockL;
    int blockRadius = 1;   // 3x3
    boxFilterCostVolume(costCombinedL, costBlockL,
                        imgGray1.rows, imgGray1.cols, maxDisp,
                        blockRadius);

    // SGM 代价聚合 --------------------------
    vector<uint32_t> aggrVolume;
    int P1 = 10;
    int P2_small = 40;
    int P2_large = 150;
    int intensityThreshold = 10;

    aggregateCost8Path(costBlockL, imgGray1, aggrVolume,
                    imgGray1.rows, imgGray1.cols, maxDisp,
                    P1, P2_small, P2_large, intensityThreshold);

    // 视差计算 --------------------------
    uint32_t uniquenessThresh = 20;
    Mat dispRaw, dispVis;
    computeDisparityWTAIntLeft(aggrVolume, dispRaw,
                            imgGray1.rows, imgGray1.cols, maxDisp,
                            uniquenessThresh);
    disparityToVis(dispRaw, dispVis, maxDisp);

    // 视差优化 --------------------------

    // 左视差
    Mat dispRawL = dispRaw;
    Mat dispVisL = dispVis;

    // 右视差
    vector<uint8_t> costGrayR;
    computeBTCostVolumeRightGray(imgGray1, imgGray2, costGrayR, maxDisp);

    vector<uint8_t> costGradR;
    computeBTCostVolumeRightGrad(gradX1, gradX2, costGradR, maxDisp);

    vector<uint32_t> costCombinedR;
    combineCostVolumes(costGrayR, costGradR, costCombinedR,
                       imgGray1.rows, imgGray1.cols, maxDisp,
                       tauGray, tauGrad, lambdaGrad);

    vector<uint32_t> costBlockR;
    boxFilterCostVolume(costCombinedR, costBlockR,
                        imgGray1.rows, imgGray1.cols, maxDisp,
                        blockRadius);

    vector<uint32_t> aggrVolumeR;
    aggregateCost8Path(costBlockR, imgGray2, aggrVolumeR,
                    imgGray1.rows, imgGray1.cols, maxDisp,
                    P1, P2_small, P2_large, intensityThreshold);
                    
    Mat dispRawR, dispVisR;
    computeDisparityWTAIntRight(aggrVolumeR, dispRawR,
                                imgGray1.rows, imgGray1.cols, maxDisp,
                                uniquenessThresh);
    disparityToVis(dispRawR, dispVisR, maxDisp);

    // 左右一致性检查
    Mat dispChecked, dispCheckedVis;
    leftRightConsistencyCheck(dispRawL, dispRawR, dispChecked, 1);
    disparityToVis(dispChecked, dispCheckedVis, maxDisp);

    // 空洞填补
    Mat dispFilled, dispFilledVis;
    fillInvalidDisparity(dispChecked, dispFilled);
    disparityToVis(dispFilled, dispFilledVis, maxDisp);

    // 小连通域去噪
    Mat dispDenoised, dispDenoisedVis;
    removeSmallConnectedComponents(dispFilled, dispDenoised, 100, 2);
    disparityToVis(dispDenoised, dispDenoisedVis, maxDisp);

    // 亚像素插值
    Mat dispSubpixL, dispSubpixVisL;
    Mat dispSubpixR, dispSubpixVisR;
    subpixelRefine(aggrVolume, dispRawL, dispSubpixL,
                   imgGray1.rows, imgGray1.cols, maxDisp);
    subpixelRefine(aggrVolumeR, dispRawR, dispSubpixR,
                   imgGray1.rows, imgGray1.cols, maxDisp);

    // OpenCV StereoSGBM 对比 --------------------------
    Mat dispOpenCV16S, dispOpenCVVis;

    int minDisp = 0;
    int numDisp = 64;  

    computeOpenCVSGBM(imgGray1, imgGray2,
                      dispOpenCV16S, dispOpenCVVis,
                      minDisp, numDisp);

    imshow("Origin", imgGray1);
    imshow("Left Disp", dispVisL);
    imshow("Right Disp", dispVisR);
    imshow("Checked Disp", dispCheckedVis);
    imshow("Connected Component Denoise", dispDenoisedVis);
    imshow("OpenCV StereoSGBM", dispOpenCVVis);
    waitKey(0);

    return 0;
}