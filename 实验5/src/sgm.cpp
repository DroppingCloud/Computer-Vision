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
// --------------------- 工具函数 ------------------------


// 计算单个像素的 Census 描述子(24-bit)
uint32_t computeCensusOne(const Mat& img, int x, int y) {
    uint32_t census = 0;
    uchar center = img.at<uchar>(y, x);

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue; // 跳过中心像素

            census <<= 1; // 给新bit腾位置

            uchar neighbor = img.at<uchar>(y + dy, x + dx);
            if (neighbor < center) {
                census |= 1;
            }
        }
    }

    return census;
}

// 计算整张图的 Census 图
void computeCensusImage(const Mat& img, Mat& censusImg) {
    // 每个像素用 uint32_t 存一个 24-bit Census 描述子
    censusImg = Mat::zeros(img.size(), CV_32SC1);

    int rows = img.rows;
    int cols = img.cols;

    // 跳过边缘
    for (int y = 2; y < rows - 2; ++y) {
        for (int x = 2; x < cols - 2; ++x) {
            censusImg.at<int32_t>(y, x) = static_cast<int32_t>(computeCensusOne(img, x, y));
        }
    }
}

// 统计 32 位整数中 1 的个数
int popcount32(uint32_t x) {
    int cnt = 0;
    while (x) {
        x &= (x - 1); // 每次消掉最低位的1
        cnt++;
    }
    return cnt;
}

void computeCensusCostVolume(const Mat& censusL, const Mat& censusR,
                             vector<uint8_t>& costVolume, int maxDisp) {
    // 构造 Census 匹配代价体（Hamming distance）

    int rows = censusL.rows;
    int cols = censusL.cols;

    costVolume.assign(rows * cols * maxDisp, 0);

    const uint8_t INVALID_COST = 24; 

    // 遍历每个像素
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            // 左 census 描述子
            uint32_t leftDesc = static_cast<uint32_t>(censusL.at<int32_t>(y, x));

            // 遍历候选视差
            for (int d = 0; d < maxDisp; ++d) {
                int idx = (y * cols + x) * maxDisp + d;
 
                // 右视图匹配像素
                int xr = x - d;
                if (xr < 0) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                // 右描述子
                uint32_t rightDesc = static_cast<uint32_t>(censusR.at<int32_t>(y, xr));

                // 靠近边界 Census 描述子无效
                if (x < 2 || x >= cols - 2 || y < 2 || y >= rows - 2 ||
                    xr < 2 || xr >= cols - 2 || y < 2 || y >= rows - 2) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                // 异或计算
                uint32_t diff = leftDesc ^ rightDesc;
                // 统计异或结果的 1 个数（Hamming distance）
                costVolume[idx] = static_cast<uint8_t>(popcount32(diff));
            }
        }
    }
}
void computeCensusCostVolumeRight(const Mat& censusL, const Mat& censusR,
                                  vector<uint8_t>& costVolume, int maxDisp) {
    // 右视差 Census 代价体

    int rows = censusR.rows;
    int cols = censusR.cols;

    costVolume.assign(rows * cols * maxDisp, 0);

    const uint8_t INVALID_COST = 24;

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            uint32_t rightDesc = static_cast<uint32_t>(censusR.at<int32_t>(y, x));

            for (int d = 0; d < maxDisp; ++d) {
                int idx = volIdx(x, y, d, cols, maxDisp);

                int xl = x + d;
                if (xl >= cols) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                uint32_t leftDesc = static_cast<uint32_t>(censusL.at<int32_t>(y, xl));

                if (x < 2 || x >= cols - 2 || y < 2 || y >= rows - 2 ||
                    xl < 2 || xl >= cols - 2) {
                    costVolume[idx] = INVALID_COST;
                    continue;
                }

                uint32_t diff = rightDesc ^ leftDesc;
                costVolume[idx] = static_cast<uint8_t>(popcount32(diff));
            }
        }
    }
}

void aggregateOnePath(const vector<uint8_t>& costVolume,
                      vector<uint16_t>& pathVolume,
                      int rows, int cols, int maxDisp,
                      int dx, int dy, int P1, int P2) {
    // 单路径代价聚合

    // 一次性计算所有像素对各候选视差在当前方向路径上的路径代价
    pathVolume.assign(rows * cols * maxDisp, 0);

    // 方向路径起点（一次性考虑所有平行路径）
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
    else {
        cout << "Unsupported direction." << endl;
        return;
    }

    vector<uint16_t> prev(maxDisp, 0), curr(maxDisp, 0);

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
            // 方向路径上前一个像素在任意视差下的最小代价
            uint16_t prevMin = prev[0];
            for (int d = 1; d < maxDisp; ++d) {
                prevMin = min(prevMin, prev[d]);
            }

            // 计算该像素在所有候选视差下的最小路径代价
            for (int d = 0; d < maxDisp; ++d) {
                uint16_t l1 = prev[d];
                uint16_t l2 = (d > 0) ? static_cast<uint16_t>(prev[d - 1] + P1) : UINT16_MAX;
                uint16_t l3 = (d < maxDisp - 1) ? static_cast<uint16_t>(prev[d + 1] + P1) : UINT16_MAX;
                uint16_t l4 = static_cast<uint16_t>(prevMin + P2);

                uint16_t bestPrev = min(min(l1, l2), min(l3, l4));

                int idx = volIdx(x, y, d, cols, maxDisp);
                curr[d] = static_cast<uint16_t>(costVolume[idx] + bestPrev - prevMin);
                pathVolume[idx] = curr[d];
            }

            prev.swap(curr);
            x += dx;
            y += dy;
        }
    }
}

void aggregateCost4Path(const vector<uint8_t>& costVolume,
                        vector<uint16_t>& aggrVolume,
                        int rows, int cols, int maxDisp,
                        int P1, int P2) {
    // 各像素对各候选视差的代价聚合结果

    aggrVolume.assign(rows * cols * maxDisp, 0);

    vector<uint16_t> pathVolume;

    vector<Point> directions = {
        Point(1, 0),   // 左->右
        Point(-1, 0),  // 右->左
        Point(0, 1),   // 上->下
        Point(0, -1)   // 下->上
    };

    // 4 方向聚合
    for (const auto& dir : directions) {
        aggregateOnePath(costVolume, pathVolume, rows, cols, maxDisp,
                         dir.x, dir.y, P1, P2);

        for (size_t i = 0; i < aggrVolume.size(); ++i) {
            aggrVolume[i] += pathVolume[i];
        }
    }
}

void computeDisparityWTAIntLeft(const vector<uint16_t>& aggrVolume,
                                Mat& dispRaw,
                                int rows, int cols, int maxDisp) {
    // 左视差计算

    dispRaw = Mat::zeros(rows, cols, CV_16UC1);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            // 合法候选视差范围
            int dMax = std::min(maxDisp - 1, x);

            int bestDisp = 0;
            uint16_t bestCost = aggrVolume[volIdx(x, y, 0, cols, maxDisp)];

            // 遍历所有合法视差寻找最小代价体对应的最优视差
            for (int d = 1; d <= dMax; ++d) {
                uint16_t cost = aggrVolume[volIdx(x, y, d, cols, maxDisp)];
                if (cost < bestCost) {
                    bestCost = cost;
                    bestDisp = d;
                }
            }

            dispRaw.at<uint16_t>(y, x) = static_cast<uint16_t>(bestDisp);
        }
    }
}
void computeDisparityWTAIntRight(const vector<uint16_t>& aggrVolume,
                                 Mat& dispRaw,
                                 int rows, int cols, int maxDisp) {
    // 右视差计算

    dispRaw = Mat::zeros(rows, cols, CV_16UC1);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            // 合法视差范围
            int dMax = std::min(maxDisp - 1, cols - 1 - x);

            int bestDisp = 0;
            uint16_t bestCost = aggrVolume[volIdx(x, y, 0, cols, maxDisp)];

            for (int d = 1; d <= dMax; ++d) {
                uint16_t cost = aggrVolume[volIdx(x, y, d, cols, maxDisp)];
                if (cost < bestCost) {
                    bestCost = cost;
                    bestDisp = d;
                }
            }

            dispRaw.at<uint16_t>(y, x) = static_cast<uint16_t>(bestDisp);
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

void medianFilterDisparityManual(const Mat& dispIn, Mat& dispOut, int ksize = 3) {
    // 中值滤波

    int rows = dispIn.rows;
    int cols = dispIn.cols;
    int r = ksize / 2;

    dispOut = dispIn.clone();

    vector<uint16_t> window;
    window.reserve(ksize * ksize);

    for (int y = r; y < rows - r; ++y) {
        for (int x = r; x < cols - r; ++x) {
            window.clear();

            // 收集邻域像素
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    window.push_back(dispIn.at<uint16_t>(y + dy, x + dx));
                }
            }

            // 排序后取中值
            sort(window.begin(), window.end());
            dispOut.at<uint16_t>(y, x) = window[window.size() / 2];
        }
    }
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

    // 计算 Census 图
    Mat census1, census2;
    computeCensusImage(imgGray1, census1);
    computeCensusImage(imgGray2, census2);

    // 构造匹配代价体 --------------------------
    int maxDisp = 64;
    vector<uint8_t> costVolume;
    computeCensusCostVolume(census1, census2, costVolume, maxDisp);

    cout << "Census cost volume computed successfully." << endl;

    // SGM 代价聚合 --------------------------
    vector<uint16_t> aggrVolume;
    int P1 = 10;
    int P2 = 120;
    aggregateCost4Path(costVolume, aggrVolume,
                       imgGray1.rows, imgGray1.cols, maxDisp,
                       P1, P2);

    cout << "Cost aggregation finished." << endl;

    // 视差计算 --------------------------
    Mat dispRaw, dispVis;
    computeDisparityWTAIntLeft(aggrVolume, dispRaw,
                               imgGray1.rows, imgGray1.cols, maxDisp);
    disparityToVis(dispRaw, dispVis, maxDisp);

    // 视差优化 --------------------------

    // 左视差
    Mat dispRawL = dispRaw;
    Mat dispVisL = dispVis;

    // 右视差
    vector<uint8_t> costVolumeR;
    computeCensusCostVolumeRight(census1, census2, costVolumeR, maxDisp);

    vector<uint16_t> aggrVolumeR;
    aggregateCost4Path(costVolumeR, aggrVolumeR,
                       imgGray1.rows, imgGray1.cols, maxDisp, P1, P2);

    Mat dispRawR, dispVisR;
    computeDisparityWTAIntRight(aggrVolumeR, dispRawR,
                                imgGray1.rows, imgGray1.cols, maxDisp);
    disparityToVis(dispRawR, dispVisR, maxDisp);

    // 左右一致性检查
    Mat dispChecked, dispCheckedVis;
    leftRightConsistencyCheck(dispRawL, dispRawR, dispChecked, 1);
    disparityToVis(dispChecked, dispCheckedVis, maxDisp);

    // 空洞填补
    Mat dispFilled, dispFilledVis;
    fillInvalidDisparity(dispChecked, dispFilled);
    disparityToVis(dispFilled, dispFilledVis, maxDisp);

    // 中值滤波
    Mat dispFiltered, dispFilteredVis;
    medianFilterDisparityManual(dispFilled, dispFiltered, 3);
    disparityToVis(dispFiltered, dispFilteredVis, maxDisp);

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
    imshow("Refinement", dispFilteredVis);
    imshow("OpenCV StereoSGBM", dispOpenCVVis);
    waitKey();

    return 0;
}