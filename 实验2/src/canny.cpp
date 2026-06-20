#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<cmath>
#include<queue>

using namespace std;
using namespace cv;

void MyGaussianBlur(const Mat& img, Mat& dst, int ksize, float sigma) {
    // 高斯滤波(去噪)

    int r = ksize / 2;
    dst = Mat::zeros(img.size(), CV_32F);

    // 边界填充
    Mat padded;
    copyMakeBorder(img, padded, r, r, r, r, BORDER_REPLICATE);

    // 构建高斯核
    Mat kernel(ksize, ksize, CV_32F);
    // 权重和
    float kernelSum = 0.0f;

    for (int i = -r; i <= r; i++) {
        for (int j = -r; j <= r; j++) {
            float value = std::exp(-(i * i + j * j) / (2.0f * sigma * sigma));
            kernel.at<float>(i + r, j + r) = value;
            kernelSum += value;
        }
    }

    // 卷积
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            float sum = 0.0f;

            for (int u = -r; u <= r; u++) {
                for (int v = -r; v <= r; v++) {
                    sum += padded.at<float>(i + r + u, j + r + v) * kernel.at<float>(u + r, v + r);
                }
            }

            dst.at<float>(i, j) = sum / kernelSum;
        }
    }
}

void MyBilateralFilter(const Mat& img, Mat& dst, int ksize, float sigmaSpace, float sigmaRange) {
    // 双边滤波

    int r = ksize / 2;
    dst = Mat::zeros(img.size(), CV_32F);

    // 边界填充
    Mat padded;
    copyMakeBorder(img, padded, r, r, r, r, BORDER_REPLICATE);

    // 构建空域核
    Mat spatialKernel(ksize, ksize, CV_32F);
    for (int u = -r; u <= r; u++) {
        for (int v = -r; v <= r; v++) {
            float dist2 = static_cast<float>(u * u + v * v);
            spatialKernel.at<float>(u + r, v + r) = exp(-dist2 / (2.0f * sigmaSpace * sigmaSpace));
        }
    }

    // 遍历原图像素
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            // 中心像素
            float center = padded.at<float>(i + r, j + r);

            // 像素加权和
            float weightedSum = 0.0f;
            // 权重和
            float weightSum = 0.0f;

            // 遍历邻域
            for (int u = -r; u <= r; u++) {
                for (int v = -r; v <= r; v++) {
                    // 邻域像素
                    float neighbor = padded.at<float>(i + r + u, j + r + v);

                    // 空间权重
                    float spatialWeight = spatialKernel.at<float>(u + r, v + r);

                    // 值域权重(衡量该位置同中心点灰度值的差异，差异大则权重小)
                    float diff = neighbor - center;
                    float rangeWeight = exp(-(diff * diff) / (2.0f * sigmaRange * sigmaRange));

                    // 总权重 = 空间权重 * 值域权重(决定该位置对平滑的贡献度)
                    float weight = spatialWeight * rangeWeight;

                    weightedSum += weight * neighbor;
                    weightSum += weight;
                }
            }

            // 归一化
            if (weightSum > 1e-6f) {
                dst.at<float>(i, j) = weightedSum / weightSum;
            }
            else {
                dst.at<float>(i, j) = center;
            }
        }
    }
}

void sobel_compute(const Mat& img, Mat& gradX, Mat& gradY, Mat& grad) {
    // sobel 算子计算图像一阶梯度(卷积近似)

    // sobel 算子   
    cv::Mat sobelX = (cv::Mat_<float>(3, 3) <<
        -1, 0, 1,
        -2, 0, 2,
        -1, 0, 1);

    cv::Mat sobelY = (cv::Mat_<float>(3, 3) <<
        -1, -2, -1,
        0, 0, 0,
        1, 2, 1);

    // 卷积近似梯度
    gradX = Mat::zeros(img.rows, img.cols, CV_32F);
    gradY = Mat::zeros(img.rows, img.cols, CV_32F);
    grad = Mat::zeros(img.rows, img.cols, CV_32F);

    for (int i = 1; i < img.rows - 1; i++) {
        for (int j = 1; j < img.cols - 1; j++) {
            float sumX = 0.0f;
            float sumY = 0.0f;

            for (int m = -1; m <= 1; m++) {
                for (int n = -1; n <= 1; n++) {
                    float pixel = img.at<float>(i + m, j + n);
                    sumX += sobelX.at<float>(m + 1, n + 1) * pixel;
                    sumY += sobelY.at<float>(m + 1, n + 1) * pixel;
                }
            }

            gradX.at<float>(i, j) = sumX;
            gradY.at<float>(i, j) = sumY;
            grad.at<float>(i, j) = std::sqrt(sumX * sumX + sumY * sumY);
        }
    }

    // Mat direction = Mat::zeros(img.rows, img.cols, CV_32F);
    // for (int i = 0; i < img.rows; i++) {
    //     for (int j = 0; j < img.cols; j++) {
    //         direction.at<float>(i, j) = atan2(gradY.at<float>(i, j), gradX.at<float>(i, j));
    //     }
    // }
}

void ComputeAdaptiveThresholdByOtsu(const Mat& nms,
    float& lowThresh,
    float& highThresh,
    float lowRatio = 0.5f) {
    // 统计量
    double minVal, maxVal;
    minMaxLoc(nms, &minVal, &maxVal);

    // 没有有效响应
    if (maxVal < 1e-6) {
        highThresh = 0.0f;
        lowThresh = 0.0f;
        return;
    }

    // 转换为 CV_8U
    Mat nms8u;
    nms.convertTo(nms8u, CV_8U, 255.0 / maxVal);

    // 灰度统计直方图
    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange = { range };
    Mat hist;

    calcHist(&nms8u, 1, 0, Mat(), hist, 1, &histSize, &histRange);

    // 计算总像素数与全局灰度加权和
    double totalPixels = static_cast<double>(nms8u.rows * nms8u.cols);

    double sum = 0.0;
    for (int t = 0; t < 256; t++) {
        sum += t * hist.at<float>(t);
    }

    // 遍历所有候选阈值寻找类间方差最大值
    double sumB = 0.0;     // 背景累计灰度和
    double wB = 0.0;       // 背景像素数
    double maxVar = -1.0;  // 最大类间方差
    int bestThresh = 0;    // 最佳阈值

    for (int t = 0; t < 256; t++) {
        wB += hist.at<float>(t);
        if (wB < 1e-6) continue;

        double wF = totalPixels - wB;
        if (wF < 1e-6) break;

        sumB += t * hist.at<float>(t);

        double mB = sumB / wB;
        double mF = (sum - sumB) / wF;

        double diff = mB - mF;
        double varBetween = wB * wF * diff * diff;

        if (varBetween > maxVar) {
            maxVar = varBetween;
            bestThresh = t;
        }
    }

    // 阈值映射回原始 nms 浮点范围
    highThresh = static_cast<float>(bestThresh / 255.0 * maxVal);

    // 生成低阈值
    lowThresh = lowRatio * highThresh;
}

float bilinearInterpolate(const Mat& img, float x, float y) {
    // 两次线性插值

    int x0 = (int)floor(x);
    int y0 = (int)floor(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    // 边界保护
    if (x0 < 0 || x1 >= img.cols || y0 < 0 || y1 >= img.rows) {
        return 0.0f;
    }

    float dx = x - x0;
    float dy = y - y0;

    // 四个整像素点值
    float v00 = img.at<float>(y0, x0);
    float v01 = img.at<float>(y0, x1);
    float v10 = img.at<float>(y1, x0);
    float v11 = img.at<float>(y1, x1);

    // x 方向线性插值(上和下)
    float v0 = v00 * (1.0f - dx) + v01 * dx;
    float v1 = v10 * (1.0f - dx) + v11 * dx;

    // y 方向线性插值
    return v0 * (1.0f - dy) + v1 * dy;
}
void nonMaximumSuppressionInterp(const Mat& gradX,
    const Mat& gradY,
    const Mat& grad,
    Mat& nms) {
    // 非极大值抑制

    nms = Mat::zeros(grad.rows, grad.cols, CV_32F);

    for (int i = 1; i < grad.rows - 1; i++) {
        for (int j = 1; j < grad.cols - 1; j++) {
            float gx = gradX.at<float>(i, j);
            float gy = gradY.at<float>(i, j);
            float g = grad.at<float>(i, j);

            // 小梯度直接抑制
            if (g < 1e-6f) {
                nms.at<float>(i, j) = 0.0f;
                continue;
            }

            // 转换为单位梯度向量 (gx, gy) -> (dx, dy)
            float dx = gx / g;
            float dy = gy / g;

            // 在梯度方向前后取单位距离的插值点
            float mag1 = bilinearInterpolate(grad, j + dx, i + dy);
            float mag2 = bilinearInterpolate(grad, j - dx, i - dy);

            // 非极大值抑制
            if (g >= mag1 && g >= mag2) {
                nms.at<float>(i, j) = g;
            }
            else {
                nms.at<float>(i, j) = 0.0f;
            }
        }
    }
}

void HysteresisThreshold(const Mat& mag, Mat& edge, float lowThresh, float highThresh) {
    // 滞后阈值

    int rows = mag.rows;
    int cols = mag.cols;

    edge = Mat::zeros(rows, cols, CV_8U);

    queue<Point> q;

    // 双阈值检测
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            float v = mag.at<float>(y, x);

            if (v >= highThresh) {
                edge.at<uchar>(y, x) = 255;   // 强边缘
                q.push(Point(x, y));          // 作为连通扩展起点
            }
            else if (v >= lowThresh) {
                edge.at<uchar>(y, x) = 128;   // 弱边缘
            }
            else {
                edge.at<uchar>(y, x) = 0;     // 非边缘
            }
        }
    }

    // 8邻域方向
    int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    int dy[8] = { -1, -1, -1, 0, 0, 1, 1, 1 };

    // 从所有强边缘出发，连通扩展弱边缘
    while (!q.empty()) {
        Point p = q.front();
        q.pop();

        for (int k = 0; k < 8; k++) {
            int nx = p.x + dx[k];
            int ny = p.y + dy[k];

            // 边界检查
            if (nx < 0 || nx >= cols || ny < 0 || ny >= rows)
                continue;

            // 如果邻居是弱边缘，则连接提升为强边缘，并继续扩展
            if (edge.at<uchar>(ny, nx) == 128) {
                edge.at<uchar>(ny, nx) = 255;
                q.push(Point(nx, ny));
            }
        }
    }

    // 删除剩余未连接到强边缘的弱边缘
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            if (edge.at<uchar>(y, x) != 255) {
                edge.at<uchar>(y, x) = 0;
            }
        }
    }
}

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

int main() {
    Mat img;
    loadGrayFloat("data/images/E2/Lenna.jpg", img);

    // 图像去噪
    // 高斯滤波
    Mat out1 = Mat::zeros(img.rows, img.cols, CV_32F);
    MyGaussianBlur(img, out1, 5, 1.0);
    // 双边滤波
    Mat out2 = Mat::zeros(img.rows, img.cols, CV_32F);
    MyBilateralFilter(img, out2, 5, 2.0f, 0.03f);

    // 梯度计算
    Mat gradX1, gradY1, grad1;
    Mat gradX2, gradY2, grad2;
    sobel_compute(out1, gradX1, gradY1, grad1);
    sobel_compute(out2, gradX2, gradY2, grad2);

    // 非极大值抑制
    Mat nms1;
    Mat nms2;
    nonMaximumSuppressionInterp(gradX1, gradY1, grad1, nms1);
    nonMaximumSuppressionInterp(gradX2, gradY2, grad2, nms2);

    // 固定阈值选取
    double minVal1, maxVal1;
    minMaxLoc(nms1, &minVal1, &maxVal1);
    float highThresh1 = 0.1f * maxVal1;
    float lowThresh1 = 0.5f * highThresh1;

    double minVal2, maxVal2;
    minMaxLoc(nms2, &minVal2, &maxVal2);
    float highThresh2 = 0.1f * maxVal2;
    float lowThresh2 = 0.5f * highThresh2;

    // Otsu 自适应阈值

    float lowThresh3, highThresh3;
    ComputeAdaptiveThresholdByOtsu(nms1, lowThresh3, highThresh3, 0.1f);

    float lowThresh4, highThresh4;
    ComputeAdaptiveThresholdByOtsu(nms2, lowThresh3, highThresh4, 0.1f);

    // 滞后阈值
    Mat edge1;
    HysteresisThreshold(nms1, edge1, lowThresh1, highThresh1);
    Mat edge2;
    HysteresisThreshold(nms2, edge2, lowThresh2, highThresh2);
    Mat edge3;
    HysteresisThreshold(nms1, edge3, lowThresh3, highThresh3);
    Mat edge4;
    HysteresisThreshold(nms2, edge4, lowThresh3, highThresh4);

    Mat img8u;
    img.convertTo(img8u, CV_8U, 255.0);
    Mat canny_cv;
    Canny(img8u, canny_cv, 40, 100, 3, true);
    imshow("Edge(opencv)", canny_cv);

    // 保存图像
    imwrite("./output/images/E2/ours(gaussain).jpg", edge1);
    imwrite("./output/images/E2/ours(bilateral).jpg", edge2);
    imwrite("./output/images/E2/opencv.jpg", canny_cv);

    waitKey();

    return 0;
}