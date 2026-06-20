#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<cmath>

using namespace std;
using namespace cv;

Mat GaussianBlur(const Mat& img, int ksize, float sigma) {
    /*
     * 高斯模糊(空域低通滤波)
     */

     // 创建高斯卷积核
    Mat kernel(ksize, ksize, CV_32F);

    int r = ksize / 2;
    float sum = 0.0f;

    for (int i = -r; i <= r; i++) {
        for (int j = -r; j <= r; j++) {
            float value = exp(-(i * i + j * j) / (2.0f * sigma * sigma));
            kernel.at<float>(i + r, j + r) = value;
            sum += value;
        }
    }

    // 归一化保证卷积核总权重为1，避免改变原图平均亮度
    for (int i = 0; i < ksize; i++) {
        for (int j = 0; j < ksize; j++) {
            kernel.at<float>(i, j) /= sum;
        }
    }

    // 空域卷积运算
    int rows = img.rows;
    int cols = img.cols;
    Mat out = Mat::zeros(rows, cols, CV_32F);
    for (int i = r; i < rows - r; i++) {
        for (int j = r; j < cols - r; j++) {
            float sum = 0.0f;

            for (int u = -r; u <= r; u++) {
                for (int v = -r; v <= r; v++) {
                    sum += img.at<float>(i + u, j + v) * kernel.at<float>(u + r, v + r);
                }
            }

            out.at<float>(i, j) = sum;
        }
    }

    return out;
}

Mat highPassSpatial(const Mat& img, int ksize, float sigma) {
    /*
     * 空域高通滤波
     */
    Mat blurred = GaussianBlur(img, ksize, sigma);
    Mat out = img - blurred;

    // 处理边界
    copyMakeBorder(out, out, 0, 0, 0, 0, BORDER_REPLICATE);

    return out;
}

Mat hybridImageSpatial(const Mat& highImg,
                       const Mat& lowImg,
                       int hksize,
                       float hsigma,
                       int lksize,
                       float lsigma) {

    Mat highOut = highPassSpatial(highImg, hksize, hsigma);
    Mat lowOut = GaussianBlur(lowImg, lksize, lsigma);
    Mat result = highOut + lowOut;

    normalize(result, result, 0, 1, NORM_MINMAX);
    return result;
}

Mat loadGrayFloat(string path) {
    /*
     * 读取灰度图
     */

    Mat img = imread(path, IMREAD_GRAYSCALE);
    Mat img_32;
    img.convertTo(img_32, CV_32F, 1.0 / 255.0);

    return img_32;
}

void matchSize(Mat& img1, Mat& img2) {
    /*
     * 对齐尺寸
     */

    if (img1.rows != img2.rows || img1.cols != img2.cols) {
        cout << "Resizing..\n" ;
        resize(img2, img2, img1.size());
    }
}

int main() {
    // 读取图像
    Mat img1 = loadGrayFloat("data/images/E1/einstein.png");
    Mat img2 = loadGrayFloat("data/images/E1/marilyn.png");

    // 检查是否读取成功
    if (img1.empty()) {
        cout << "Image1Read Failure!" << endl;
        return -1;
    }
    if (img2.empty()) {
        cout << "Image2Read Failure!" << endl;
        return -1;
    }

    // 检查尺寸信息
    matchSize(img1, img2);

    // 空域 Hybrid
    Mat lowOut = GaussianBlur(img1, 21, 5.0);
    Mat highOut = highPassSpatial(img1, 11, 2.0);
    Mat hybridOut = hybridImageSpatial(img2, img1, 11, 2.0, 21, 5.0);

    // 转换为 8U
    Mat lowOut8, highOut8, hybridOut8, img1_8, img2_8;
    lowOut.convertTo(lowOut8, CV_8U, 255.0);
    // 对高频图把 0 平移到 128(中灰) 来显示
    highOut.convertTo(highOut8, CV_8U, 255.0, 128.0);
    hybridOut.convertTo(hybridOut8, CV_8U, 255.0);
    img1.convertTo(img1_8, CV_8U, 255.0);
    img2.convertTo(img2_8, CV_8U, 255.0);

    imshow("Einstein", img1_8);
    imshow("Marilyn", img2_8);

    imshow("low", lowOut8);
    imshow("high", highOut8);
    imshow("hybrid", hybridOut8);

    waitKey();

    return 0;
}
