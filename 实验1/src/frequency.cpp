#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<cmath>
#include<complex>

using namespace std;
using namespace cv;

bool isPowerOfTwo(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

int nextPowerOfTwo(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

Mat padToSize(const Mat& src, const Size& targetSize) {
    Mat padded = Mat::zeros(targetSize, src.type());
    src.copyTo(padded(Rect(0, 0, src.cols, src.rows)));
    return padded;
}

void bitReverse(vector<complex<double>>& data) {
    int n = data.size();
    int j = 0;
    for (int i = 1; i < n - 1; i++) {
        int bit = n >> 1;
        while (j >= bit) {
            j -= bit;
            bit >>= 1;
        }
        j += bit;
        if (i < j) swap(data[i], data[j]);
    }
}

void fft1D(vector<complex<double>>& data, bool inverse = false) {
    int n = data.size();
    if (n <= 1) return;

    // 位反转排列
    bitReverse(data);

    // 迭代FFT
    for (int len = 2; len <= n; len <<= 1) {
        double angle = 2.0 * CV_PI / len * (inverse ? 1 : -1);
        complex<double> wn(cos(angle), sin(angle));

        for (int i = 0; i < n; i += len) {
            complex<double> w(1);
            for (int j = 0; j < len / 2; j++) {
                complex<double> u = data[i + j];
                complex<double> t = w * data[i + j + len / 2];
                data[i + j] = u + t;
                data[i + j + len / 2] = u - t;
                w *= wn;
            }
        }
    }
}

void myDFT(const Mat& src, Mat& dst) {
    CV_Assert(src.type() == CV_32FC2);

    int rows = src.rows;
    int cols = src.cols;

    dst = src.clone();

    // 对每一行进行FFT
    for (int i = 0; i < rows; i++) {
        vector<complex<double>> rowData(cols);
        for (int j = 0; j < cols; j++) {
            Vec2f val = dst.at<Vec2f>(i, j);
            rowData[j] = complex<double>(val[0], val[1]);
        }

        fft1D(rowData, false);

        for (int j = 0; j < cols; j++) {
            dst.at<Vec2f>(i, j) = Vec2f(rowData[j].real(), rowData[j].imag());
        }
    }

    // 对每一列进行FFT
    for (int j = 0; j < cols; j++) {
        vector<complex<double>> colData(rows);
        for (int i = 0; i < rows; i++) {
            Vec2f val = dst.at<Vec2f>(i, j);
            colData[i] = complex<double>(val[0], val[1]);
        }

        fft1D(colData, false);

        for (int i = 0; i < rows; i++) {
            dst.at<Vec2f>(i, j) = Vec2f(colData[i].real(), colData[i].imag());
        }
    }
}

void myIDFT(const Mat& src, Mat& dst, int flags = 0) {
    CV_Assert(src.type() == CV_32FC2);

    int rows = src.rows;
    int cols = src.cols;

    Mat temp = src.clone();

    // 对每一行进行IFFT
    for (int i = 0; i < rows; i++) {
        vector<complex<double>> rowData(cols);
        for (int j = 0; j < cols; j++) {
            Vec2f val = temp.at<Vec2f>(i, j);
            rowData[j] = complex<double>(val[0], val[1]);
        }

        fft1D(rowData, true);

        for (int j = 0; j < cols; j++) {
            temp.at<Vec2f>(i, j) = Vec2f(rowData[j].real(), rowData[j].imag());
        }
    }

    // 对每一列进行IFFT
    for (int j = 0; j < cols; j++) {
        vector<complex<double>> colData(rows);
        for (int i = 0; i < rows; i++) {
            Vec2f val = temp.at<Vec2f>(i, j);
            colData[i] = complex<double>(val[0], val[1]);
        }

        fft1D(colData, true);

        for (int i = 0; i < rows; i++) {
            temp.at<Vec2f>(i, j) = Vec2f(colData[i].real(), colData[i].imag());
        }
    }

    // 归一化和输出处理
    if (flags & DFT_SCALE) {
        temp /= (rows * cols);
    }

    if (flags & DFT_REAL_OUTPUT) {
        dst.create(rows, cols, CV_32F);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                dst.at<float>(i, j) = temp.at<Vec2f>(i, j)[0];
            }
        }
    } else {
        dst = temp;
    }
}

Mat makeGaussainFilter(const Mat& img, float sigma, bool highPass) {
    int rows = img.rows;
    int cols = img.cols;

    Mat filter(rows, cols, CV_32F);

    int centerX = cols / 2;
    int centerY = rows / 2;

    for (int x = 0; x < cols; x++) {
        for (int y = 0; y < rows; y++) {
            int dx = x - centerX;
            int dy = y - centerY;

            int dis = dx * dx + dy * dy;

            float val = exp(-dis / (2 * sigma * sigma));

            if (!highPass)
                filter.at<float>(y, x) = val;                                  // 低通：高斯
            else
                filter.at<float>(y, x) = (dis > sigma * sigma) ? 1.0f : 0.0f;  // 高通：理想高通 
        }
    }

    return filter;
}

void fftShift(Mat& filter) {
    int cx = filter.cols / 2;
    int cy = filter.rows / 2;

    // 分块
    Mat q0(filter, cv::Rect(0, 0, cx, cy));
    Mat q1(filter, cv::Rect(cx, 0, cx, cy));
    Mat q2(filter, cv::Rect(0, cy, cx, cy));
    Mat q3(filter, cv::Rect(cx, cy, cx, cy));

    Mat tmp;
    q0.copyTo(tmp);
    q3.copyTo(q0);
    tmp.copyTo(q3);

    q1.copyTo(tmp);
    q2.copyTo(q1);
    tmp.copyTo(q2);
}

Mat filterDFT(const Mat& img, const Mat& filter) {
    CV_Assert(img.type() == CV_32F);
    CV_Assert(filter.type() == CV_32F);
    CV_Assert(img.size() == filter.size());

    // 扩展图(实部 & 虚部)
    Mat complexSpectrum;
    {
        Mat planes[] = { img, Mat::zeros(img.size(), CV_32F) };
        merge(planes, 2, complexSpectrum);
    }

    // 空域变换到频域(使用自实现的DFT)
    myDFT(complexSpectrum, complexSpectrum);

    // 频域中心化
    fftShift(complexSpectrum);

    // 频域滤波(实部/虚部通道分别滤波)
    Mat planes[2];
    split(complexSpectrum, planes);

    multiply(planes[0], filter, planes[0]);
    multiply(planes[1], filter, planes[1]);

    Mat filteredSpectrum;
    merge(planes, 2, filteredSpectrum);

    // 频域去中心化
    fftShift(filteredSpectrum);

    // 频域变换到空域(使用自实现的IDFT)
    Mat filteredImage;
    myIDFT(filteredSpectrum, filteredImage, DFT_REAL_OUTPUT | DFT_SCALE);

    return filteredImage;
}

Mat lowPassFrequency(const Mat& img, float sigma) {
    Size fftSize(nextPowerOfTwo(img.cols), nextPowerOfTwo(img.rows));
    Mat paddedImg = padToSize(img, fftSize);

    Mat lowPassFilter = makeGaussainFilter(paddedImg, sigma, false);
    Mat lowImgPadded = filterDFT(paddedImg, lowPassFilter);

    return lowImgPadded(Rect(0, 0, img.cols, img.rows)).clone();
}

Mat highPassFrequency(const Mat& img, float sigma) {
    Size fftSize(nextPowerOfTwo(img.cols), nextPowerOfTwo(img.rows));
    Mat paddedImg = padToSize(img, fftSize);

    Mat highPassFilter = makeGaussainFilter(paddedImg, sigma, true);
    Mat highImgPadded = filterDFT(paddedImg, highPassFilter);

    return highImgPadded(Rect(0, 0, img.cols, img.rows)).clone();
}

Mat hybridImageFrequency(const Mat& highImg,
                         const Mat& lowImg,
                         float hsigma,
                         float lsigma) {
    CV_Assert(highImg.size() == lowImg.size());

    Size fftSize(nextPowerOfTwo(highImg.cols), nextPowerOfTwo(highImg.rows));
    Mat highPadded = padToSize(highImg, fftSize);
    Mat lowPadded = padToSize(lowImg, fftSize);

    Mat highFilter = makeGaussainFilter(highPadded, hsigma, true);
    Mat lowFilter = makeGaussainFilter(lowPadded, lsigma, false);
           
    Mat resultPadded = filterDFT(highPadded, highFilter) + filterDFT(lowPadded, lowFilter);
    Mat result = resultPadded(Rect(0, 0, highImg.cols, highImg.rows)).clone();
    
    normalize(result, result, 0, 1, NORM_MINMAX);
    return result;
}

Mat loadGrayFloat(string path) {
    /*
     * 读取灰度图
     */

    Mat img = imread(path, IMREAD_GRAYSCALE);
    if (img.empty()) return Mat();

    Mat img_32;
    img.convertTo(img_32, CV_32F, 1.0 / 255.0);

    return img_32;
}

void matchSize(Mat& img1, Mat& img2) {
    /*
     * 对齐尺寸
     */

    if (img1.rows != img2.rows || img1.cols != img2.cols) {
        cout << "Resizing..\n";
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

    // 频域 Hybrid
    Mat highOut = highPassFrequency(img1, 15.0f);
    Mat lowOut = lowPassFrequency(img2, 11.0f);
    Mat hybridOut = hybridImageFrequency(img1, img2, 15.0f, 11.0f);

    // 转换为 8U
    Mat lowOut8, highOut8, hybridOut8, img1_8, img2_8;
    lowOut.convertTo(lowOut8, CV_8U, 255.0);
    // 对高频图把 0 平移到 128(中灰) 来显示
    highOut.convertTo(highOut8, CV_8U, 255.0, 128.0);
    hybridOut.convertTo(hybridOut8, CV_8U, 255.0);
    img1.convertTo(img1_8, CV_8U, 255.0);
    img2.convertTo(img2_8, CV_8U, 255.0);

    // imshow("Einstein", img1_8);
    // imshow("Marilyn", img2_8);

    imshow("low", lowOut8);
    imshow("high", highOut8);
    imshow("hybrid", hybridOut8);

    waitKey();

    return 0;
}
