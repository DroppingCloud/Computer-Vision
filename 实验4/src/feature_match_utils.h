#ifndef FEATURE_MATCH_UTILS_H
#define FEATURE_MATCH_UTILS_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <unordered_set>
#include <string>

using namespace std;
using namespace cv;

// --- 超参数声明 ---
extern const int    SIFT_N_OCTAVE_LAYERS;
extern const double SIFT_CONTRAST_THRESHOLD;
extern const double SIFT_EDGE_THRESHOLD;
extern const double SIFT_SIGMA;

extern const float  RATIO_TEST_THRESHOLD;

extern const int    GMS_GRID_ROWS;
extern const int    GMS_GRID_COLS;
extern const int    GMS_SUPPORT_THR;
extern const float  GMS_RATIO_THR;

extern const int    DRAW_MAX_MATCHES;

// --- 工具函数声明 ---
bool cmpMatch(const DMatch& m1, const DMatch& m2);

void loadGray(string path, Mat& img);

float calcDescriptorDistance(const Mat& descriptors1, int idx1,
                             const Mat& descriptors2, int idx2);

vector<DMatch> bruteForceMatch(const Mat& descriptors1, const Mat& descriptors2);

vector<DMatch> bruteForceMatchRatioTest(const Mat& descriptors1,
                                        const Mat& descriptors2,
                                        float ratio = RATIO_TEST_THRESHOLD);

// --- 结构体声明 ---
struct MatchCellPair {
    int left_cell;
    int right_cell;
};

// --- GMS 相关函数声明 ---
int getCellId(const Point2f& pt, const Size& imgSize, int grid_rows, int grid_cols);

pair<int, int> cellIdToRowCol(int cell_id, int grid_cols);

int rowColToCellId(int row, int col, int grid_rows, int grid_cols);

vector<int> getNeighborCells(int cell_id, int grid_rows, int grid_cols);

bool isCellInSet(int cell, const unordered_set<int>& cell_set);

vector<DMatch> gmsFilter(
    const Size& size1,
    const Size& size2,
    const vector<KeyPoint>& keypoints1,
    const vector<KeyPoint>& keypoints2,
    const vector<DMatch>& matches,
    int grid_rows = GMS_GRID_ROWS,
    int grid_cols = GMS_GRID_COLS,
    int support_thr = GMS_SUPPORT_THR,
    float ratio_thr = GMS_RATIO_THR
);

#endif