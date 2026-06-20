#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<cmath>
#include<queue>
#include <unordered_map>
#include <unordered_set>
#include <cfloat>

using namespace std;
using namespace cv;

// --- 超参数 ---

// SIFT 参数
const int    SIFT_N_OCTAVE_LAYERS      = 3;     // 每组高斯金字塔的层数
const double SIFT_CONTRAST_THRESHOLD   = 0.02;  // 低对比度关键点过滤阈值，越大过滤越严
const double SIFT_EDGE_THRESHOLD       = 10;    // 边缘响应过滤阈值，越大保留越多边缘点
const double SIFT_SIGMA                = 1.6;   // 初始高斯模糊标准差

// Ratio Test 参数
const float  RATIO_TEST_THRESHOLD      = 0.8f;  // 最近邻/次近邻距离比阈值，越小匹配越严格

// GMS 过滤参数
const int    GMS_GRID_ROWS             = 10;    // 网格行数
const int    GMS_GRID_COLS             = 10;    // 网格列数
const int    GMS_SUPPORT_THR           = 3;     // 邻域支持匹配数下限，低于此值的网格对被丢弃
const float  GMS_RATIO_THR             = 0.3f;  // 邻域支持比例下限，低于此比例的网格对被丢弃

// 绘制参数
const int    DRAW_MAX_MATCHES          = 30;    // 最终绘制的最大匹配数

// --- 工具函数 ---
bool cmpMatch(const DMatch& m1, const DMatch& m2) {
    // 按距离排序

    return m1.distance < m2.distance;
}

void loadGray(string path, Mat& img) {
    // 读取灰度图

    img = imread(path, IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "ImageRead Failure!" << endl;
        return;
    }

    return;
}

void extractSIFT(const Mat& img, vector<KeyPoint>& keypoints, Mat& descriptors) {
    // 特征检测与描述

    Ptr<SIFT> sift = SIFT::create(0, SIFT_N_OCTAVE_LAYERS, SIFT_CONTRAST_THRESHOLD, SIFT_EDGE_THRESHOLD, SIFT_SIGMA);
    sift->detectAndCompute(img, noArray(), keypoints, descriptors);
}

float calcDescriptorDistance(const Mat& descriptors1, int idx1, const Mat& descriptors2, int idx2) {
    // 欧式距离: 计算两个特征描述子的距离

    float dist = 0.0f;

    for (int k = 0; k < descriptors1.cols; k++) {
        float diff = descriptors1.at<float>(idx1, k) - descriptors2.at<float>(idx2, k);
        dist += diff * diff;
    }

    return sqrt(dist);
}

vector<DMatch> bruteForceMatch(const Mat& descriptors1, const Mat& descriptors2) {
    // 最近邻匹配

    vector<DMatch> matches;

    if (descriptors1.empty() || descriptors2.empty()) {
        return matches;
    }

    for (int i = 0; i < descriptors1.rows; i++) {
        // 对 img1 的每个描述子，在 img2 的所有描述子找最接近的那一个

        float bestDist = FLT_MAX;
        int bestIdx = -1;

        for (int j = 0; j < descriptors2.rows; j++) {
            float dist = calcDescriptorDistance(descriptors1, i, descriptors2, j);

            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = j;
            }
        }

        if (bestIdx != -1) {
            matches.push_back(DMatch(i, bestIdx, bestDist));
        }
    }

    return matches;
}
vector<DMatch> bruteForceMatchRatioTest(const Mat& descriptors1, const Mat& descriptors2, float ratio = RATIO_TEST_THRESHOLD) {
    // Ratio test 匹配

    vector<DMatch> matches;

    if (descriptors1.empty() || descriptors2.empty()) {
        return matches;
    }

    for (int i = 0; i < descriptors1.rows; i++) {
        float bestDist = FLT_MAX;
        float secondBestDist = FLT_MAX;
        int bestIdx = -1;

        for (int j = 0; j < descriptors2.rows; j++) {
            float dist = calcDescriptorDistance(descriptors1, i, descriptors2, j);

            if (dist < bestDist) {
                secondBestDist = bestDist;
                bestDist = dist;
                bestIdx = j;
            }
            else if (dist < secondBestDist) {
                secondBestDist = dist;
            }
        }

        if (bestIdx != -1 && bestDist < ratio * secondBestDist) {
            matches.push_back(DMatch(i, bestIdx, bestDist));
        }
    }

    return matches;
}

struct MatchCellPair {
    // 网格匹配对

    int left_cell;
    int right_cell;
};

int getCellId(const Point2f& pt, const Size& imgSize, int grid_rows, int grid_cols) {
    // 坐标转网格位置ID

    float cell_width = static_cast<float>(imgSize.width) / grid_cols;
    float cell_height = static_cast<float>(imgSize.height) / grid_rows;

    int col = static_cast<int>(pt.x / cell_width);
    int row = static_cast<int>(pt.y / cell_height);

    col = min(max(col, 0), grid_cols - 1);
    row = min(max(row, 0), grid_rows - 1);

    return row * grid_cols + col;
}

pair<int, int> cellIdToRowCol(int cell_id, int grid_cols) {
    // 网格ID转行列

    int row = cell_id / grid_cols;
    int col = cell_id % grid_cols;
    return { row, col };
}

int rowColToCellId(int row, int col, int grid_rows, int grid_cols) {
    // 行列转网格ID

    if (row < 0 || row >= grid_rows || col < 0 || col >= grid_cols) {
        return -1;
    }
    return row * grid_cols + col;
}

vector<int> getNeighborCells(int cell_id, int grid_rows, int grid_cols) {
    // 获取 3*3 邻域网格ID

    vector<int> neighbors;
    pair<int, int> rl = cellIdToRowCol(cell_id, grid_cols);
    int row = rl.first;
    int col = rl.second;

    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            int nr = row + dr;
            int nc = col + dc;
            int nid = rowColToCellId(nr, nc, grid_rows, grid_cols);
            if (nid != -1) {
                neighbors.push_back(nid);
            }
        }
    }
    return neighbors;
}

bool isCellInSet(int cell, const unordered_set<int>& cell_set) {
    return cell_set.find(cell) != cell_set.end();
}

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
    ) {
    int num_cells = grid_rows * grid_cols;

    vector<MatchCellPair> match_cell_pairs(matches.size());         // 网格匹配对

    vector<unordered_map<int, int>> cell_votes(num_cells);          // cell_votes[i]: 左网格 i 映射到右网格的记录 right_gridID -> num

    // 统计每条匹配对应的左 cell 和右 cell 并进行投票

    for (size_t i = 0; i < matches.size(); ++i) {
        const DMatch& m = matches[i];

        int left_cell = getCellId(keypoints1[m.queryIdx].pt, size1, grid_rows, grid_cols);
        int right_cell = getCellId(keypoints2[m.trainIdx].pt, size2, grid_rows, grid_cols);

        match_cell_pairs[i] = { left_cell, right_cell };
        cell_votes[left_cell][right_cell]++;
    }
    vector<int> best_right_cell(num_cells, -1);
    vector<int> best_score(num_cells, 0);

    for (int lc = 0; lc < num_cells; ++lc) {
        int max_count = 0;
        int best_rc = -1;

        unordered_map<int, int>::const_iterator it;
        for (it = cell_votes[lc].begin(); it != cell_votes[lc].end(); ++it) {
            int rc = it->first;
            int count = it->second;

            if (count > max_count) {
                max_count = count;
                best_rc = rc;
            }
        }

        best_right_cell[lc] = best_rc;
        best_score[lc] = max_count;
    }

    // 邻域一致性验证

    vector<bool> valid_cell_pair(num_cells, false);

    for (int lc = 0; lc < num_cells; ++lc) {
        // 右主候选匹配网格

        int rc = best_right_cell[lc];
        if (rc == -1) continue;

        // 左/右网格邻域

        vector<int> left_neighbors_vec = getNeighborCells(lc, grid_rows, grid_cols);
        vector<int> right_neighbors_vec = getNeighborCells(rc, grid_rows, grid_cols);

        unordered_set<int> left_neighbors(left_neighbors_vec.begin(), left_neighbors_vec.end());
        unordered_set<int> right_neighbors(right_neighbors_vec.begin(), right_neighbors_vec.end());

        int support_count = 0;
        int total_left_neighbor_matches = 0;

        // 检查每个点匹配对

        for (size_t i = 0; i < matches.size(); ++i) {
            // 转换为网格匹配对

            int left_cell = match_cell_pairs[i].left_cell;
            int right_cell = match_cell_pairs[i].right_cell;

            if (isCellInSet(left_cell, left_neighbors)) {
                // 命中左邻域

                total_left_neighbor_matches++;

                // 命中右领域

                if (isCellInSet(right_cell, right_neighbors)) {
                    support_count++;
                }
            }
        }

        // 阈值过滤

        if (support_count >= support_thr && 1.0 * (support_count) / max(total_left_neighbor_matches, 1) >= ratio_thr) {
            valid_cell_pair[lc] = true;
        }
    }

    // 保留通过验证的匹配

    vector<DMatch> good_matches;
    for (size_t i = 0; i < matches.size(); ++i) {
        int lc = match_cell_pairs[i].left_cell;
        int rc = match_cell_pairs[i].right_cell;

        if (!valid_cell_pair[lc]) continue;
        if (best_right_cell[lc] != rc) continue;

        good_matches.push_back(matches[i]);
    }

    return good_matches;
}

int main() {
    Mat img1, img2;
    Mat img1Gray, img2Gray;

    string file1 = "data/images/E3/feature_little1.jpg";
    string file2 = "data/images/E3/feature_little2.jpg";

    // 读取图像

    img1 = imread(file1);
    img2 = imread(file2);
    loadGray(file1, img1Gray);
    loadGray(file2, img2Gray);

    // 特征检测与描述

    vector<KeyPoint> keypoints1, keypoints2;
    Mat descriptors1, descriptors2;

    extractSIFT(img1Gray, keypoints1, descriptors1);
    extractSIFT(img2Gray, keypoints2, descriptors2);

    cout << "img1 keypoints: " << keypoints1.size() << endl;
    cout << "img2 keypoints: " << keypoints2.size() << endl;
    cout << "desc1 size: " << descriptors1.rows << " x " << descriptors1.cols << endl;
    cout << "desc2 size: " << descriptors2.rows << " x " << descriptors2.cols << endl;

    // 特征匹配
    vector<DMatch> matches12 = bruteForceMatchRatioTest(descriptors1, descriptors2);
    cout << "matches12 size: " << matches12.size() << endl;

    // 匹配过滤

    vector<DMatch> matches = matches12;
    vector<DMatch> gms_matches = gmsFilter(
        img1.size(),
        img2.size(),
        keypoints1,
        keypoints2,
        matches,
        GMS_GRID_ROWS,
        GMS_GRID_COLS,
        GMS_SUPPORT_THR,
        GMS_RATIO_THR
    );
    cout << "gms_matches size: " << gms_matches.size() << endl;

    // 筛选前 k 个匹配点
    sort(gms_matches.begin(), gms_matches.end(), cmpMatch);
    vector<DMatch> goodMatches;
    int numToDraw = min((int)gms_matches.size(), DRAW_MAX_MATCHES);
    for (int i = 0; i < numToDraw; i++) {
        goodMatches.push_back(gms_matches[i]);
    }

    // 绘制特征匹配图

    Mat img_match;
    drawMatches(img1, keypoints1, img2, keypoints2, gms_matches, img_match);
    imshow("GMS Matches", img_match);
    waitKey(0);

    return 0;
}
