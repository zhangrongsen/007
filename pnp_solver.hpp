#pragma once
#include"outpost_model.hpp"

class PnPSolver {
public:
    // 输入4个原图像素角点，输出位姿与重投影误差
    static bool solve(const std::vector<cv::Point2d>& img_pts,
                      Eigen::Vector3d& tvec,
                      double& reproj_err_px)
    {
        if(img_pts.size() != 4) return false;
        cv::Mat rvec, tvec_cv;

        // IPPE 算法：四点PnP最快最稳的方案
        bool ok = cv::solvePnP(
            PLATE_MODEL_3D, img_pts, CAM_K, CAM_D,
            rvec, tvec_cv, false, cv::SOLVEPNP_IPPE
        );
        if(!ok) return false;

        tvec << tvec_cv.at<double>(0),
                tvec_cv.at<double>(1),
                tvec_cv.at<double>(2);
        if(tvec.z() < 0.01) return false; // 深度必须为正

        // 计算重投影误差
        std::vector<cv::Point2d> proj_pts;
        cv::projectPoints(PLATE_MODEL_3D, rvec, tvec_cv, CAM_K, CAM_D, proj_pts);
        double err_sum = 0.0;
        for(int i=0; i<4; i++) {
            err_sum += cv::norm(proj_pts[i] - img_pts[i]);
        }
        reproj_err_px = err_sum / 4.0;
        return true;
    }

    // 质量筛选规则（可在说明文档标注阈值）
    static bool qualityCheck(double reproj_err, double tz) {
        constexpr double MAX_REPROJ = 2.5;  // px
        constexpr double MIN_DEPTH  = 0.3;  // m
        constexpr double MAX_DEPTH  = 8.0;  // m
        return reproj_err <= MAX_REPROJ && tz >= MIN_DEPTH && tz <= MAX_DEPTH;
    }
};
