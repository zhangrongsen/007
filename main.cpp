#include <opencv2/opencv.hpp>
#include "outpost_estimator.hpp"
#include "armor_detector.hpp"
#include <iostream>
#include <cstdio>
#include <map>

int main()
{
    std::cout << "==== 前哨站旋转状态估计程序启动 ====" << std::endl;
    cv::VideoCapture cap(R"(D:/opencv007/outpost.avi)");
    if (!cap.isOpened())
    {
        std::cerr << "【错误】视频打开失败！检查路径！" << std::endl;
        std::cin.get();
        return -1;
    }
    std::cout << "视频打开成功！" << std::endl;
    double fps = cap.get(cv::CAP_PROP_FPS);
    double width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    double height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    std::cout << "视频FPS:" << fps << " 分辨率:" << width << "x" << height << std::endl;

    cv::Mat K = (cv::Mat_<double>(3,3) <<
        1200, 0, 320,
        0, 1200, 240,
        0, 0, 1);
    cv::Mat dist = cv::Mat::zeros(5,1,CV_64F);

    ArmorDetector detector;
    OutpostEstimator estimator;

    double dt = 1.0 / fps;
    double time = 0.0;
    int frame_cnt = 0;
    cv::Mat frame;
    cv::namedWindow("outpost viewer", cv::WINDOW_NORMAL);

    while (cap.read(frame))
    {
        frame_cnt++;
        cv::Mat draw = frame.clone();
        std::cout << "帧号: " << frame_cnt << " 时间: " << time << "s" << std::endl;

        auto obs_list = detector.detect(frame, K, dist, time);
        estimator.update(time, obs_list);
        auto state = estimator.getState();

        for (auto &obs : obs_list)
        {
            double dist_raw = obs.tvec.norm();
            double dist_filt = dist_raw;
            if (obs.plate_id != PlateID::UNKNOWN)
            {
                // 直接读取estimator内部公共OneDimKF结果，不再新建滤波器
                dist_filt = estimator.getFilteredDist(obs.plate_id);
                std::printf("板ID:%d | 原始距离:%.3f m | 滤波后距离:%.3f m\n",
                    (int)obs.plate_id, dist_raw, dist_filt);
            }

            std::vector<cv::Point3d> p{cv::Point3d(obs.tvec.x(), obs.tvec.y(), obs.tvec.z())};
            std::vector<cv::Point2d> proj;
            cv::projectPoints(p, cv::Mat::zeros(3,1,CV_64F), cv::Mat::zeros(3,1,CV_64F), K, dist, proj);
            cv::circle(draw, proj[0], 4, cv::Scalar(255, 0, 0), 2);

            char buf_raw[128], buf_filt[128];
            snprintf(buf_raw, sizeof(buf_raw), "raw:%.3f", dist_raw);
            snprintf(buf_filt, sizeof(buf_filt), "filt:%.3f", dist_filt);
            cv::putText(draw, buf_raw, cv::Point(proj[0].x + 12, proj[0].y - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 0, 0), 1);
            cv::putText(draw, buf_filt, cv::Point(proj[0].x + 12, proj[0].y + 14),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 210, 210), 1);
        }

        if (state.status == StateStatus::VALID)
        {
            std::vector<cv::Point3d> center_pt{
                cv::Point3d(state.rotation_center.x(), state.rotation_center.y(), state.rotation_center.z())
            };
            std::vector<cv::Point2d> proj_center;
            cv::projectPoints(center_pt, cv::Mat::zeros(3,1,CV_64F), cv::Mat::zeros(3,1,CV_64F), K, dist, proj_center);
            cv::circle(draw, proj_center[0], 6, cv::Scalar(0, 0, 255), 2);
            char buf[256];
            snprintf(buf, sizeof(buf), "theta:%.2f rad  w:%.2f rad/s", state.theta_rad, state.omega_rad_s);
            cv::putText(draw, buf, cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,0), 2);
        }
        else if (state.status == StateStatus::INITIALIZING)
        {
            cv::putText(draw, "INITIALIZING", cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,128,255), 2);
        }
        else
        {
            cv::putText(draw, "NO_OBSERVATION", cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(128,128,128), 2);
        }

        cv::imshow("outpost viewer", draw);
        int key = cv::waitKey(20);
        if (key == 'q' || key == 27)
        {
            break;
        }
        time += dt;
    }

    std::cout << "\n视频读取结束，总帧数：" << frame_cnt << std::endl;
    cap.release();
    cv::destroyAllWindows();
    std::cin.get();
    return 0;
}
