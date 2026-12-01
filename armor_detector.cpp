#include "armor_detector.hpp"

std::vector<Light> ArmorDetector::findLights(const cv::Mat &src)
{
    std::vector<Light> res;
    cv::Mat hsv;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
    cv::Mat mask;
    // 红色灯条HSV阈值，可根据现场画面调整
    cv::inRange(hsv, cv::Scalar(0, 120, 120), cv::Scalar(10, 255, 255), mask);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (auto &cnt : contours)
    {
        if (cv::contourArea(cnt) < 10)
            continue;
        cv::RotatedRect r = cv::minAreaRect(cnt);
        Light l;
        l.rect = r;
        l.center = r.center;
        l.angle = r.angle;
        res.push_back(l);
    }
    return res;
}

std::vector<ArmorObservation> ArmorDetector::matchArmor(const std::vector<Light> &lights,
        const cv::Mat &K, const cv::Mat &dist_coeff, double t)
{
    std::vector<ArmorObservation> obs;
    if (lights.size() < 2)
        return obs;

    for (int i = 0; i < (int)lights.size(); i++)
    {
        for (int j = i + 1; j < (int)lights.size(); j++)
        {
            Light l1 = lights[i];
            Light l2 = lights[j];
            float dy = fabs(l1.center.y - l2.center.y);
            float dx = fabs(l1.center.x - l2.center.x);
            // 配对筛选条件：高度不能差太大，水平要有间距
            if (dy > 25 || dx < 15)
                continue;

            // OpenCV4 RotatedRect points 正确写法
            cv::Point2f pts1[4];
            l1.rect.points(pts1);
            cv::Point2f pts2[4];
            l2.rect.points(pts2);

            std::vector<cv::Point2f> img_pt;
            img_pt.push_back(pts1[1]);
            img_pt.push_back(pts2[2]);
            img_pt.push_back(pts2[3]);
            img_pt.push_back(pts1[0]);

            // 装甲板世界坐标（单位m）
            std::vector<cv::Point3f> world_pt;
            world_pt.emplace_back(-0.065f, -0.027f, 0.0f);
            world_pt.emplace_back( 0.065f, -0.027f, 0.0f);
            world_pt.emplace_back( 0.065f,  0.027f, 0.0f);
            world_pt.emplace_back(-0.065f,  0.027f, 0.0f);

            cv::Mat rvec, tvec;
            bool ok = cv::solvePnP(world_pt, img_pt, K, dist_coeff, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
            if (!ok)
                continue;

            ArmorObservation a{};
            a.time_s = t;
            a.tvec << tvec.at<double>(0,0), tvec.at<double>(1,0), tvec.at<double>(2,0);
            a.plate_id = PlateID::UNKNOWN;

            // 计算重投影误差 reproj_err_px
            std::vector<cv::Point2f> proj_pts;
            cv::projectPoints(world_pt, rvec, tvec, K, dist_coeff, proj_pts);
            double err_sum = 0.0;
            for (int p = 0; p < 4; p++)
            {
                double dx = proj_pts[p].x - img_pt[p].x;
                double dy = proj_pts[p].y - img_pt[p].y;
                err_sum += std::sqrt(dx*dx + dy*dy);
            }
            a.reproj_err_px = err_sum / 4.0;
            obs.push_back(a);
        }
    }
    return obs;
}

std::vector<ArmorObservation> ArmorDetector::detect(const cv::Mat &frame, const cv::Mat &K, const cv::Mat &dist_coeff, double t)
{
    auto lights = findLights(frame);
    return matchArmor(lights, K, dist_coeff, t);
}
