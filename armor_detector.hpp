#pragma once
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include "outpost_model.hpp"

struct Light
{
    cv::RotatedRect rect;
    cv::Point2f center;
    float angle;
};

class ArmorDetector
{
public:
    std::vector<ArmorObservation> detect(const cv::Mat &frame, const cv::Mat &K, const cv::Mat &dist_coeff, double t);
private:
    std::vector<Light> findLights(const cv::Mat &src);
    std::vector<ArmorObservation> matchArmor(const std::vector<Light> &lights,
                                             const cv::Mat &K, const cv::Mat &dist_coeff, double t);
    std::vector<Eigen::Vector3d> armor_world_points;
};
