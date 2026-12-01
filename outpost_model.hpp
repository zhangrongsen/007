#pragma once

// 自定义高精度PI，彻底摆脱系统M_PI的宏依赖问题
#define PI 3.14159265358979323846

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <string>
#include <deque>
#include <cmath>

// ===================== 相机参数 =====================
inline const cv::Mat CAM_K = (cv::Mat_<double>(3,3) <<
    1781.053454, 0, 510.5751561,
    0, 1781.686873, 472.9735763,
    0, 0, 1
);
inline const cv::Mat CAM_D = (cv::Mat_<double>(1,5) <<
    -0.04420740074, -0.1081537096,
    -0.0006506219039, 0.0002357380215, 0.466737247
);

// ===================== 装甲板几何 =====================
constexpr double PLATE_W = 0.135;
constexpr double PLATE_H = 0.056;
inline const std::vector<cv::Point3d> PLATE_MODEL_3D = {
    cv::Point3d(-PLATE_W/2, -PLATE_H/2, 0.0),
    cv::Point3d( PLATE_W/2, -PLATE_H/2, 0.0),
    cv::Point3d( PLATE_W/2,  PLATE_H/2, 0.0),
    cv::Point3d(-PLATE_W/2,  PLATE_H/2, 0.0)
};

// ===================== 前哨站几何 =====================
constexpr double ROT_RADIUS = 0.275;
constexpr double AXIAL_OFFSET_MINUS = -0.102;
constexpr double AXIAL_OFFSET_MID   =  0.000;
constexpr double AXIAL_OFFSET_PLUS  = +0.102;
// 用自定义PI计算，彻底解决初始化问题
constexpr double DELTA_2PI3 = 2.0 * PI / 3.0;

// 板号枚举
enum class PlateID {
    UNKNOWN = -1,
    MINUS   = 0,
    MIDDLE  = 1,
    PLUS    = 2
};
inline std::string plateIdToString(PlateID id) {
    switch(id) {
        case PlateID::MINUS:  return "minus";
        case PlateID::MIDDLE: return "middle";
        case PlateID::PLUS:   return "plus";
        default:              return "unknown";
    }
}

// 状态枚举
enum class StateStatus {
    VALID,
    INITIALIZING,
    NO_OBSERVATION,
    ASSOCIATION_UNCERTAIN,
    MASKED
};
inline std::string statusToString(StateStatus s) {
    switch(s) {
        case StateStatus::VALID:                 return "valid";
        case StateStatus::INITIALIZING:          return "initializing";
        case StateStatus::NO_OBSERVATION:        return "no_observation";
        case StateStatus::ASSOCIATION_UNCERTAIN: return "association_uncertain";
        case StateStatus::MASKED:                return "masked";
        default:                                 return "unknown";
    }
}

// ===================== 数据结构体 =====================
struct ArmorObservation {
    int frame_id = -1;
    double time_s = 0.0;
    int candidate_id = -1;
    cv::Point2d corners[4];
    cv::Point2d center_px;

    PlateID plate_id = PlateID::UNKNOWN;
    bool pnp_valid = false;
    Eigen::Vector3d tvec = Eigen::Vector3d::Zero();
    double reproj_err_px = 0.0;
    double distance_raw = 0.0;

    bool used_for_state = false;
    bool used_for_filter = false;
    double distance_filtered = NAN;
    std::string reason;
};

struct OutpostState {
    int frame_id = -1;
    double time_s = 0.0;
    StateStatus status = StateStatus::NO_OBSERVATION;
    int segment_id = -1;
    PlateID primary_plate = PlateID::UNKNOWN;

    Eigen::Vector3d rotation_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d rotation_axis = Eigen::Vector3d::UnitZ();
    double theta_rad = NAN;
    double omega_rad_s = NAN;
};

struct FitRecord {
    double t;
    Eigen::Vector3d pos;
    PlateID pid;
};

struct PhaseMapping {
    double delta[3];
    std::string name;
    double rmse = 1e9;
    int obs_count = 0;
};
