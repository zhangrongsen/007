#pragma once
#include <unsupported/Eigen/NumericalDiff>
#include "outpost_model.hpp"
#include "one_dim_kf.hpp"
#include <unsupported/Eigen/NonLinearOptimization>
#include <algorithm>
#include <deque>
#include <iostream>
#include <Eigen/Dense>
#include <cmath>

// Eigen LM 适配的残差计算函子
struct OutpostFunctor
{
    using Scalar = double;
    using InputType = Eigen::VectorXd;
    using ValueType = Eigen::VectorXd;
    using JacobianType = Eigen::MatrixXd;
    enum {
        InputsAtCompileTime = Eigen::Dynamic,
        ValuesAtCompileTime = Eigen::Dynamic
    };
    const std::deque<FitRecord>& history;
    const PhaseMapping& phase_map;
    OutpostFunctor(const std::deque<FitRecord>& hist, const PhaseMapping& map)
        : history(hist), phase_map(map) {}
    int values() const { return (int)history.size() * 3; }
    int inputs() const { return 8; }
    int operator()(const Eigen::VectorXd& params, Eigen::VectorXd& fvec) const
    {
        Eigen::Vector3d C(params[0], params[1], params[2]);
        Eigen::Vector3d axis(params[3], params[4], params[5]);
        axis.normalize();
        double theta0 = params[6];
        double omega = params[7];
        Eigen::Vector3d cam_x(1, 0, 0);
        Eigen::Vector3d cam_z(0, 0, 1);
        Eigen::Vector3d e0 = cam_x - axis * axis.dot(cam_x);
        if (e0.norm() < 1e-6)
        {
            e0 = cam_z - axis * axis.dot(cam_z);
        }
        e0.normalize();
        Eigen::Vector3d e90 = axis.cross(e0);
        for (int i = 0; i < (int)history.size(); i++)
        {
            const auto& rec = history[i];
            double theta = theta0 + omega * rec.t;
            double delta = phase_map.delta[(int)rec.pid];
            double phi = theta + delta;
            double cos_phi = std::cos(phi);
            double sin_phi = std::sin(phi);
            double h_i = 0.0;
            if (rec.pid == PlateID::MINUS)
            {
                h_i = AXIAL_OFFSET_MINUS;
            }
            else if (rec.pid == PlateID::PLUS)
            {
                h_i = AXIAL_OFFSET_PLUS;
            }
            Eigen::Vector3d pred = C + axis * h_i
                                + e0 * ROT_RADIUS * cos_phi
                                + e90 * ROT_RADIUS * sin_phi;
            fvec[i * 3 + 0] = pred.x() - rec.pos.x();
            fvec[i * 3 + 1] = pred.y() - rec.pos.y();
            fvec[i * 3 + 2] = pred.z() - rec.pos.z();
        }
        return 0;
    }
};

class OutpostEstimator
{
public:
    OutpostEstimator()
    {
        phase_maps[0].name = "MapA: minus=-2π/3, plus=+2π/3";
        phase_maps[0].delta[(int)PlateID::MINUS]  = -DELTA_2PI3;
        phase_maps[0].delta[(int)PlateID::MIDDLE] =  0.0;
        phase_maps[0].delta[(int)PlateID::PLUS]    = +DELTA_2PI3;
        phase_maps[1].name = "MapB: minus=+2π/3, plus=-2π/3";
        phase_maps[1].delta[(int)PlateID::MINUS]  = +DELTA_2PI3;
        phase_maps[1].delta[(int)PlateID::MIDDLE] =  0.0;
        phase_maps[1].delta[(int)PlateID::PLUS]   = -DELTA_2PI3;
    }
    void update(double time_s, const std::vector<ArmorObservation>& valid_obs)
    {
        current_time_ = time_s;
        if (valid_obs.empty())
        {
            state_.status = StateStatus::NO_OBSERVATION;
            return;
        }
        auto associated = associatePlates(valid_obs);
        // ========== 距离KF更新（按板号独立） ==========
        for (const auto& o : associated)
        {
            if(o.plate_id == PlateID::UNKNOWN) continue;
            double raw_dist = o.tvec.norm();
            int idx = static_cast<int>(o.plate_id);
            if (!kf_init[idx])
            {
                kf_dist[idx].init(raw_dist);
                kf_init[idx] = true;
            }
            else
            {
                kf_dist[idx].predict();
                kf_dist[idx].update(raw_dist);
            }
        }
        if (!map_selected_)
        {
            runDualMapFitting(associated);
            checkInitConditions();
        }
        else
        {
            runSingleMapFitting(associated);
            updateThetaAndOmega();
        }
        selectPrimaryPlate(associated);
    }
    const OutpostState& getState() const { return state_; }
    bool isMapSelected() const { return map_selected_; }
    const PhaseMapping& getSelectedMap() const { return phase_maps[selected_map_idx_]; }
    // 对外接口：获取指定板滤波后的距离
    double getFilteredDist(PlateID pid) const
    {
        int idx = static_cast<int>(pid);
        if(idx <0 || idx >=3 || !kf_init[idx]) return -1.0;
        return kf_dist[idx].x;
    }
private:
    std::vector<ArmorObservation> associatePlates(const std::vector<ArmorObservation>& obs)
    {
        std::vector<ArmorObservation> res = obs;
        if (!map_selected_)
        {
            Eigen::Vector3d c0(0,0,0);
            for(auto &o : res) c0 += o.tvec;
            if(!res.empty()) c0 /= (double)res.size();
            Eigen::Vector3d a0(0,0,1);
            const double thresh = 0.08;
            for (auto& o : res)
            {
                double proj = (o.tvec - c0).dot(a0);
                if (proj < -thresh)
                    o.plate_id = PlateID::MINUS;
                else if (proj > thresh)
                    o.plate_id = PlateID::PLUS;
                else
                    o.plate_id = PlateID::MIDDLE;
            }
        }
        else
        {
            Eigen::Vector3d a = state_.rotation_axis;
            double pred_theta = state_.theta_rad
                    + state_.omega_rad_s
                    * (current_time_ - state_.time_s);
            for (auto& o : res)
            {
                double proj = (o.tvec - state_.rotation_center).dot(a);
                PlateID pid_by_axis = PlateID::UNKNOWN;
                if (std::abs(proj - AXIAL_OFFSET_MINUS) < 0.05)
                {
                    pid_by_axis = PlateID::MINUS;
                }
                else if (std::abs(proj - AXIAL_OFFSET_MID) < 0.05)
                {
                    pid_by_axis = PlateID::MIDDLE;
                }
                else if (std::abs(proj - AXIAL_OFFSET_PLUS) < 0.05)
                {
                    pid_by_axis = PlateID::PLUS;
                }
                if (pid_by_axis == PlateID::UNKNOWN)
                {
                    o.plate_id = PlateID::UNKNOWN;
                    continue;
                }
                Eigen::Vector3d e0, e90;
                computeBasis(a, e0, e90);
                Eigen::Vector3d r = o.tvec - state_.rotation_center;
                r -= a * a.dot(a);
                double phi = std::atan2(r.dot(e90), r.dot(e0));
                double delta = phase_maps[selected_map_idx_].delta[(int)pid_by_axis];
                double theta_obs = phi - delta;
                theta_obs = normalizeAngle(theta_obs, pred_theta);
                o.plate_id = (std::abs(theta_obs - pred_theta) < 0.5)
                        ? pid_by_axis
                        : PlateID::UNKNOWN;
            }
        }
        return res;
    }
    void runDualMapFitting(const std::vector<ArmorObservation>& obs)
    {
        std::cout << "[runDualMapFitting] 输入观测数量: " << obs.size() << std::endl;
        for (const auto& o : obs)
        {
            if (o.plate_id == PlateID::UNKNOWN) continue;
            history_.push_back({ o.time_s, o.tvec, o.plate_id });
        }
        if (history_.size() > MAX_HISTORY)
        {
            history_.erase(history_.begin(),
                    history_.begin() + history_.size() - MAX_HISTORY);
        }
        int cnt[3] = {0,0,0};
        for(auto &h : history_)
        {
            cnt[(int)h.pid]++;
        }
        std::cout << "[history] size=" << history_.size()
                  << " MINUS:" << cnt[0]
                  << " MIDDLE:" << cnt[1]
                  << " PLUS:" << cnt[2] << std::endl;
        if (history_.size() < 5) return;
        using NumFunctor = Eigen::NumericalDiff<OutpostFunctor, Eigen::Central>;
        for (int m = 0; m < 2; m++)
        {
            Eigen::VectorXd params(8);
            params.setZero();
            for (const auto& rec : history_)
            {
                params.segment<3>(0) += rec.pos;
            }
            params.segment<3>(0) /= (double)history_.size();
            params[5] = 1.0;
            params[7] = 2.0;
            OutpostFunctor functor(history_, phase_maps[m]);
            NumFunctor num_functor(functor);
            Eigen::LevenbergMarquardt<NumFunctor> lm(num_functor);
            lm.parameters.maxfev = 100;
            lm.parameters.xtol = 1e-8;
            lm.parameters.ftol = 1e-8;
            lm.minimize(params);
            std::cout << "[LM map " << m << "] C: "
                      << params[0] << "," << params[1] << "," << params[2]
                      << " omega: " << params[7] << std::endl;
            for (int i = 0; i < 8; i++)
            {
                param_buffer_[m * 8 + i] = params[i];
            }
            Eigen::VectorXd fvec((int)history_.size() * 3);
            functor(params, fvec);
            phase_maps[m].rmse = std::sqrt(fvec.squaredNorm() / (double)history_.size());
            phase_maps[m].obs_count = (int)history_.size();
            std::cout << "[LM map " << m << "] rmse=" << phase_maps[m].rmse << std::endl;
        }
    }
    void runSingleMapFitting(const std::vector<ArmorObservation>& obs)
    {
        for (const auto& o : obs)
        {
            if (o.plate_id == PlateID::UNKNOWN) continue;
            history_.push_back({ o.time_s, o.tvec, o.plate_id });
        }
        if (history_.size() > MAX_HISTORY)
        {
            history_.pop_front();
        }
        const auto& map = phase_maps[selected_map_idx_];
        Eigen::VectorXd params(8);
        params.segment<3>(0) = state_.rotation_center;
        params.segment<3>(3) = state_.rotation_axis;
        params[6] = last_theta0_;
        params[7] = state_.omega_rad_s;
        using NumFunctor = Eigen::NumericalDiff<OutpostFunctor, Eigen::Central>;
        OutpostFunctor functor(history_, map);
        NumFunctor num_functor(functor);
        Eigen::LevenbergMarquardt<NumFunctor> lm(num_functor);
        lm.parameters.maxfev = 50;
        lm.minimize(params);
        Eigen::Vector3d axis = params.segment<3>(3).normalized();
        normalizeAxis(axis.data());
        state_.rotation_center = params.segment<3>(0);
        state_.rotation_axis = axis;
        last_theta0_ = params[6];
        last_t0_ = history_.front().t;
        state_.omega_rad_s = params[7];

        const double OMEGA_MIN = 0.5;
        const double OMEGA_MAX = 4.0;
        if(state_.omega_rad_s > OMEGA_MAX) state_.omega_rad_s = OMEGA_MAX;
        if(state_.omega_rad_s < OMEGA_MIN) state_.omega_rad_s = OMEGA_MIN;
    }
    void checkInitConditions()
    {
        int cnt[3] = { 0, 0, 0 };
        for (const auto& rec : history_)
        {
            cnt[(int)rec.pid]++;
        }
        if (cnt[1] < 5)
        {
            state_.status = StateStatus::INITIALIZING;
            return;
        }
        double t_span = history_.back().t - history_.front().t;
        if (t_span < 0.2)
        {
            state_.status = StateStatus::INITIALIZING;
            return;
        }
        double rmse_min = std::min(phase_maps[0].rmse, phase_maps[1].rmse);
        double rmse_max = std::max(phase_maps[0].rmse, phase_maps[1].rmse);
        if (rmse_min >= 0.9 * rmse_max)
        {
            selected_map_idx_ = 0;
        }
        else
        {
            selected_map_idx_ = (phase_maps[0].rmse < phase_maps[1].rmse) ? 0 : 1;
        }
        map_selected_ = true;
        int idx = selected_map_idx_ * 8;
        state_.rotation_center << param_buffer_[idx],
                param_buffer_[idx + 1],
                param_buffer_[idx + 2];
        state_.rotation_axis << param_buffer_[idx + 3],
                param_buffer_[idx + 4],
                param_buffer_[idx + 5];
        state_.rotation_axis.normalize();
        normalizeAxis(state_.rotation_axis.data());
        last_theta0_ = param_buffer_[idx + 6];
        state_.omega_rad_s = param_buffer_[idx + 7];

        const double OMEGA_MIN = 0.5;
        const double OMEGA_MAX = 4.0;
        if(state_.omega_rad_s > OMEGA_MAX) state_.omega_rad_s = OMEGA_MAX;
        if(state_.omega_rad_s < OMEGA_MIN) state_.omega_rad_s = OMEGA_MIN;

        last_t0_ = history_.front().t;
        state_.theta_rad = last_theta0_
                + state_.omega_rad_s
                * (current_time_ - last_t0_);
        state_.theta_rad = std::fmod(state_.theta_rad, 2.0 * PI);
        if (state_.theta_rad >= PI) state_.theta_rad -= 2.0 * PI;
        if (state_.theta_rad < -PI) state_.theta_rad += 2.0 * PI;
        state_.segment_id = 0;
        state_.status = StateStatus::VALID;
        state_.time_s = current_time_;
    }
    void updateThetaAndOmega()
    {
        double raw_theta = last_theta0_
                + state_.omega_rad_s
                * (current_time_ - last_t0_);
        if (!std::isnan(last_theta_))
        {
            double diff = raw_theta - last_theta_;
            while (diff >  PI) diff -= 2.0 * PI;
            while (diff < -PI) diff += 2.0 * PI;
            state_.theta_rad = last_theta_ + diff;
        }
        else
        {
            state_.theta_rad = raw_theta;
        }
        last_theta_ = state_.theta_rad;
        state_.status = StateStatus::VALID;
        state_.time_s = current_time_;
    }
    void selectPrimaryPlate(const std::vector<ArmorObservation>& obs)
    {
        double min_err = 1e9;
        PlateID best = PlateID::UNKNOWN;
        for (const auto& o : obs)
        {
            if (o.plate_id == PlateID::UNKNOWN) continue;
            if (o.reproj_err_px < min_err)
            {
                min_err = o.reproj_err_px;
                best = o.plate_id;
            }
        }
        state_.primary_plate = best;
    }

    void normalizeAxis(double* axis)
    {
        if (std::abs(axis[1]) > 1e-6)
        {
            if (axis[1] > 0)
            {
                axis[0] *= -1;
                axis[1] *= -1;
                axis[2] *= -1;
            }
        }
        else if (std::abs(axis[0]) > 1e-6)
        {
            if (axis[0] > 0)
            {
                axis[0] *= -1;
                axis[1] *= -1;
                axis[2] *= -1;
            }
        }
        else
        {
            if (axis[2] > 0)
            {
                axis[0] *= -1;
                axis[1] *= -1;
                axis[2] *= -1;
            }
        }
    }

    void computeBasis(const Eigen::Vector3d& a,
                      Eigen::Vector3d& e0,
                      Eigen::Vector3d& e90) const
    {
        Eigen::Vector3d cam_x(1, 0, 0);
        e0 = cam_x - a * a.dot(cam_x);
        if (e0.norm() < 1e-6)
        {
            Eigen::Vector3d cam_z(0, 0, 1);
            e0 = cam_z - a * a.dot(cam_z);
        }
        e0.normalize();
        e90 = a.cross(e0);
    }

    static double normalizeAngle(double angle, double ref)
    {
        double diff = angle - ref;
        while (diff >  PI) diff -= 2.0 * PI;
        while (diff < -PI) diff += 2.0 * PI;
        return ref + diff;
    }

    OutpostState state_;
    double current_time_ = 0.0;
    std::deque<FitRecord> history_;
    static constexpr int MAX_HISTORY = 300;
    bool map_selected_ = false;
    int selected_map_idx_ = 0;
    PhaseMapping phase_maps[2];
    double param_buffer_[16] = { 0 };
    double last_theta_ = NAN;
    double last_theta0_ = 0.0;
    double last_t0_ = 0.0;

    // 三块板独立卡尔曼，现在使用公共头OneDimKF
    OneDimKF kf_dist[3];
    bool kf_init[3] = {false, false, false};
};
