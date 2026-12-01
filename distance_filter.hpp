#pragma once
#include "one_dim_kf.hpp"
#include <cmath>

// 带时间戳封装，**仅用于filter.cpp仿真测试，不进主程序**
class DistanceFilter
{
private:
    OneDimKF kf;
    double last_t = NAN;
public:
    // feed(时间,观测值)
    double feed(double t, double obs)
    {
        if(std::isnan(last_t))
        {
            kf.init(obs);
            last_t = t;
            return obs;
        }
        kf.predict();
        last_t = t;
        return kf.update(obs);
    }
};
