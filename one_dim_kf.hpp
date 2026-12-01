#pragma once
// 底层一维静态卡尔曼，全局唯一实现
struct OneDimKF
{
    double x;   // 状态：距离
    double P;   // 协方差
    double Q;   // 过程噪声
    double R;   // 观测噪声

    // 默认参数，可以在这里填filter_test仿真调好的Q/R
    OneDimKF()
        : x(0.0), P(1.0), Q(1e-4), R(0.01)
    {}

    OneDimKF(double q, double r)
        : x(0.0), P(1.0), Q(q), R(r)
    {}

    void init(double z0)
    {
        x = z0;
        P = 0.1;
    }

    void predict()
    {
        P = P + Q;
    }

    double update(double z)
    {
        double K = P / (P + R);
        x = x + K * (z - x);
        P = (1.0 - K) * P;
        return x;
    }
};
