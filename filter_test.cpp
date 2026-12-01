#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>   // 修复 std::to_string
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <cmath>
#include "distance_filter.hpp"
#include "csv_writer.hpp"

int main() {
    std::ofstream f("filter_test.csv");
    CsvWriter::writeFilterTestHeader(f);

    DistanceFilter filter;

    double mae1 = 0, mae2 = 0;
    double err_150_raw = 0, err_150_filt = 0;
    int step_delay = -1;
    int consecutive = 0;

    for(int n = 0; n <= 600; n++) {
        double t = n / 100.0;
        double ref = (n < 200) ? 2.50 : 3.00;
        double obs = ref + 0.02*sin(6*M_PI*t) + 0.01*sin(34*M_PI*t);

        if(n == 150) {
            obs += 0.40;
        }

        double filtered = filter.feed(t, obs);

        f << n << "," << std::fixed << std::setprecision(9)
          << t << "," << ref << "," << obs << "," << filtered << "\n";

        if(n < 100) {
            mae1 += std::abs(filtered - ref);
        }
        if(n >= 300 && n < 400) {
            mae2 += std::abs(filtered - ref);
        }

        if(n == 150) {
            err_150_raw = std::abs(obs - ref);
            err_150_filt = std::abs(filtered - ref);
        }

        if(n >= 200) {
            if(std::abs(filtered - 3.00) <= 0.05) {
                consecutive++;
                if(consecutive >= 3 && step_delay == -1) {
                    step_delay = n - 2;
                }
            } else {
                consecutive = 0;
            }
        }
    }

    f.close();

    mae1 /= 100.0;
    mae2 /= 100.0;
    double delay_s = (step_delay == -1) ? -1 : (step_delay - 200) / 100.0;

    std::cout << "=== Filter Test Results ===" << std::endl;
    std::cout << "MAE (0-99):     " << mae1 << " m" << std::endl;
    std::cout << "MAE (300-399):  " << mae2 << " m" << std::endl;
    std::cout << "Error at n=150 (raw): " << err_150_raw << " m" << std::endl;
    std::cout << "Error at n=150 (filt):" << err_150_filt << " m" << std::endl;

    if(delay_s < 0)
    {
        std::cout << "Step delay: 未达到" << std::endl;
    }
    else
    {
        std::cout << "Step delay: " << std::to_string(delay_s) << "s" << std::endl;
    }

    return 0;
}
