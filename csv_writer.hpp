#pragma once
#include <fstream>

namespace CsvWriter
{
    // 为filter_test输出csv写入表头
    inline void writeFilterTestHeader(std::ofstream& f)
    {
        // 列：帧序号,时间t[s],真值ref[m],观测obs[m],滤波输出filtered[m]
        f << "n,t,ref,obs,filtered\n";
    }
}
