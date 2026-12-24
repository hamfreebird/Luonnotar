#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v);
        auto dev = q.get_device();
        std::printf("device=%s\n", dev.get_info<sycl::info::device::name>().c_str());
        std::printf("vendor=%s\n", dev.get_info<sycl::info::device::vendor>().c_str());
        std::printf("global_mem=%llu\n", static_cast<unsigned long long>(dev.get_info<sycl::info::device::global_mem_size>()));
        std::vector<int> host(256);
        for (int i = 0; i < 256; ++i) host[i] = i;
        int* d = sycl::malloc_device<int>(256, q);
        q.memcpy(d, host.data(), 256 * sizeof(int)).wait();
        q.parallel_for(sycl::range<1>(256), [=](sycl::id<1> i) { d[i] = d[i] * 2 + 1; }).wait();
        q.memcpy(host.data(), d, 256 * sizeof(int)).wait();
        sycl::free(d, q);
        std::printf("check=%d\n", host[7]);
        return host[7] == 15 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sycl error: %s\n", e.what());
        return 1;
    }
}
