#include <sycl/sycl.hpp>
#include <cstdio>
int main() {
    sycl::queue q;
    auto d = q.get_device();
    std::printf("device=%s\n", d.get_info<sycl::info::device::name>().c_str());
    try {
        auto cs = d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        for (auto& c : cs) {
            std::printf("max_m=%zu max_n=%zu max_k=%zu m=%zu n=%zu k=%zu atype=%d btype=%d ctype=%d dtype=%d\n",
                        c.max_msize, c.max_nsize, c.max_ksize, c.msize, c.nsize, c.ksize,
                        (int)c.atype, (int)c.btype, (int)c.ctype, (int)c.dtype);
        }
        std::printf("count=%zu\n", cs.size());
    } catch (std::exception& e) {
        std::printf("matrix_combinations unavailable: %s\n", e.what());
    }
    return 0;
}
