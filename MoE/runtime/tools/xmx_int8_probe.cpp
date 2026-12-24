#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <algorithm>
namespace mx = sycl::ext::oneapi::experimental::matrix;
int main() {
    sycl::queue q;
    constexpr int M = 8, N = 8, K = 32;
    std::vector<int8_t> ha(M * K), hb(K * N);
    for (int i = 0; i < M * K; ++i) ha[i] = (int8_t)((i % 7) - 3);
    for (int i = 0; i < K * N; ++i) hb[i] = (int8_t)((i % 5) - 2);
    int8_t* da = sycl::malloc_shared<int8_t>(M * K, q);
    int8_t* db = sycl::malloc_shared<int8_t>(K * N, q);
    int32_t* dc = sycl::malloc_shared<int32_t>(M * N, q);
    for (int i = 0; i < M * K; ++i) da[i] = ha[i];
    for (int i = 0; i < K * N; ++i) db[i] = hb[i];
    for (int i = 0; i < M * N; ++i) dc[i] = -999999;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(8), sycl::range<1>(8)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(8), sycl::reqd_sub_group_size(8)]] {
        auto sg = it.get_sub_group();
        using A = mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, M, K, mx::layout::row_major>;
        using B = mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, K, N, mx::layout::row_major>;
        using C = mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, M, N>;
        A a; B b; C c;
        mx::joint_matrix_fill(sg, c, 0);
        auto ap = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(da);
        auto bp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(db);
        mx::joint_matrix_load(sg, a, ap, K);
        mx::joint_matrix_load(sg, b, bp, N);
        mx::joint_matrix_mad(sg, c, a, b, c);
        auto cp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dc);
        mx::joint_matrix_store(sg, c, cp, N, mx::layout::row_major);
    }).wait();
    int maxerr = 0;
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
        int ref = 0;
        for (int k = 0; k < K; ++k) ref += int(ha[i * K + k]) * int(hb[k * N + j]);
        maxerr = std::max(maxerr, std::abs(ref - dc[i * N + j]));
    }
    std::printf("xmx_int8_8x8x32 maxerr=%d c0=%d\n", maxerr, (int)dc[0]);
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
    return maxerr > 0;
}
