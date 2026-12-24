#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
namespace mx = sycl::ext::oneapi::experimental::matrix;
int main() {
    sycl::queue q;
    constexpr int M = 8, N = 8, K = 768, TK = 16;
    std::vector<sycl::half> ha(M * K), hb(K * N);
    for (int i = 0; i < M * K; ++i) ha[i] = sycl::half((i % 5) - 2);
    for (int i = 0; i < K * N; ++i) hb[i] = sycl::half((i % 7) - 3);
    sycl::half* da = sycl::malloc_shared<sycl::half>(M * K, q);
    sycl::half* db = sycl::malloc_shared<sycl::half>(K * N, q);
    float* dc = sycl::malloc_shared<float>(M * N, q);
    for (int i = 0; i < M * K; ++i) da[i] = ha[i];
    for (int i = 0; i < K * N; ++i) db[i] = hb[i];
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(8), sycl::range<1>(8)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(8), sycl::reqd_sub_group_size(8)]] {
        auto sg = it.get_sub_group();
        using A = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, M, TK, mx::layout::row_major>;
        using B = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, N, mx::layout::row_major>;
        using C = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, M, N>;
        C c; mx::joint_matrix_fill(sg, c, 0.0f);
        auto ap = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(da);
        auto bp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(db);
        for (int k0 = 0; k0 < K; k0 += TK) {
            A a; B b;
            mx::joint_matrix_load(sg, a, ap + k0, K);
            mx::joint_matrix_load(sg, b, bp + k0 * N, N);
            mx::joint_matrix_mad(sg, c, a, b, c);
        }
        auto cp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dc);
        mx::joint_matrix_store(sg, c, cp, N, mx::layout::row_major);
    }).wait();
    float maxerr = 0.0f;
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
        float ref = 0.0f;
        for (int k = 0; k < K; ++k) ref += float(ha[i * K + k]) * float(hb[k * N + j]);
        maxerr = std::max(maxerr, std::fabs(ref - dc[i * N + j]));
    }
    std::printf("xmx_fp16_kloop_8x8x768 maxerr=%g c0=%g\n", maxerr, dc[0]);
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
    return maxerr > 1e-2f;
}
