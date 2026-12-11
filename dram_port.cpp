// DRAM read through an explicit GDDR endpoint (subchannel tile), on the kernel's NoC. Companion of dram_bw.cpp.
// Compile-time args: MODE (0 = bandwidth: DEPTH 16 KB trid reads in flight for `duration` cycles;
//                          1 = probe: read pages 0..3 and 256..259 of this core's bank slice, XOR every word of each
//                              group of 4 pages; also dump both NoCs' bank-table coordinates for all 8 banks),
//                    DEPTH.
// Runtime args: buffer address, bank, first page, page count, duration lo, duration hi, stats address,
//               ep_x, ep_y (0, 0 = the bank table's endpoint for this NoC, as get_noc_addr_from_bank_id gives it).
// The raw address keeps the bank-local offset that get_noc_addr_from_bank_id computes and replaces only the x / y.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t DEPTH = get_compile_time_arg_val(1);
constexpr uint32_t PAGE = 16384;
constexpr uint32_t SLOTS = DEPTH + 1;
constexpr uint64_t LOCAL_MASK = (1ULL << NOC_ADDR_LOCAL_BITS) - 1;

void kernel_main() {
    const uint32_t buf_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint64_t duration = get_arg_val<uint32_t>(4) | (uint64_t)get_arg_val<uint32_t>(5) << 32;
    const uint32_t stats = get_arg_val<uint32_t>(6);
    const uint32_t ep_x = get_arg_val<uint32_t>(7), ep_y = get_arg_val<uint32_t>(8);
    const uint32_t l1 = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats);

    uint64_t base = get_noc_addr_from_bank_id<true>(bank, buf_addr);  // this kernel's NoC
    if (ep_x) base = NOC_XY_ADDR(ep_x, ep_y, base & LOCAL_MASK);

    if constexpr (MODE == 1) {
        for (uint32_t g = 0; g < 2; g++) {
            const uint32_t p0 = first + g * 256;
            for (uint32_t k = 0; k < 4; k++) noc_async_read(base + (uint64_t)(p0 + k) * PAGE, l1 + k * PAGE, PAGE);
            noc_async_read_barrier();
            uint32_t x = 0;
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            for (uint32_t i = 0; i < 4 * PAGE / 4; i++) x ^= w[i];
            st[g] = x;
        }
        for (uint32_t b = 0; b < 8; b++)
            for (uint32_t n = 0; n < 2; n++) {
                const uint64_t a = get_noc_addr_from_bank_id<true>(b, buf_addr, n);
                st[2 + 2 * b + n] = (uint32_t)(a >> NOC_ADDR_LOCAL_BITS);  // x | y << 6
            }
        return;
    }

    noc_async_read_one_packet_set_state<true>(base, PAGE, 0);
    uint32_t page = 0, moved = 0, issued = 0;
    const uint64_t t0 = get_timestamp();
    uint64_t now = t0;
    while (true) {
        while (issued - moved < DEPTH) {
            const uint32_t s = issued % SLOTS;
            noc_async_read_set_trid(s + 1);
            noc_async_read_one_packet_with_state_with_trid(base, (first + page) * PAGE, l1 + s * PAGE, s + 1);
            page = page + 1 == count ? 0 : page + 1;
            issued++;
        }
        noc_async_read_barrier_with_trid(moved % SLOTS + 1);
        moved++;
        now = get_timestamp();
        if (now - t0 >= duration) break;
    }
    while (moved < issued) noc_async_read_barrier_with_trid(moved++ % SLOTS + 1);
    now = get_timestamp();
    const uint64_t dt = now - t0;
    st[0] = (uint32_t)dt;
    st[1] = (uint32_t)(dt >> 32);
    st[2] = moved;
}
