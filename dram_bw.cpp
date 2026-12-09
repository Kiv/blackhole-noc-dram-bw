// DRAM <-> L1 streaming bandwidth kernel (one data-movement RISC per core).
// Compile-time args: WRITE (0 = DRAM->L1 read, 1 = L1->DRAM write, 2 = per runtime arg 8: 0 read, 1 write,
//                    2 alternate read/write every transfer; plain API only), DEPTH (16 KB transfers in flight),
//                    TRID (0 = plain noc_async_read/write + barrier per DEPTH batch, 1 = rolling window of
//                    DEPTH transaction ids, each slot waited with *_barrier_with_trid).
// Runtime args: buffer address, DRAM bank id, first page, page count (this core's disjoint slice of the bank),
//               duration in timestamp cycles (low word; arg 9 = high word), VC for reads, stats address in L1
//               (3 words written there),
//               interleave (0 = every transfer goes to `bank`; 1 = transfer k goes to bank (bank + k) % 8).
// The core loops over its slice until `duration` cycles have elapsed, then records cycles and pages moved.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t WRITE = get_compile_time_arg_val(0);
constexpr uint32_t DEPTH = get_compile_time_arg_val(1);
constexpr uint32_t TRID = get_compile_time_arg_val(2);
constexpr uint32_t PAGE = 16384;
constexpr uint32_t SLOTS = DEPTH + 1;  // L1 buffers; the slot being issued is never one still in flight

void kernel_main() {
    const uint32_t buf_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint64_t duration = get_arg_val<uint32_t>(4) | (uint64_t)get_arg_val<uint32_t>(9) << 32;
    const uint32_t vc = get_arg_val<uint32_t>(5);
    const uint32_t stats = get_arg_val<uint32_t>(6);
    const uint32_t interleave = get_arg_val<uint32_t>(7);
    const uint32_t op = WRITE == 2 ? get_arg_val<uint32_t>(8) : WRITE;
    const uint32_t l1 = get_write_ptr(0);

    uint64_t base = get_noc_addr_from_bank_id<true>(bank, buf_addr);  // this kernel's NoC (noc_index)
    if constexpr (TRID && !WRITE) noc_async_read_one_packet_set_state<true>(base, PAGE, vc);
    uint32_t b = bank;
    auto next_bank = [&]() {  // interleave: rotate the destination bank every transfer
        if (!interleave) return;
        b = (b + 1) & 7;
        base = get_noc_addr_from_bank_id<true>(b, buf_addr);
        if constexpr (TRID && !WRITE) noc_async_read_one_packet_set_state<true>(base, PAGE, vc);
    };

    uint32_t page = 0, moved = 0;
    const uint64_t t0 = get_timestamp();
    uint64_t now = t0;
    if constexpr (!TRID) {
        while (now - t0 < duration) {
            for (uint32_t k = 0; k < DEPTH; k++) {
                const uint64_t dram = base + (uint64_t)(first + page) * PAGE;
                if (op == 1 || (op == 2 && (k & 1))) noc_async_write(l1 + k * PAGE, dram, PAGE);
                else noc_async_read(dram, l1 + k * PAGE, PAGE);
                page = page + 1 == count ? 0 : page + 1;
                next_bank();
            }
            if (op != 0) noc_async_write_barrier();
            if (op != 1) noc_async_read_barrier();
            moved += DEPTH;
            now = get_timestamp();
        }
    } else {
        uint32_t issued = 0;
        while (true) {
            // keep DEPTH transfers in flight; trid = slot + 1
            while (issued - moved < DEPTH) {
                const uint32_t s = issued % SLOTS;
                const uint32_t off = (first + page) * PAGE;
                if constexpr (WRITE) {
                    noc_async_write_one_packet_with_trid(l1 + s * PAGE, base + off, PAGE, s + 1);
                } else {
                    noc_async_read_set_trid(s + 1);
                    noc_async_read_one_packet_with_state_with_trid(base, off, l1 + s * PAGE, s + 1);
                }
                page = page + 1 == count ? 0 : page + 1;
                next_bank();
                issued++;
            }
            const uint32_t s = moved % SLOTS;
            if constexpr (WRITE) noc_async_write_barrier_with_trid(s + 1);
            else noc_async_read_barrier_with_trid(s + 1);
            moved++;
            now = get_timestamp();
            if (now - t0 >= duration) break;
        }
        while (moved < issued) {  // drain
            const uint32_t s = moved % SLOTS;
            if constexpr (WRITE) noc_async_write_barrier_with_trid(s + 1);
            else noc_async_read_barrier_with_trid(s + 1);
            moved++;
        }
        now = get_timestamp();
    }
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats);
    const uint64_t dt = now - t0;
    st[0] = (uint32_t)dt;
    st[1] = (uint32_t)(dt >> 32);
    st[2] = moved;
}
