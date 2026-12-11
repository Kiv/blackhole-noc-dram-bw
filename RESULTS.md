# Full results: DRAM bandwidth by NoC, RISC, placement and depth (p150b)

A self-contained microbenchmark: one ttnn host script (`dram_bw.py`) and one dataflow kernel (`dram_bw.cpp`),
using only the public tt-metal / ttnn API (`ttnn.generic_op`, `noc_async_read/write`, the transaction-id variants).

## Run

    python3 dram_bw.py            # the bandwidth matrix, 1 s per cell (~3 min, 160 cells)
    python3 dram_bw.py stress     # concurrent bulk DRAM reads + writes, 10 s per case (~1 min)

Needs `tt-smi` on PATH (AICLK and version capture). Results also go to `dram_bw_results.json`.

## What it measures

A 32 MB uint32 buffer, width-sharded over the 8 DRAM banks (4 MB per bank). Each participating worker core
moves 16 KB transfers between its own disjoint slice of one bank and its L1, in a loop, for a fixed time measured
on the core's wall-clock counter. One kernel per core; the kernel's `DataMovementConfigDescriptor` sets the RISC
(RISCV_0 = BRISC, RISCV_1 = NCRISC) and the NoC (NOC_0 / NOC_1) independently, so the two are separable.

Dimensions:

- direction: read (DRAM → L1) / write (L1 → DRAM)
- NoC: 0 / 1
- RISC: BRISC / NCRISC, on the same NoC
- placement:
  - `8 map0`: 8 cores, one per bank, from `get_optimal_dram_bank_to_logical_worker_assignment(NOC_0)`
  - `8 map1`: the same, from the NOC_1 map (a different set of cores)
  - `104 map0` / `104 map1`: all 104 workers, 13 per bank, nearest-first around the map's core; each core
    stays on its bank
  - `104 intlv`: all 104 workers, every core rotates through all 8 banks (transfer k → bank (b + k) mod 8)
- transfers in flight: 1 / 3, with two APIs:
  - `plain`: `noc_async_read` / `noc_async_write` × depth, then `noc_async_read_barrier` / `noc_async_write_barrier`
  - `trid`: a rolling window of transaction ids. Reads use `noc_async_read_one_packet_set_state` +
    `noc_async_read_one_packet_with_state_with_trid`; writes use `noc_async_write_one_packet_with_trid`. Each slot
    is waited with `*_barrier_with_trid`.

Device GB/s = bytes moved / (median per-core cycles / AICLK). AICLK is sampled with `tt-smi -s` during the cell (it
was 1350 MHz in every cell). Host GB/s = bytes / host wall time around `generic_op` + `synchronize_device`, so it
includes dispatch. The two agree to within 0.1 % (cycles / wall = 1350 MHz).

## Environment

| | |
|---|---|
| board | p150b, 16 Gbps GDDR6 (8 banks, 512 GB/s theoretical), PCIe Gen5 x16 |
| firmware bundle | 19.17.1.0 (cm_fw 0.39.1.0, dm_app_fw 0.33.1.0, eth_fw 1.13.1, gddr_fw 2.17) |
| KMD | TT-KMD 2.11.0 |
| ttnn / tt-metal | 0.83.0 (wheel) |
| tt-smi | 6.7.0 |
| host | Ubuntu 22.04.5, kernel 6.8.0-149, Python 3.10 |
| worker grid | 11 × 10 (110 cores) |
| AICLK under load | 1350 MHz |

## Results (2026-12-09, 1 s per cell; host GB/s, BRISC / NCRISC)

Reads, DRAM → L1:

| placement | depth 1 plain NOC0 | NOC1 | depth 3 plain NOC0 | NOC1 | depth 1 trid NOC0 | NOC1 | depth 3 trid NOC0 | NOC1 |
|---|---|---|---|---|---|---|---|---|
| 8 map0 | 243 / 243 | 180 / 180 | 372 / 372 | 265 / 265 | 236 / 236 | 177 / 177 | **512 / 512** | 343 / 343 |
| 8 map1 | 180 / 180 | 195 / 195 | 269 / 269 | 272 / 272 | 178 / 178 | 191 / 191 | 344 / 344 | 342 / 342 |
| 104 map0 | 503 / 503 | 316 / 316 | 500 / 500 | 317 / 318 | 500 / 500 | 313 / 314 | 496 / 496 | 312 / 312 |
| 104 map1 | 494 / 494 | 268 / 268 | 485 / 483 | 266 / 266 | 492 / 493 | 262 / 262 | 491 / 491 | 260 / 260 |
| 104 intlv | 398 / 398 | 247 / 247 | 397 / 397 | 244 / 244 | 397 / 397 | 248 / 248 | 392 / 390 | 243 / 243 |

Writes, L1 → DRAM:

| placement | depth 1 plain NOC0 | NOC1 | depth 3 plain NOC0 | NOC1 | depth 1 trid NOC0 | NOC1 | depth 3 trid NOC0 | NOC1 |
|---|---|---|---|---|---|---|---|---|
| 8 map0 | 303 / 303 | 166 / 165 | 417 / 417 | 151 / 151 | 299 / 299 | 166 / 165 | 450 / 450 | 155 / 148 |
| 8 map1 | 146 / 146 | 308 / 308 | 137 / 137 | 458 / 458 | 146 / 146 | 302 / 302 | 135 / 134 | **512 / 512** |
| 104 map0 | 417 / 417 | 185 / 185 | 417 / 417 | 184 / 184 | 416 / 416 | 183 / 183 | 418 / 418 | 140 / 140 |
| 104 map1 | 96 / 96 | 374 / 374 | 97 / 97 | 374 / 374 | 96 / 96 | 374 / 374 | 98 / 98 | 374 / 374 |
| 104 intlv | 191 / 191 | 296 / 296 | 191 / 191 | 295 / 295 | 191 / 191 | 296 / 296 | 190 / 190 | 295 / 294 |

Device-side GB/s match the host numbers to within 0.1 %, except in 3 of 160 cells, where one core's 64-bit cycle
count was off by ~2.8 × 10⁹ (host GB/s in those cells match their neighbours). The script now uses the median
core and prints any core more than 5 % off.

A second p150b (same firmware and software) reproduces every depth-3 trid cell to within 0.5 % (0.05 s per cell).

## Stress: concurrent bulk DRAM reads and writes

`python3 dram_bw.py stress` keeps all 104 workers busy for 10 s per case. Every core rotates through all 8 banks
(the `104 intlv` placement). Transfers are 16 KB, plain API, and each batch is 4 transfers (2 reads + 2 writes, or 4
of one kind) followed by the read and/or write barrier. The cases run in this order, in one process:

| case | GB/s (reads + writes) | result |
|---|---|---|
| NOC0 only: even cores read, odd cores write (BRISC) | 385.3 | completed |
| NOC1 reads + NOC0 writes on every core (BRISC reads on NOC1, NCRISC writes on NOC0) | 366.5 | completed |
| NOC1 only: even cores read, odd cores write (BRISC) | 329.8 | completed |
| NOC1 only: every core alternates read / write (BRISC) | 355.5 | completed |

All four completed at the full 10.00 s on the device timer, with no hang, timeout or reset. Host and device GB/s
agree to the 0.1 GB/s. Afterwards the chip passed the health check that follows each run (PCIe and NOC0 not hung,
all GDDR channels trained). Sustained mixed read + write traffic on NOC1, on separate cores and on the same core,
did not wedge the NoC in this test (one 10 s run per case, one board).

## Observations

1. **The RISC makes no difference.** BRISC and NCRISC give the same bandwidth on the same NoC in every cell
   (within 0.5 %, one cell 5 %).
2. **Reads on NOC1 never exceed ~343 GB/s** (67 % of 512), for any placement, depth or API, including the cores
   that `get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)` picks. NOC0 reaches 511.8 GB/s (99.96 %) with
   8 cores from the NOC_0 map and 3 × 16 KB in flight, and 485–503 GB/s with all 104 cores.
   With 104 cores NOC1 reads reach 260–318 GB/s against 485–503 on NOC0.
3. **Writes are the mirror image, but only partly.** With the NOC_1 map's cores, NOC1 writes reach 511.8 GB/s; with
   the NOC_0 map's cores, NOC0 writes reach 450. So the NoC-side core choice matters for writes in a way it does not
   for reads. With all cores, writes are fast on the NoC whose map placed the cores (NOC0 418 / NOC1 140 on map0,
   NOC1 374 / NOC0 97 on map1), and with bank-interleaved traffic NOC1 wins (296 vs 191).
4. In short: bulk reads are fast only on NOC0, bulk writes are fastest on NOC1 (NOC0 writes reach 450 only from a
   NOC_0-adjacent core sending to its own bank). We'd like to understand where the NOC1 read ceiling of ~343 GB/s
   comes from, and whether it is expected.

---

## The NOC1 read cap: port, NoC, or path? (dram_port.py)

`dram_port.py` / `dram_port.cpp` read DRAM through an explicit GDDR endpoint (raw NoC address, the bank-local offset of
`get_noc_addr_from_bank_id` with x / y replaced) on either NoC. They print the soc-descriptor assignment the device
loaded and probe every (NoC, endpoint) pair for the right bank's data. Then they time trid reads, 3 x 16 KB in flight,
for 0.25 s per cell. Device GB/s use the median core's cycles at 1350 MHz; cycles / host wall = 1348-1349 MHz in every
cell, and host GB/s agree within 0.1 %. tt-smi telemetry was read before and after every run: normal, heartbeat
advancing. No hang, no reset. Board time 32 s in 4 jobs (`safe`, `mrisc`, `subsets`, `rows`).

### Loaded assignment and which endpoint answers

CMFW reports the **legacy (pre-relocation)** assignment. Per channel, [NOC0 sub, NOC1 sub] = [2,1], [0,1], [0,1],
[0,1], [2,1] x 4. Translated endpoint (17 | 18, 12 + 3 (ch % 4) + sub). The NOC0 endpoint is MRISC's port (CMFW
telemetry).

| reading NoC \ endpoint | NOC0 endpoint (MRISC port) | NOC1 endpoint | third (free) subchannel |
|---|---|---|---|
| NOC0 | the bank's data | no data | no data |
| NOC1 | the bank's data | the bank's data | no data |

v0.83's DRISC firmware puts every NIU of a DRAM tile that is not that NoC's view endpoint into stream mode
(`tt_metal/hw/inc/experimental/drisc_mode.h`). So the free subchannel can't carry DRAM traffic on either NoC without an
NIU mode flip, which was not done. NOC1 through the MRISC port was run last and on its own.

### Bandwidth (GB/s; per channel in brackets)

| case | NOC0 via NOC0 ep | NOC1 via NOC1 ep | NOC1 via MRISC port |
|---|---|---|---|
| 1 channel, 1 core | 64.0 | 64.0 | 64.0 |
| 1 channel, 13 cores | 63.8 | 63.6 | 63.9 |
| 8 channels, 1 core each (NoC's map) | **511.7** | **342.6** (42.8) | 203.6 (25.5) |
| 8 channels, 13 cores each (104) | 496.5 | 259.3 (32.4) | 235.2 (29.4) |

So no port has a per-channel cap: every port streams a lone channel at the GDDR rate (64 GB/s = 47.4 B/cycle). The cap
appears only when channels run together.

Channel subsets, 1 reader per channel on the reading NoC's map core (`subsets`):

| channels | NOC0 | NOC1 |
|---|---|---|
| 0 / 01 / 02 / 012 / 0123 | 64 / 128 / 128 / 192 / 256 | 64 / 128 / 128 / 192 / 256 |
| 4567 | 256 | 256 |
| **04** | 128 | **85.3** (= one 64 B/cycle link at 1350 MHz) |
| 0145 | 256 | 170.9 (2 links) |
| 012456 | 384 | 252.8 |
| all 8 | 511.8 | 342.5 (4 links) |

The four channels of one DRAM column never limit each other. Channels k and k + 4 (same endpoint row, DRAM columns
physical x 0 and x 9) share exactly one link. NOC1 traffic runs up (-y) and then left (-x, wrapping). tt-metal's NOC_1
map puts channel 0-3's reader at physical x 1 (in the endpoint's row) and channel 4-7's at physical x 6.

- A response from x 0 to x 1 goes left: 0 -> 16 -> ... -> 10 -> 9 -> 8 -> ... -> 1, round the whole torus.
- From x 9 to x 6 it goes 9 -> 8 -> 7 -> 6.
- Both use the same row links 9 -> 6, so two channels share 64 B/cycle.

Readers in the endpoint's row, on the side the response reaches first (`rows`): channels 0-3 at physical x 15, 14, ...
(one wrap hop left of x 0), channels 4-7 at physical x 6, 5, ... (just left of x 9). Channel 0 / 4's endpoints are on
row 1, so their readers sit on row 11 (1 -> 0 -> 11 going up).

| NOC1 placement | GB/s |
|---|---|
| tt-metal NOC_1 map, 1 / bank | 342.2 |
| endpoint row, 1 / bank, ch 4-7 at physical x 11 (wraps past x 0: overlaps) | 344.2 |
| **endpoint row, ch 0-3 at x 15.., ch 4-7 at x 6.., 1 / 2 / 3 / 5 per bank** | **511.9 / 510.0 / 511.8 / 511.5** |

### Verdict

The NOC1 read cap is neither the port nor the NoC. It is **path sharing**. With every placement tried before, channel k's
and k + 4's read responses crossed the same row links, one 64 B/cycle link per pair: 4 x 85 = 342 GB/s. Place each
reader so that no NoC link carries more than one channel's responses, and **NOC1 reads reach 511.9 GB/s**, the same
as NOC0. The NOC0 map does this for NOC0 by construction: readers at x 1 / x 11, one or two hops right of x 0 / x 9.
The write mirror (NOC1 writes fast from the NOC_1 map, NOC0 writes slow) is the same geometry with the direction
reversed. Through the MRISC port, NOC1 is worse (204 / 235), so tt-metal's NOC1 endpoint is already the better port.

Logs: `logs/{safe,mrisc,subsets,rows2}.log` (the filtered result lines).
