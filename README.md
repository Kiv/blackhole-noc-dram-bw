# Blackhole p150: NOC1 DRAM reads are capped at ~343 GB/s by reader placement, not by NOC1

On a p150b, bulk DRAM → L1 reads from tt-metal's standard core placement reach the full DRAM bandwidth on NOC0 but
only two thirds of it on NOC1:

| reads, DRAM → L1 (GB/s), 8 readers, one per bank | NOC0 | NOC1 |
|---|---|---|
| tt-metal's placement (`get_optimal_dram_bank_to_logical_worker_assignment`) | **512** | **343** |
| readers placed in each endpoint's row, downstream of it (below) | 512 | **512** |

512 GB/s is the DRAM peak (8 channels × 64 GB/s).

## Why

- **No port or NoC is slow.** One channel alone streams 64 GB/s on either NoC, through either of its DRAM endpoints.
- **Channels k and k + 4 share one link on NOC1.** NOC1 routes up, then left, wrapping. With the standard
  placement, channel 0's reader sits at physical x 1, so channel 0's responses (from the DRAM column at x 0) wrap
  round the whole row and cross the same row links (x 9 → 6) as channel 4's. Measured: channels 0 + 4 together reach
  85 GB/s, one 64 B/cycle link; all 8 reach 4 × 85 = 342.
- **Place each reader so no link carries two channels.** Readers in the endpoint's own row, on the side the response
  reaches first (channels 0–3 at physical x 15, 14, …; channels 4–7 at x 6, 5, …): NOC1 reaches 511.9 GB/s, at 1 to
  5 readers per bank.
- The NOC0 placement does this for NOC0 reads by construction, and the NOC1 placement does it for NOC1 writes. The
  other direction on each NoC wraps the torus and doubles up on links.
- When every reader reads every channel (interleaved), NOC1 can't avoid the wrap: keep interleaved read streams on NOC0.

Full tables (per-port, channel subsets, placements) are in [RESULTS.md](RESULTS.md), second part.

## Run

    python3 dram_bw.py              # the original matrix: NoC × RISC × placement × depth × API (~3 min)
    python3 dram_port.py safe       # per-endpoint bandwidth on both NoCs
    python3 dram_port.py subsets    # which channel pairs share the NOC1 cap
    python3 dram_port.py rows       # NOC1 readers placed in each endpoint's row: full rate

`dram_port.py` maps translated worker columns to physical ones for our boards' harvest (physical columns 7 and 10
harvested); edit `T2P` for a different harvest. `mrisc` (NOC1 traffic through the NOC0 endpoint) is also available;
run it last and on its own.

Public tt-metal / ttnn API only. Environment: p150b, firmware bundle 19.17.1.0, TT-KMD 2.11.0, ttnn / tt-metal
0.83.0, AICLK 1350 MHz under load. A second p150b reproduces every number to within 0.5 %. A 10 s concurrent NOC1
read + write stress test (no hang) is in RESULTS.md.
