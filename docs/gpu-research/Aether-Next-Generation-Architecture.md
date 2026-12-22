# Aether execution architecture

Design record for the working tree based on `11545d1`. The December T4 export is the baseline. A proposal in this record is not an executed kernel.

## Boundaries

1. Ingestion owns tensor orientation, model semantics and tokenizer identity. Stage 2 may propose rewrites. Stage 3 records a portable target or an executable implementation. An AEG manifest, weight index and numerical admission record must survive loading. A plan alone cannot authorize a performance claim.
2. The runtime resolves device, tensor dtype, attention contract, cache ownership and live shapes. A backend owns lowering. Dense Torch projections that call `_matmul` are the only consumers of the projection strategy table. Vocabulary, MoE expert and router calls use `_linear`. Their inclusion in calibration creates unreachable work. Dedicated hybrid/state engines remain independent.
3. For each phase and geometry, first intersect implementable kernels with the numerical policy and temporary memory budget. Then measure eligible alternatives, cache choices with a versioned key, and use the reference on missing evidence. Unknown shapes must never inherit another projection's timing. Explicit deterministic execution bypasses timing selection. A subgraph that requires exact logits must use a pinned implementation until qualified on its actual inputs.
4. Prefill can exploit large GEMMs. Decode reuses reserved, valid K/V prefixes. Batched generation with no stop tokens can delay the host read of greedy IDs until completion. Variable stops, streaming, constrained sampling and cache callbacks retain their original contracts. No implicit truncation or eviction.
5. Observe the execution after measurement. Separate shape setup, instrumented profiling, warmed throughput, memory, token agreement and probability checks. A missing memory worker cannot erase an observed device or silently qualify a comparison.

## Admission and rollback

Treat calibration as optional work. Estimate peak live probe tensors including input, reference, candidate, padding, and comparison scratch before creating them. Oversize or unsupported probes select linear. Check every candidate element on finite signed inputs. Reject stale ledger entries. Numerical sensitivity on real histories remains a separate gate. A deterministic reference path (`AETHER_DECODE_CALIBRATION=0`) and the saved pre-change checkout are the rollback controls.

A future graph planner would attach phase, device, shape range, dtype, alias set, read/write interval and completion event to each tensor. Allocate immutable weights and request-owned cache first. Reuse a temporary only when all consumers and outstanding stream uses have finished. Constrain candidate plans by measured numerical error and device headroom. Rank eligible plans by observed end-to-end latency plus amortized build and loading costs over the declared workload mix. Use launch count, bytes and occupancy as diagnostics. Missing data keeps the conservative path. A generic graph scheduler, new attention kernels and graph capture need prospective hardware evidence.

## Evidence continuity

Run each worker in a fresh process. Default duplicate rejection remains. Explicit resume must verify source, environment and device, skip only complete workers and preserve partial or failed attempts outside the aggregation set. An interrupted job repeats as a whole so warming, request order and sample counts stay defined. Concurrent stage writers must be excluded. The experiment never modifies the historical export.
