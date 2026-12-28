# Hardware support audit

The controlled target was an Intel Core i5-1334U Windows x64 machine. The CPU worker launcher queried GetLogicalProcessorInformationEx, selected the first logical thread of each high-efficiency-class physical core and monitored child affinity. This produced logical CPUs 0 and 2 on this host. Thread counts were two for OpenBLAS, MKL, OpenMP and Torch. Child process masks establish scheduling permission, not the number of active threads or a stable clock.

Inspect backends/hardware_detector.py, backends/hardware_inventory.py and backends/capabilities.py separately from backends/registry.py. Visibility, provider initialization, a valid model load and actual device operations are different tests. An installed dispatch name alone cannot qualify a device.

The new symbols are outside the legacy required ABI. The build requires AVX2, FMA and F16C defines and the loader checks runtime features plus the current native kernel source hash before binding. Previously bundled libraries continue to serve the normal path. On ARM, older x86, unsupported compilers and CPUs without the relevant conversion instruction, retain the original executor. Other vendors' vector instructions require their own implementation and validation.

The [matrix](Aether-Hardware-Compatibility-Matrix.md) reports evidence per target. To qualify another machine, record its device UUID or equivalent, vendor and driver, compiler build, process ISA, dtype and thread configuration. Execute an admitted checkpoint and inspect the actual prefill and decode device, cache placement and fallback behavior. Repeat timing only after quality passes on that target. The historical Tesla T4 archive is independent of this revision.
