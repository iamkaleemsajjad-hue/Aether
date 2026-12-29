"""
Native CPU kernels — real C++ source, compiled to a shared library at runtime.

Unlike :mod:`aether.targets.templates`, which holds descriptive template strings,
this module emits compilable C++, invokes an installed host compiler, loads the
resulting shared library through :mod:`ctypes`, and calls it on numpy buffers.

Design notes
------------
* **Graceful degradation.** Every kernel has a numpy reference implementation.
  When no compiler is present the reference runs instead, so importing and using
  this module never depends on a toolchain being installed.
* **Numerical parity.** ``-ffast-math`` is deliberately *not* used: kernels must
  agree with their numpy references to within float32 rounding, which is what the
  test suite asserts.
* **Build caching.** The library is keyed by a hash of the source and flags, so
  repeated runs reuse an existing binary instead of recompiling.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sysconfig
import tempfile
import threading
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from aether.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "CompilerToolchain",
    "NativeKernelError",
    "detect_toolchain",
    "compiler_probe_failures",
    "library_compatibility_error",
    "NativeCPUKernels",
    "get_native_kernels",
    "CPU_KERNEL_SOURCE",
]


class NativeKernelError(RuntimeError):
    """Raised when kernel compilation or loading fails."""


# Version the Python build recipe as well as the embedded C++ source: changing
# linker policy must never reuse a library produced by an older recipe.
_BUILD_RECIPE_VERSION = 2
_GNU_PE_LINK_FLAGS = ("-Wl,--disable-auto-image-base", "-Wl,--no-insert-timestamp")


@dataclass(frozen=True)
class CompilerToolchain:
    """A detected host C++ compiler and the flags needed to build a shared library."""

    name: str
    executable: str
    #: Optimisation and codegen flags, excluding output/shared-library flags.
    base_flags: tuple[str, ...] = ()
    #: Flag that produces a shared library.
    shared_flag: str = "-shared"
    #: Flag that names the output file, if it takes a separate argument.
    output_flag: str = "-o"
    #: True for MSVC, whose command line differs structurally from GCC's.
    is_msvc: bool = False
    #: Compiler-specific environment obtained from a Visual Studio developer setup.
    environment: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    #: Driver arguments for the selected linker, separate from CPU codegen flags.
    link_flags: tuple[str, ...] = ()
    linker_policy: str = "platform-default"

    def subprocess_environment(self) -> dict[str, str] | None:
        """Use discovered SDK variables without mutating the caller's environment."""
        return dict(os.environ, **dict(self.environment)) if self.environment else None

    @property
    def library_suffix(self) -> str:
        """Platform-appropriate shared library extension."""
        if os.name == "nt":
            return ".dll"
        return ".dylib" if _is_macos() else ".so"

    def build_command(self, source: Path, output: Path) -> list[str]:
        """Return the full command line to compile ``source`` into ``output``."""
        if self.is_msvc:
            return [
                self.executable,
                "/nologo",
                "/O2",
                "/LD",
                *self.base_flags,
                str(source),
                f"/Fe:{output}",
            ]
        return [
            self.executable,
            *self.base_flags,
            self.shared_flag,
            *self.link_flags,
            self.output_flag,
            str(output),
            str(source),
        ]


def _is_macos() -> bool:
    return sysconfig.get_platform().startswith("macosx")


def _configure_linker_policy(toolchain: CompilerToolchain) -> CompilerToolchain:
    """Identify the driver's actual linker before selecting GNU PE options.

    GNU ld hashes the absolute output filename when choosing a DLL image base;
    our staging directory is random. Its fixed default preferred base preserves
    ASLR and base relocations. Zero timestamps also remove wall-clock/epoch
    variation. MSVC, LLD and non-Windows commands retain their existing policy.
    The normal build/load probe subsequently verifies the selected flags.
    See GNU ld's PE options:
    https://sourceware.org/binutils/docs/ld/Options.html
    """
    if (
        os.name != "nt"
        or toolchain.is_msvc
        or not toolchain.executable
        or toolchain.linker_policy != "platform-default"
    ):
        return toolchain
    try:
        result = subprocess.run(
            [toolchain.executable, *toolchain.base_flags, *toolchain.link_flags, "-Wl,--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env=toolchain.subprocess_environment(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Could not identify linker for %s: %s", toolchain.executable, exc)
        return toolchain
    if result.returncode == 0 and re.search(r"\bGNU ld\b", result.stdout + result.stderr):
        return replace(
            toolchain,
            link_flags=toolchain.link_flags + _GNU_PE_LINK_FLAGS,
            linker_policy="gnu-pe-deterministic-v1",
        )
    return toolchain


def _packaged_windows_dependency_hint(identity: dict[str, Any]) -> CompilerToolchain | None:
    """Find the same local MinGW runtime without compiling a probe program.

    Only a host-resolved compiler can supply a DLL search directory. Never
    dereference a path or run a command supplied in the artifact. This hint
    is local to a load attempt and cannot qualify the compiler for builds.
    """
    recorded = identity.get("compiler")
    if not isinstance(recorded, dict) or recorded.get("name") != "g++":
        return None
    try:
        local = _find_executable("g++")
        if not local or not Path(local).is_absolute():
            return None
        executable = Path(local).resolve(strict=True)
        if executable.parent == Path.cwd() or not executable.is_file():
            return None
        info = executable.stat()
        if (
            str(executable) == recorded.get("executable")
            and info.st_size == recorded.get("size_bytes")
            and info.st_mtime_ns == recorded.get("modified_ns")
        ):
            return CompilerToolchain("g++", str(executable))
    except (OSError, RuntimeError):
        pass
    return None


def _open_shared_library(path: Path, toolchain: "CompilerToolchain | None" = None) -> ctypes.CDLL:
    """Load a compiled kernel library, resolving its transitive dependencies.

    A MinGW build of the kernel source imports ``libgomp-1.dll`` for the OpenMP
    pragmas, and that DLL lives beside the compiler rather than on the interpreter's
    ``PATH`` — which is precisely how Aether ends up compiling a library it cannot
    load and silently dropping to the numpy reference path.

    The loader registers the library's parent directory and the compiler's bin
    directory via :func:`os.add_dll_directory` before calling :func:`ctypes.CDLL`
    with the default Windows search order.  This is the only mode that consults
    directories registered by :func:`os.add_dll_directory`, so the toolchain's
    runtime DLLs (libgomp, libstdc++) are found without requiring them to be on
    the system ``PATH``.

    .. note::
        A ``winmode=0`` fallback was previously attempted after the default load.
        On CPython 3.11 / Windows this combination causes a fatal interpreter
        ``access violation`` crash: ``winmode=0`` bypasses ``LOAD_LIBRARY_SEARCH_*``
        and conflicts with already-registered ``add_dll_directory`` handles,
        corrupting internal state instead of raising a clean ``OSError``.
        The fallback has been removed; the explicit directory registration is
        sufficient for all supported toolchains.

    Raises:
        OSError: When the library cannot be loaded after registering all known
            search directories.
    """
    if os.name != "nt":
        return ctypes.CDLL(str(path))

    search: list[Path] = [path.parent]
    if toolchain is not None and toolchain.executable:
        # The compiler's bin directory is where libgomp/libstdc++ ship.
        binary_dir = Path(toolchain.executable).parent
        if binary_dir.is_dir():
            search.append(binary_dir)

    handles: list[Any] = []
    for directory in search:
        try:
            handles.append(os.add_dll_directory(str(directory)))
        except (AttributeError, OSError):  # pragma: no cover - platform dependent
            continue
    try:
        # Use only the default ctypes load mode so that the os.add_dll_directory
        # registrations above are honoured.  winmode=0 is intentionally NOT used:
        # it bypasses LOAD_LIBRARY_SEARCH_* and causes a fatal access violation
        # on CPython 3.11 / Windows when combined with add_dll_directory handles.
        return ctypes.CDLL(str(path))
    finally:
        for handle in handles:
            try:
                handle.close()
            except OSError:  # pragma: no cover - close is best effort
                pass


#: Compilers tried in order of preference, with their flags.
#: OpenMP is tried first for each compiler; if the OpenMP build fails, the
#: non-OpenMP variant is used. This gives maximum performance where available
#: and a working fallback everywhere else (Windows MSVC, minimal Linux images).
_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # GCC/MinGW with OpenMP (primary — multi-threaded GEMM + RoPE)
    ("g++", ("-O3", "-march=native", "-funroll-loops", "-fPIC", "-std=c++17", "-fopenmp")),
    # Clang with OpenMP (macOS + modern Linux)
    ("clang++", ("-O3", "-march=native", "-funroll-loops", "-fPIC", "-std=c++17", "-fopenmp")),
    # Generic C++ with OpenMP
    ("c++", ("-O2", "-fPIC", "-std=c++17", "-fopenmp")),
    # Fallback without OpenMP — single-threaded but still vectorised
    ("g++", ("-O3", "-march=native", "-funroll-loops", "-fPIC", "-std=c++17")),
    ("clang++", ("-O3", "-march=native", "-funroll-loops", "-fPIC", "-std=c++17")),
    ("c++", ("-O2", "-fPIC", "-std=c++17")),
)

_PROBE_FAILURES: dict[str, str] = {}


def compiler_probe_failures() -> dict[str, str]:
    """Diagnostic evidence for discovered compilers which failed their probe."""
    return dict(_PROBE_FAILURES)


# Portable vector code generation names every extension it can use. Dependencies
# must also be OS-usable: asking GCC for AVX2 implicitly enables AVX, for example.
_EXPLICIT_X86_ISA = (
    ("sse2", "-msse2", ()),
    ("sse3", "-msse3", ("sse2",)),
    ("ssse3", "-mssse3", ("sse2", "sse3")),
    ("sse41", "-msse4.1", ("sse2", "sse3", "ssse3")),
    ("sse42", "-msse4.2", ("sse2", "sse3", "ssse3", "sse41")),
    ("popcnt", "-mpopcnt", ()),
    ("avx", "-mavx", ()),
    ("avx2", "-mavx2", ("avx",)),
    ("fma3", "-mfma", ("avx",)),
    ("f16c", "-mf16c", ("avx",)),
    ("avx512f", "-mavx512f", ("avx", "avx2")),
    ("avx512cd", "-mavx512cd", ("avx", "avx2", "avx512f")),
    ("avx512bw", "-mavx512bw", ("avx", "avx2", "avx512f")),
    ("avx512dq", "-mavx512dq", ("avx", "avx2", "avx512f")),
    ("avx512vl", "-mavx512vl", ("avx", "avx2", "avx512f")),
)


def _process_codegen_flags(flags: tuple[str, ...]) -> tuple[str, ...]:
    """Constrain native CPU code generation to confirmed process-usable SIMD."""
    if "-march=native" not in flags and "-mcpu=native" not in flags:
        return flags
    from aether.backends.capabilities import cpu_runtime_features

    features = cpu_runtime_features()
    machine = _normalized_machine()
    if not features or _host_cpu_signature(features) is None:
        # An architecture name such as "x86_64" is not a CPU identity. Native
        # compiler output can contain extensions NumPy does not enumerate, so
        # anonymous hosts use explicit, checked extensions instead. Keep SIMD
        # speed without claiming that two anonymous CPUs are the same model.
        portable = tuple(flag for flag in flags if flag not in {"-march=native", "-mcpu=native"})
        if machine in {"x86_64", "x86"}:
            baseline = "-march=x86-64" if machine == "x86_64" else "-march=i686"
            enabled = tuple(
                option
                for feature, option, dependencies in _EXPLICIT_X86_ISA
                if features.get(feature, False)
                and all(features.get(name, False) for name in dependencies)
            )
            return portable + (baseline,) + enabled
        if machine == "arm64":
            return portable + ("-march=armv8-a",)
        return portable
    if machine in {"x86_64", "x86"}:
        disabled = tuple(
            option
            for feature, option in (
                ("avx", "-mno-avx"),
                ("avx2", "-mno-avx2"),
                ("avx512f", "-mno-avx512f"),
                ("fma3", "-mno-fma"),
                ("f16c", "-mno-f16c"),
            )
            if not features.get(feature, False)
        )
        return flags + tuple(option for option in disabled if option not in flags)
    return flags


def _find_executable(name: str) -> str | None:
    """Locate a compiler by name, searching ``PATH`` then known install roots.

    On Windows a working toolchain frequently is not on the interpreter's ``PATH``
    (WinGet, Qt, Strawberry Perl and MSYS2 all install outside it), so falling back
    to well-known locations is the difference between compiling and silently
    dropping to the numpy path.
    """
    found = shutil.which(name)
    if found is not None:
        return found

    if os.name != "nt":
        return None

    executable = f"{name}.exe"
    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
        Path("C:/msys64"),
        Path("C:/mingw64/bin"),
        Path("C:/Qt/Tools"),
        Path("C:/Strawberry/c/bin"),
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "LLVM" / "bin",
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "LLVM" / "bin",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / executable
        if direct.is_file():
            return str(direct)
        # WinGet and MSYS2 nest the toolchain a few levels down; bound the walk
        # so a large tree cannot stall import.
        try:
            for candidate in sorted(root.glob(f"*/mingw64/bin/{executable}")):
                return str(candidate)
            for candidate in sorted(root.glob(f"*/*/mingw64/bin/{executable}")):
                return str(candidate)
            for candidate in sorted(root.glob(f"*/bin/{executable}")):
                return str(candidate)
        except OSError:
            continue
    return None


def _visual_studio_environments() -> list[tuple[Path, tuple[tuple[str, str], ...]]]:
    """Discover installed MSVC toolsets and capture their supported SDK setup.

    A Visual Studio executable alone is insufficient: INCLUDE, LIB and PATH
    must describe the matching architecture and Windows SDK. The standard
    VsDevCmd script prepares only a child process; no global PATH is changed.
    """
    installer = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
    vswhere = shutil.which("vswhere") or str(
        installer / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    )
    installations: list[Path] = []
    if Path(vswhere).is_file():
        try:
            discovered = subprocess.run(
                [
                    vswhere,
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-format",
                    "json",
                    "-utf8",
                ],
                capture_output=True,
                timeout=15,
                check=False,
                encoding="utf-8",
            )
            if discovered.returncode == 0:
                installations.extend(
                    Path(item["installationPath"])
                    for item in json.loads(discovered.stdout)
                    if isinstance(item, dict) and isinstance(item.get("installationPath"), str)
                )
        except (OSError, subprocess.SubprocessError, ValueError):
            logger.debug("Visual Studio discovery via vswhere failed")
    known_root = os.environ.get("VSINSTALLDIR")
    if known_root:
        installations.insert(0, Path(known_root))
    # SDK packages also occur in minimal Build Tools installations where the
    # installer utility is absent. Bound this search to the conventional roots.
    for variable, fallback in (
        ("ProgramFiles", "C:/Program Files"),
        ("ProgramFiles(x86)", "C:/Program Files (x86)"),
    ):
        root = Path(os.environ.get(variable, fallback)) / "Microsoft Visual Studio"
        if root.is_dir():
            installations.extend(sorted(root.glob("*/*"), reverse=True))
    target = (
        "arm64"
        if platform.machine().lower() in {"arm64", "aarch64"}
        else ("x64" if struct.calcsize("P") == 8 else "x86")
    )
    host = "arm64" if target == "arm64" else ("x64" if struct.calcsize("P") == 8 else "x86")
    environments: list[tuple[Path, tuple[tuple[str, str], ...]]] = []
    seen: set[Path] = set()
    for installation in installations:
        if installation in seen:
            continue
        seen.add(installation)
        script = installation / "Common7" / "Tools" / "VsDevCmd.bat"
        if not script.is_file():
            continue
        try:
            configured = subprocess.run(
                [
                    os.environ.get("COMSPEC", "cmd.exe"),
                    "/d",
                    "/s",
                    "/c",
                    f'call "{script}" -no_logo -arch={target} -host_arch={host} && set',
                ],
                capture_output=True,
                timeout=30,
                check=False,
                text=True,
                errors="replace",
            )
            if configured.returncode != 0:
                diagnostic = (
                    configured.stderr
                    or configured.stdout
                    or "developer environment was not configured"
                ).strip()
                _PROBE_FAILURES[str(script)] = "Visual Studio SDK setup failed: " + diagnostic[:500]
                continue
            relevant = {
                "PATH",
                "INCLUDE",
                "LIB",
                "LIBPATH",
                "VCTOOLSINSTALLDIR",
                "WINDOWSSDKDIR",
                "WINDOWSSDKVERSION",
                "UNIVERSALCRTSDKDIR",
                "UCRTVERSION",
            }
            environment = {}
            for line in configured.stdout.splitlines():
                key, sep, value = line.partition("=")
                if sep and key.upper() in relevant:
                    environment["PATH" if key.upper() == "PATH" else key.upper()] = value
            if environment.get("PATH"):
                environments.append((installation, tuple(sorted(environment.items()))))
        except (OSError, subprocess.SubprocessError) as exc:
            _PROBE_FAILURES[str(script)] = f"Visual Studio SDK setup invocation failed: {exc}"
            logger.debug("Visual Studio developer environment setup failed: %s", script)
    return environments


def detect_toolchain() -> CompilerToolchain | None:
    """Locate a usable host C++ compiler.

    Returns:
        The first working toolchain found, or None when the host has no compiler.
        A found executable is verified by actually compiling a trivial program,
        since a name on ``PATH`` does not guarantee a working install.
    """
    _PROBE_FAILURES.clear()
    for name, flags in _CANDIDATES:
        flags = _process_codegen_flags(flags)
        executable = _find_executable(name)
        if executable is None:
            continue
        toolchain = _configure_linker_policy(
            CompilerToolchain(name=name, executable=executable, base_flags=flags)
        )
        if _verify_toolchain(toolchain):
            logger.debug("Using C++ toolchain: %s (%s)", name, executable)
            return toolchain
        # Retry without -march=native, which some cross-compilers reject.
        fallback = replace(
            toolchain,
            base_flags=tuple(f for f in flags if f != "-march=native"),
        )
        if _verify_toolchain(fallback):
            logger.debug("Using C++ toolchain: %s (without -march=native)", name)
            return fallback

    if os.name == "nt":
        environments = [(None, ())] + _visual_studio_environments()
        for installation, environment in environments:
            search_path = dict(environment).get("PATH")
            for name in ("cl", "clang-cl"):
                executable = (
                    shutil.which(name, path=search_path) if search_path else _find_executable(name)
                )
                if not executable and installation is not None and name == "clang-cl":
                    for relative in (
                        "VC/Tools/Llvm/x64/bin/clang-cl.exe",
                        "VC/Tools/Llvm/bin/clang-cl.exe",
                    ):
                        candidate = installation / relative
                        if candidate.is_file():
                            executable = str(candidate)
                            break
                if executable is None:
                    continue
                for openmp in (True, False):
                    flags = ("/std:c++17", "/EHsc", "/fp:precise") + (
                        ("/openmp",) if openmp else ()
                    )
                    msvc = CompilerToolchain(
                        name="msvc" if name == "cl" else "clang-cl",
                        executable=executable,
                        base_flags=flags,
                        is_msvc=True,
                        environment=environment,
                    )
                    if _verify_toolchain(msvc):
                        logger.debug("Using %s toolchain: %s", msvc.name, executable)
                        return msvc

    if _PROBE_FAILURES:
        logger.warning(
            "Installed C++ compilers failed build/load checks; using NumPy references: %s",
            _PROBE_FAILURES,
        )
    else:
        logger.info("No host C++ compiler found; native CPU kernels will use numpy references")
    return None


def _verify_toolchain(toolchain: CompilerToolchain) -> bool:
    """Compile a trivial translation unit *and load it* to confirm the toolchain works.

    Loading is the part that matters.  A compiler can succeed and still emit a
    library this process cannot open — the MinGW OpenMP runtime is the common case —
    and a check that stops at ``output.exists()`` accepts that toolchain, then fails
    at the real load with the numpy fallback as the only visible symptom.  Verifying
    the load here means an unloadable configuration is rejected while the candidate
    list still has alternatives left to try.

    The probe mirrors the real build: when ``-fopenmp`` is requested it contains an
    OpenMP pragma, so the probe imports the same runtime the kernels will.  Without
    that, the probe links against nothing and proves nothing about the case that
    actually breaks.
    """
    uses_openmp = any("openmp" in flag or flag == "/openmp" for flag in toolchain.base_flags)
    loop = "    for (int i = 0; i < 4; ++i) total += i;\n"
    # Keep the OpenMP runtime dependency, but never create a worker pool
    # for a DLL that is immediately unmapped. Workers may still be spinning
    # in the runtime after the implicit barrier when Windows unloads it.
    body = ("    #pragma omp parallel for num_threads(1) reduction(+:total)\n" + loop) if uses_openmp else loop
    probe = (
        "#include <cmath>\n#include <algorithm>\n"
        'extern "C" {export} int aether_probe(void) {{\n'
        "    int total = 0;\n{body}"
        "    return total + 36;\n"
        "}}\n"
    ).format(
        export="__declspec(dllexport)" if os.name == "nt" else "",
        body=body,
    )
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "probe.cpp"
        source.write_text(probe, encoding="utf-8")
        output = Path(tmp) / f"probe{toolchain.library_suffix}"
        try:
            result = subprocess.run(  # noqa: S603  # nosec B603 - argv built from a fixed candidate list
                toolchain.build_command(source, output),
                capture_output=True,
                timeout=60,
                cwd=tmp,
                check=False,
                env=toolchain.subprocess_environment(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            _PROBE_FAILURES[toolchain.executable] = f"probe invocation failed: {exc}"
            return False
        if result.returncode != 0 or not output.exists():
            diagnostic = result.stderr or result.stdout or b"compiler produced no library"
            if isinstance(diagnostic, bytes):
                diagnostic = diagnostic.decode(errors="replace")
            _PROBE_FAILURES[toolchain.executable] = (
                f"probe build failed: {diagnostic.strip()[:500]}"
            )
            return False
        library: Any = None
        try:
            library = _open_shared_library(output, toolchain)
            probe_symbol = library.aether_probe
            probe_symbol.restype = ctypes.c_int
            if probe_symbol() != 42:
                _PROBE_FAILURES[toolchain.executable] = (
                    "compiled probe returned an incorrect result"
                )
                return False
        except (OSError, AttributeError) as exc:
            logger.debug(
                "toolchain %s compiles but its output does not load (%s)",
                toolchain.executable,
                exc,
            )
            _PROBE_FAILURES[toolchain.executable] = f"compiled probe could not load/run: {exc}"
            return False
        finally:
            # Windows keeps a compiled probe mapped until its handle is released,
            # and the TemporaryDirectory teardown would then fail to remove it.
            _release_library(library)
        _PROBE_FAILURES.pop(toolchain.executable, None)
        return True


def _normalized_machine() -> str:
    machine = platform.machine().lower()
    return {
        "amd64": "x86_64",
        "x64": "x86_64",
        "aarch64": "arm64",
        "i686": "x86",
        "i386": "x86",
    }.get(machine, machine)


def _host_cpu_signature(features: dict[str, bool]) -> str | None:
    """Conservative identity for host-specialized compiler output."""
    processor = platform.processor()
    identifier = os.environ.get("PROCESSOR_IDENTIFIER", "")
    # Python commonly returns an empty or generic processor on Unix. A feature
    # table alone cannot identify compiler extensions it does not expose. Keep
    # host specialization only when a concrete x86 vendor/family/model is known;
    # every other host uses explicitly declared portable ISA requirements.
    concrete = any(
        re.search(r"\bfamily\s+\d+\s+model\s+\d+\b", value, re.IGNORECASE)
        and re.search(r"intel|amd", value, re.IGNORECASE)
        for value in (processor, identifier)
    )
    if _normalized_machine() not in {"x86", "x86_64"} or not concrete:
        return None
    identity = {
        "machine": _normalized_machine(),
        "processor": processor,
        "identifier": identifier,
        "features": sorted(name for name, enabled in features.items() if enabled),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def library_compatibility_error(identity: dict[str, Any] | None) -> str | None:
    """Explain why a native library cannot safely execute on this process.

    Operating-system loaders check file format and architecture, not the
    instructions inside a library. Legacy libraries lacking a build contract
    therefore fall back to local compilation or reference execution.
    """
    if not isinstance(identity, dict) or identity.get("schema_version") != 1:
        return "native library has no supported platform/ISA build identity"
    if identity.get("platform") != platform.system().lower():
        return "native library was built for a different operating system"
    if (
        identity.get("machine") != _normalized_machine()
        or identity.get("pointer_bits") != struct.calcsize("P") * 8
    ):
        return "native library was built for a different process architecture"
    from aether.backends.capabilities import cpu_runtime_features

    features = cpu_runtime_features()
    required = identity.get("required_cpu_features")
    if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
        return "native library has no valid CPU instruction requirements"
    missing = sorted(name for name in required if not features.get(name, False))
    if missing:
        return "native library requires unavailable OS-usable CPU features: " + ", ".join(missing)
    policy = identity.get("isa_policy")
    if policy == "host_native":
        signature = _host_cpu_signature(features)
        if signature is None:
            return "host-specialized native library cannot be verified without a concrete CPU identity"
        if identity.get("host_cpu_signature") != signature:
            return "host-specialized native library was built for a different CPU identity"
    elif policy != "architecture_baseline":
        return "native library has an unknown ISA policy"
    return None


def _release_library(library: Any) -> None:
    """Drop a ctypes handle so the file it maps can be deleted.

    Only meaningful on Windows, where an open mapping keeps the file locked. A
    failure to unload is not actionable — the temporary directory cleanup is
    best-effort either way — so this never raises.
    """
    if library is None or os.name != "nt":
        return
    try:
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(library._handle))
    except Exception:  # noqa: BLE001 - unloading is best effort
        pass


# ── Kernel source ─────────────────────────────────────────────────────────────

#: High-performance C++ implementations of the CPU-side LLM primitives.
#: Written to be auto-vectorizable by the compiler rather than using intrinsics
#: directly, so the same source builds on x86 (AVX-512) and ARM (NEON) targets.
#:
#: Research basis:
#:   - OpenMP parallel SGEMM (Amdahl — embarassingly parallel in M)
#:   - GEMV decode path for single rows, compared separately with host BLAS
#:   - Single-query streaming softmax (Milakov and Gimelshein, 2018)
#:   - Fused RMSNorm+Linear: eliminates one buffer per layer (ClusterFusion 2025)
#:   - BLIS micro-kernel tile sizes (Van Zee & van de Geijn, TOMS 2015)
#:   - INT8 GEMV parallel rows for quantized decode (Frantar et al. GPTQ 2022)
CPU_KERNEL_SOURCE = r"""
// Aether native CPU kernels — High-Performance Edition.
// Compiled at runtime by aether.kernels.native_cpu.
//
// Research basis:
//   - OpenMP parallel SGEMM: embarrassingly parallel in M (Amdahl's law)
//   - GEMV decode path: single-row weight*vec
//   - Single-query streaming attention with bounded accumulator space
//   - Fused RMSNorm+Linear: eliminates one intermediate buffer per layer
//   - BLIS cache-blocked tile layout (Van Zee & van de Geijn, TOMS 2015)
//   - INT8 GEMV parallelised over rows (Frantar et al. GPTQ 2022)

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define AETHER_EXPORT extern "C" __declspec(dllexport)
#else
#define AETHER_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ── Utility: SiLU scalar ──────────────────────────────────────────────────────
static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

#if defined(_OPENMP)
// Do not form a team for one independent row or a handful of elements.
// These are grains of work per available worker, not model-specific sizes.
// Leave nested parallelism to the outer caller. Never change process settings.
static inline bool use_team(int64_t jobs, int64_t work, int grain) {
    if (jobs < 2 || work < 2 * grain) return false;
    const int workers = omp_get_max_threads();
    return workers > 1 && work / workers >= grain && !omp_in_parallel();
}
#endif

// ── RMSNorm ───────────────────────────────────────────────────────────────────
// out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i], per row.
// OpenMP parallel across rows; inner loop autovectorises to AVX2 FMA.
// Uses double accumulation for numerical accuracy on large hidden dims.
AETHER_EXPORT void aether_rmsnorm(
    const float* __restrict x,
    const float* __restrict weight,
    float* __restrict out,
    int rows, int cols, float eps)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(rows, (int64_t)rows * cols, 4096))
#endif
    for (int r = 0; r < rows; ++r) {
        const float* row = x + (size_t)r * cols;
        float* dst = out + (size_t)r * cols;
        double sum_sq = 0.0;
        for (int c = 0; c < cols; ++c)
            sum_sq += (double)row[c] * (double)row[c];
        const float inv = 1.0f / std::sqrt((float)(sum_sq / (double)cols) + eps);
        for (int c = 0; c < cols; ++c)
            dst[c] = row[c] * inv * weight[c];
    }
}

// ── Fused RMSNorm + Linear projection ─────────────────────────────────────────
// Computes out = (RMSNorm(x) @ proj_weight.T) in one pass.
// Eliminates the intermediate normalised-hidden-state buffer.
// Critical for QKV projections that follow every attention norm.
// Reference: ClusterFusion (NeurIPS 2025) Pass 1 operator fusion.
//
// x: (rows, in_dim), proj_weight: (out_dim, in_dim), out: (rows, out_dim)
AETHER_EXPORT void aether_rmsnorm_linear(
    const float* __restrict x,
    const float* __restrict norm_weight,
    const float* __restrict proj_weight,
    float* __restrict out,
    int rows, int in_dim, int out_dim, float eps)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* row = x + (size_t)r * in_dim;
        // Step 1: RMSNorm scale — no intermediate normed row materialised
        double sum_sq = 0.0;
        for (int c = 0; c < in_dim; ++c)
            sum_sq += (double)row[c] * (double)row[c];
        const float inv = 1.0f / std::sqrt((float)(sum_sq / (double)in_dim) + eps);
        // Step 2: project into out_dim, folding norm into the multiply
        float* out_row = out + (size_t)r * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            const float* w = proj_weight + (size_t)o * in_dim;
            double acc = 0.0;
            for (int c = 0; c < in_dim; ++c)
                acc += (double)(row[c] * inv * norm_weight[c]) * (double)w[c];
            out_row[o] = (float)acc;
        }
    }
}

// ── SiLU / Swish ──────────────────────────────────────────────────────────────
// out[i] = x[i] * sigmoid(x[i]). OpenMP parallel over elements.
AETHER_EXPORT void aether_silu(
    const float* __restrict x, float* __restrict out, int64_t n)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(n, n, 2048))
#endif
    for (int64_t i = 0; i < n; ++i)
        out[i] = silu_f(x[i]);
}

// ── SwiGLU ────────────────────────────────────────────────────────────────────
// out[i] = silu(gate[i]) * up[i]. Used by Llama/Qwen/Mistral/Gemma FFN.
// OpenMP parallel; multiply autovectorises to FMA instructions.
AETHER_EXPORT void aether_swiglu(
    const float* __restrict gate,
    const float* __restrict up,
    float* __restrict out,
    int64_t n)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(n, n, 2048))
#endif
    for (int64_t i = 0; i < n; ++i)
        out[i] = silu_f(gate[i]) * up[i];
}

// A private gate is dead after the product. Do not alias the restrict-qualified
// pointers in aether_swiglu. This ABI has just one read/write pointer.
AETHER_EXPORT void aether_swiglu_owned(float* gate, const float* up, int64_t n)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(n, n, 2048))
#endif
    for (int64_t i = 0; i < n; ++i)
        gate[i] = silu_f(gate[i]) * up[i];
}

// ── Softmax ───────────────────────────────────────────────────────────────────
// Row-wise numerically stable softmax. Rows parallelised with OpenMP.
static inline void softmax_rows(
    const float* x, float* out, int rows, int cols)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(rows, (int64_t)rows * cols, 2048))
#endif
    for (int r = 0; r < rows; ++r) {
        const float* row = x + (size_t)r * cols;
        float* dst = out + (size_t)r * cols;
        float max_val = row[0];
        for (int c = 1; c < cols; ++c)
            if (row[c] > max_val) max_val = row[c];
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            dst[c] = std::exp(row[c] - max_val);
            sum += dst[c];
        }
        const float inv = 1.0f / sum;
        for (int c = 0; c < cols; ++c)
            dst[c] *= inv;
    }
}

AETHER_EXPORT void aether_softmax(const float* x, float* out, int rows, int cols)
{
    softmax_rows(x, out, rows, cols);
}

AETHER_EXPORT void aether_softmax_owned(float* x, int rows, int cols)
{
    // Each row's maximum is read before the first write. A column is consumed
    // before its own value is overwritten, with no cross-row dependencies.
    softmax_rows(x, x, rows, cols);
}

// ── SGEMM — OpenMP parallel, cache-blocked (BLIS-style) ───────────────────────
// C = A * B, A (M x K) row-major, B (K x N) row-major.
//
// Algorithm (Van Zee & van de Geijn TOMS 2015):
//   Tile along M (outer, parallelised), K and N for L1/L2 cache reuse.
//   Block sizes for 32KB L1d: BLOCK_K=64, BLOCK_N=256.
//   OpenMP outer M-loop: embarrassingly parallel (distinct output row tiles).
//
// Benchmark single-row dispatch separately from multi-row prefill.
AETHER_EXPORT void aether_sgemm(
    const float* __restrict a,
    const float* __restrict b,
    float* __restrict c,
    int m, int n, int k)
{
    const int BLOCK_M = 64;
    const int BLOCK_N = 256;
    const int BLOCK_K = 64;

    std::memset(c, 0, (size_t)m * (size_t)n * sizeof(float));

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int i0 = 0; i0 < m; i0 += BLOCK_M) {
        const int i_max = (i0 + BLOCK_M < m) ? i0 + BLOCK_M : m;
        for (int k0 = 0; k0 < k; k0 += BLOCK_K) {
            const int k_max = (k0 + BLOCK_K < k) ? k0 + BLOCK_K : k;
            for (int j0 = 0; j0 < n; j0 += BLOCK_N) {
                const int j_max = (j0 + BLOCK_N < n) ? j0 + BLOCK_N : n;
                for (int i = i0; i < i_max; ++i) {
                    float* crow = c + (size_t)i * n;
                    for (int kk = k0; kk < k_max; ++kk) {
                        const float aik = a[(size_t)i * k + kk];
                        const float* brow = b + (size_t)kk * n;
                        for (int j = j0; j < j_max; ++j)
                            crow[j] += aik * brow[j];
                    }
                }
            }
        }
    }
}

// ── SGEMV — Fast single-row matrix-vector product (M=1 decode) ────────────────
// y = W * x, W (rows x cols) float32, x (cols,) -> y (rows,).
//
// OpenMP parallel over output rows (each row is independent).
AETHER_EXPORT void aether_sgemv(
    const float* __restrict w,
    const float* __restrict x,
    float* __restrict y,
    int rows, int cols)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* wrow = w + (size_t)r * cols;
        double acc = 0.0;
        for (int c = 0; c < cols; ++c)
            acc += (double)wrow[c] * (double)x[c];
        y[r] = (float)acc;
    }
}

#if defined(__AVX2__) && defined(__FMA__)
// Read each FP32 bit pattern once. A discarded bit or a nonfinite exponent
// invalidates the entire result. Do not round, even for subnormal values.
AETHER_EXPORT int aether_pack_exact_f32(
    const float* __restrict src, uint16_t* __restrict dest, size_t count)
{
    if (!src || !dest || !count || count % 16 != 0) return 0;
    const __m256i exp = _mm256_set1_epi32(0x7f800000);
    const __m256i low = _mm256_set1_epi32(0xffff);
    for (size_t i = 0; i < count; i += 16) {
        const __m256i a = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        const __m256i b = _mm256_castps_si256(_mm256_loadu_ps(src + i + 8));
        const __m256i bad_a = _mm256_cmpeq_epi32(_mm256_and_si256(a, exp), exp);
        const __m256i bad_b = _mm256_cmpeq_epi32(_mm256_and_si256(b, exp), exp);
        const __m256i invalid = _mm256_or_si256(_mm256_or_si256(bad_a, bad_b),
                                               _mm256_or_si256(a, b));
        if (!_mm256_testz_si256(invalid, low)) return 0;
        // Arithmetic shift sign-extends each high word so signed saturation
        // is exact. Undo the lane-local ordering of packs_epi32.
        const __m256i words = _mm256_packs_epi32(
            _mm256_srai_epi32(a, 16), _mm256_srai_epi32(b, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + i),
                            _mm256_permute4x64_epi64(words, 0xd8));
    }
    return 1;
}

// Eight independent output rows. Widen upper words or exact binary16 values
// in registers, then do *FP32* fused multiply-add.
// The eight lanes accumulate in column order. Pair adjacent lanes, add the
// high half to the low half, then combine the two remaining partial sums.
// This order is observable. The caller must qualify it against its own BLAS.
// Keep the inner kernel serial. Starting a second OpenMP team for each
// projection competes with the Torch workers running the surrounding graph.
static inline int packed_dot_rows(
    const uint16_t* __restrict packed, const float* __restrict input,
    float* __restrict output, int rows, int cols, bool half)
{
#if !defined(__F16C__)
    if (half) return 0;
#endif
    if (!packed || !input || !output || rows <= 0 || cols <= 0 ||
        rows % 8 != 0 || cols % 8 != 0) return 0;
    for (int row = 0; row < rows; row += 8) {
        __m256 sums[8];
        for (auto& sum : sums) sum = _mm256_setzero_ps();
        for (int col = 0; col < cols; col += 8) {
            const __m256 x = _mm256_loadu_ps(input + col);
            for (int lane = 0; lane < 8; ++lane) {
                const size_t off = static_cast<size_t>(row + lane) * cols + col;
                const __m128i bits = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed + off));
                const __m256 w =
#if defined(__F16C__)
                    half ? _mm256_cvtph_ps(bits) :
#endif
                    _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
                sums[lane] = _mm256_fmadd_ps(w, x, sums[lane]);
            }
        }
        for (int lane = 0; lane < 8; ++lane) {
            const __m256 pairs = _mm256_hadd_ps(sums[lane], sums[lane]);
            const __m128 halves = _mm_add_ps(
                _mm256_castps256_ps128(pairs), _mm256_extractf128_ps(pairs, 1));
            const __m128 second = _mm_shuffle_ps(halves, halves, _MM_SHUFFLE(1,1,1,1));
            output[row + lane] = _mm_cvtss_f32(_mm_add_ss(halves, second));
        }
    }
    return 1;
}

AETHER_EXPORT int aether_packed_gemv_f32(
    const uint16_t* packed, const float* input, float* output, int rows, int cols)
{
    return packed_dot_rows(packed, input, output, rows, cols, false);
}

#if defined(__F16C__)
// Encode only when an immediate widen reproduces the original FP32 bits.
// Compare integers so negative zero survives and flush-to-zero modes cannot
// turn a tiny discarded input into a successful floating-point comparison.
AETHER_EXPORT int aether_pack_exact_half_f32(
    const float* __restrict src, uint16_t* __restrict dest, size_t count)
{
    if (!src || !dest || !count || count % 8 != 0) return 0;
    const __m256i exp = _mm256_set1_epi32(0x7f800000);
    for (size_t i = 0; i < count; i += 8) {
        const __m256 value = _mm256_loadu_ps(src + i);
        const __m256i bits = _mm256_castps_si256(value);
        const __m256i invalid = _mm256_cmpeq_epi32(_mm256_and_si256(bits, exp), exp);
        const __m128i encoded = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT);
        const __m256i restored = _mm256_castps_si256(_mm256_cvtph_ps(encoded));
        const __m256i diff = _mm256_or_si256(invalid, _mm256_xor_si256(bits, restored));
        if (!_mm256_testz_si256(diff, diff)) return 0;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dest + i), encoded);
    }
    return 1;
}

AETHER_EXPORT int aether_packed_half_gemv_f32(
    const uint16_t* packed, const float* input, float* output, int rows, int cols)
{
    return packed_dot_rows(packed, input, output, rows, cols, true);
}

// Independent output channels share the same four input coefficients.
// There is no horizontal reduction. Preserve the separately rounded product,
// then the left-to-right sum of four terms, then the running FP32 subtotal.
// Only eligible if an exact local BLAS comparison selects this order.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
AETHER_EXPORT int aether_column_half_gemv_f32(
    const uint16_t* __restrict matrix, const float* __restrict input,
    float* __restrict output, int rows, int cols)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!matrix || !input || !output || rows <= 0 || cols <= 0 ||
        rows % 8 != 0 || cols % 4 != 0) return 0;
    constexpr int tile = 2048;
    const int count = 1 + (rows - 1) / tile;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(count, (int64_t)rows * cols, 262144))
#endif
    for (int block = 0; block < count; ++block) {
        const int begin = block * tile;
        const int end = begin + std::min(tile, rows - begin);
        std::fill(output + begin, output + end, 0.0f);
        for (int col = 0; col < cols; col += 4) {
            const __m256 x0 = _mm256_set1_ps(input[col]);
            const __m256 x1 = _mm256_set1_ps(input[col+1]);
            const __m256 x2 = _mm256_set1_ps(input[col+2]);
            const __m256 x3 = _mm256_set1_ps(input[col+3]);
            const uint16_t* p = matrix + static_cast<size_t>(col) * rows;
            for (int i = begin; i < end; i += 8) {
                const auto load = [&](size_t j) {
                    return _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(p + i + j * rows)));
                };
                __m256 part = _mm256_mul_ps(load(0), x0);
                part = _mm256_add_ps(part, _mm256_mul_ps(load(1), x1));
                part = _mm256_add_ps(part, _mm256_mul_ps(load(2), x2));
                part = _mm256_add_ps(part, _mm256_mul_ps(load(3), x3));
                _mm256_storeu_ps(output + i, _mm256_add_ps(_mm256_loadu_ps(output + i), part));
            }
        }
    }
    return 1;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif
#endif

// Single-query attention. Each KV head serves a contiguous group of queries.
//
// Online normalizer (Milakov & Gimelshein, https://arxiv.org/abs/1805.02867).
//   Per query head h:
//     m = -inf, l = 0, O = 0
//     for j in range(seq_len):
//       s_j = scale * dot(q_h, k_j)
//       m_new = max(m, s_j)
//       O = O * exp(m - m_new) + exp(s_j - m_new) * v_j  // rescale accumulator
//       l = l * exp(m - m_new) + exp(s_j - m_new)
//       m = m_new
//     output_h = O / l
//
// Each worker uses at most 512 double accumulators, independent of history length.
//
// q:    (num_q_heads, head_dim)
// k, v: (seq_len, num_kv_heads, head_dim)
// out:  (num_q_heads, head_dim)
static inline void attention_tile(
    const float* __restrict q_vec,
    const float* __restrict k,
    const float* __restrict v,
    float* __restrict out_vec,
    int kv_h, int num_kv_heads, int seq_len, int head_dim, int offset, int hd,
    float scale)
{
    float m_run = -INFINITY;
    float l_run = 0.0f;
    double acc[512];
    for (int d = 0; d < hd; ++d) acc[d] = 0.0;

    for (int j = 0; j < seq_len; ++j) {
        // k layout: (seq, num_kv_heads, head_dim)
        const float* k_vec = k + ((size_t)j * num_kv_heads + kv_h) * head_dim;
        float s = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            s += q_vec[d] * k_vec[d];
        s *= scale;

        const float m_new = (s > m_run) ? s : m_run;
        // One of the two finite exponents is exactly zero. Keep the
        // original IEEE subtraction for infinities and NaNs.
        const float exp_old = m_new == m_run && std::isfinite(m_run)
            ? 1.0f : std::exp(m_run - m_new);
        const float exp_new = m_new == s && std::isfinite(s)
            ? 1.0f : std::exp(s - m_new);

        const float* v_vec = v + ((size_t)j * num_kv_heads + kv_h) * head_dim + offset;
        for (int d = 0; d < hd; ++d)
            acc[d] = acc[d] * (double)exp_old + (double)exp_new * (double)v_vec[d];

        l_run = l_run * exp_old + exp_new;
        m_run = m_new;
    }

    const float inv_l = 1.0f / l_run;
    for (int d = 0; d < hd; ++d)
        out_vec[offset + d] = (float)(acc[d] * (double)inv_l);
}

AETHER_EXPORT void aether_flash_attn(
    const float* __restrict q,
    const float* __restrict k,
    const float* __restrict v,
    float* __restrict out,
    int num_q_heads, int num_kv_heads, int seq_len, int head_dim,
    float scale)
{
    if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads % num_kv_heads ||
        head_dim <= 0 || seq_len <= 0) return;
    const int kv_repeat = num_q_heads / num_kv_heads;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(num_q_heads, (int64_t)num_q_heads * seq_len * head_dim, 8192))
#endif
    for (int h = 0; h < num_q_heads; ++h) {
        // Unusual widths need more than one value tile. Each tile still
        // computes the score over the full query and key in the original order.
        for (int offset = 0; offset < head_dim; ) {
            const int width = std::min(512, head_dim - offset);
            attention_tile(q + (size_t)h * head_dim, k, v, out + (size_t)h * head_dim,
                           h / kv_repeat, num_kv_heads, seq_len, head_dim, offset, width, scale);
            offset += width;
        }
    }
}

// ── RoPE ──────────────────────────────────────────────────────────────────────
// Rotary position embedding, applied in-place over (seq, heads, head_dim).
// Pairs element d with d+half_dim (HuggingFace layout).
// OpenMP parallel over combined (seq * heads) iterations.
AETHER_EXPORT void aether_rope(
    float* __restrict x,
    const float* __restrict cos_table,
    const float* __restrict sin_table,
    int seq_len, int num_heads, int head_dim, int position_offset)
{
    const int half = head_dim / 2;
    const int total = seq_len * num_heads;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(use_team(total, (int64_t)total * head_dim, 16384))
#endif
    for (int sh = 0; sh < total; ++sh) {
        const int s = sh / num_heads;
        const int h = sh % num_heads;
        const int pos = s + position_offset;
        const float* cos_row = cos_table + (size_t)pos * half;
        const float* sin_row = sin_table + (size_t)pos * half;
        float* vec = x + ((size_t)s * num_heads + h) * head_dim;
        for (int d = 0; d < half; ++d) {
            const float lo = vec[d];
            const float hi = vec[d + half];
            vec[d]        = lo * cos_row[d] - hi * sin_row[d];
            vec[d + half] = hi * cos_row[d] + lo * sin_row[d];
        }
    }
}

// ── Dequantize: symmetric block-scaled integer ────────────────────────────────
// codes are stored biased by `bias`; out = (code - bias) * scale[block].
AETHER_EXPORT void aether_dequantize_symmetric(
    const uint8_t* __restrict codes,
    const float* __restrict scales,
    float* __restrict out,
    int64_t n, int block_size, float bias)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const int64_t block = i / block_size;
        out[i] = ((float)codes[i] - bias) * scales[block];
    }
}

// ── Dequantize: affine block-scaled integer ───────────────────────────────────
// out = (code - zero_point[block]) * scale[block].
AETHER_EXPORT void aether_dequantize_affine(
    const uint8_t* __restrict codes,
    const float* __restrict scales,
    const int16_t* __restrict zero_points,
    float* __restrict out,
    int64_t n, int block_size)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const int64_t block = i / block_size;
        out[i] = ((float)codes[i] - (float)zero_points[block]) * scales[block];
    }
}

// ── Fused dequantize + GEMV ───────────────────────────────────────────────────
// y = W_dequant * x, for W (rows x cols) quantized affine per block along cols.
// Fusing avoids materialising the dequantized weight matrix (Frantar et al. 2022).
// OpenMP parallel over output rows for multi-core decode throughput.
AETHER_EXPORT void aether_qgemv_affine(
    const uint8_t* __restrict codes,
    const float* __restrict scales,
    const int16_t* __restrict zero_points,
    const float* __restrict x,
    float* __restrict y,
    int rows, int cols, int block_size)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const size_t base = (size_t)r * cols;
        double acc = 0.0;
        for (int c = 0; c < cols; ++c) {
            const size_t idx = base + c;
            const int64_t block = (int64_t)(idx / block_size);
            const float w = ((float)codes[idx] - (float)zero_points[block]) * scales[block];
            acc += (double)w * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

// ── INT4 packed GEMV (4-bit weights, 2 elements per byte) ─────────────────────
// y = W4_dequant * x, W stored as uint8 with 2 INT4 values packed per byte.
// Each block of `block_size` weights shares one float32 scale and int8 zero.
//
// Dequantization (Gerganov GGML Q4_0, 2023; Frantar GPTQ 2022):
//   w_int4 = (byte >> shift) & 0x0F         (shift=0 for low nibble, 4 for high)
//   w_float = (w_int4 - zero_point) * scale
//
// This kernel processes 2 weights per byte, giving:
//   - 2x memory bandwidth vs INT8 GEMV
//   - 4-8x memory bandwidth vs FP32 GEMV
//   - ~2x decode token/s on memory-bandwidth-limited hardware
//
// codes:        packed uint8, length = (rows * cols) / 2
// scales:       float32 per block, length = (rows * cols) / block_size
// zero_points:  int8 per block (stored as int8), length = (rows * cols) / block_size
// x:            float32 input vector, length = cols
// y:            float32 output vector, length = rows
AETHER_EXPORT void aether_int4_gemv(
    const uint8_t* __restrict codes,
    const float*   __restrict scales,
    const int8_t*  __restrict zero_points,
    const float*   __restrict x,
    float*         __restrict y,
    int rows, int cols, int block_size)
{
    // Total elements in the weight matrix: rows * cols
    // Packed bytes per row: cols / 2 (2 int4 per byte)
    const int packed_cols = cols / 2;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const size_t byte_base = (size_t)r * packed_cols;
        double acc = 0.0;
        for (int c = 0; c < cols; c += 2) {
            const size_t byte_idx  = byte_base + c / 2;
            const uint8_t packed   = codes[byte_idx];
            // Low nibble = weight at column c, high nibble = weight at column c+1
            const int w0_raw = (int)(packed & 0x0F);
            const int w1_raw = (int)((packed >> 4) & 0x0F);
            // Block index is based on the global element index in the matrix
            const size_t elem0     = (size_t)r * cols + c;
            const size_t elem1     = elem0 + 1;
            const size_t blk0      = elem0 / block_size;
            const size_t blk1      = elem1 / block_size;
            const float  w0 = ((float)w0_raw - (float)zero_points[blk0]) * scales[blk0];
            const float  w1 = ((float)w1_raw - (float)zero_points[blk1]) * scales[blk1];
            acc += (double)w0 * (double)x[c];
            if (c + 1 < cols)
                acc += (double)w1 * (double)x[c + 1];
        }
        y[r] = (float)acc;
    }
}

// ── GeGLU activation ──────────────────────────────────────────────────────────
// out[i] = gate[i] * gelu(up[i]). Used by Gemma / Gemma-2 FFN blocks.
// GELU approximation: gelu(x) = 0.5*x*(1 + erf(x/sqrt(2)))
// Reference: Hendrycks & Gimpel 2016; Gemma technical report (Google 2024).
AETHER_EXPORT void aether_geglu(
    const float* __restrict gate,
    const float* __restrict up,
    float* __restrict out,
    int64_t n)
{
    static const float kSqrt2Inv = 0.7071067811865476f;  // 1/sqrt(2)
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float u = up[i];
        const float gelu_u = 0.5f * u * (1.0f + std::erff(u * kSqrt2Inv));
        out[i] = gate[i] * gelu_u;
    }
}

// ── Fused RMSNorm + SwiGLU-Linear (gate + up projections in one pass) ─────────
// Computes: norm_x = RMSNorm(x); gate = norm_x @ W_gate.T; up = norm_x @ W_up.T
//           out = silu(gate) * up
// Eliminates the intermediate normed-hidden buffer and fuses both FFN projections
// with the activation. Reference: Shazeer 2020 (GLU Variants), ClusterFusion 2025.
//
// x:       (rows, in_dim)  raw hidden states
// nw:      (in_dim,)       RMSNorm weight
// W_gate:  (ffn_dim, in_dim)
// W_up:    (ffn_dim, in_dim)
// out:     (rows, ffn_dim)
AETHER_EXPORT void aether_rmsnorm_swiglu_linear(
    const float* __restrict x,
    const float* __restrict nw,
    const float* __restrict W_gate,
    const float* __restrict W_up,
    float* __restrict out,
    int rows, int in_dim, int ffn_dim, float eps)
{
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* row = x + (size_t)r * in_dim;
        // Step 1: RMSNorm scale factor
        double sum_sq = 0.0;
        for (int c = 0; c < in_dim; ++c)
            sum_sq += (double)row[c] * (double)row[c];
        const float inv = 1.0f / std::sqrt((float)(sum_sq / (double)in_dim) + eps);
        // Step 2: Compute gate and up projections, apply SwiGLU activation fused
        float* out_row = out + (size_t)r * ffn_dim;
        for (int f = 0; f < ffn_dim; ++f) {
            const float* wg = W_gate + (size_t)f * in_dim;
            const float* wu = W_up   + (size_t)f * in_dim;
            double gate_acc = 0.0;
            double up_acc   = 0.0;
            for (int c = 0; c < in_dim; ++c) {
                const float normed = row[c] * inv * nw[c];
                gate_acc += (double)normed * (double)wg[c];
                up_acc   += (double)normed * (double)wu[c];
            }
            const float g = (float)gate_acc;
            out_row[f] = (g / (1.0f + std::exp(-g))) * (float)up_acc;  // silu(gate) * up
        }
    }
}

// ── Argmax ────────────────────────────────────────────────────────────────────
// Greedy token selection over a logit vector.
// Preserve the first maximal index, including ties across thread partitions.
// The emitted C ABI must obey the same contract as ndarray.argmax.
AETHER_EXPORT int64_t aether_argmax(const float* __restrict x, int64_t n)
{
    if (n <= 0) return -1;
    int64_t best = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (std::isnan(x[i])) return i;
        if (x[i] > x[best]) best = i;
    }
    return best;
}
"""


# ── Compilation and dispatch ──────────────────────────────────────────────────

_F32_CHECKED = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_F32_DTYPE = np.dtype(np.float32)


class _Float32Buffer:
    """Adapt a dense host array for the duration of a synchronous native call."""

    @staticmethod
    def from_param(array: Any) -> Any:
        """Borrow the array's buffer and keep its owner alive through ctypes."""
        if (
            type(array) is np.ndarray
            and array.dtype == _F32_DTYPE
            and array.flags.c_contiguous
            and array.flags.writeable
            and array.flags.aligned
            and array.size
        ):
            # from_buffer holds the export, including the byte offset of a
            # contiguous slice. byref keeps it alive while the GIL is released.
            # Never cache an address or reinterpret a raw Python integer.
            return ctypes.byref(ctypes.c_float.from_buffer(array))
        # In particular read-only mmap weights cannot export writable buffers.
        # NumPy retains its original dtype and C-layout checks for these cases.
        return _F32_CHECKED.from_param(array)


_F32 = _Float32Buffer
_U8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
_I16 = np.ctypeslib.ndpointer(dtype=np.int16, flags="C_CONTIGUOUS")

#: ctypes signatures for every exported kernel.
_SIGNATURES: dict[str, tuple[type | object, list[type | object]]] = {
    "aether_rmsnorm": (None, [_F32, _F32, _F32, ctypes.c_int, ctypes.c_int, ctypes.c_float]),
    "aether_rmsnorm_linear": (
        None,
        [_F32, _F32, _F32, _F32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float],
    ),
    "aether_silu": (None, [_F32, _F32, ctypes.c_int64]),
    "aether_swiglu": (None, [_F32, _F32, _F32, ctypes.c_int64]),
    "aether_softmax": (None, [_F32, _F32, ctypes.c_int, ctypes.c_int]),
    "aether_softmax_owned": (None, [_F32, ctypes.c_int, ctypes.c_int]),
    "aether_swiglu_owned": (None, [_F32, _F32, ctypes.c_int64]),
    "aether_sgemm": (None, [_F32, _F32, _F32, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
    # Fast M=1 decode path: avoids tile setup overhead of full SGEMM.
    "aether_sgemv": (None, [_F32, _F32, _F32, ctypes.c_int, ctypes.c_int]),
    # Historical symbol for the single-query online softmax kernel.
    "aether_flash_attn": (
        None,
        [
            _F32,
            _F32,
            _F32,
            _F32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ],
    ),
    "aether_rope": (
        None,
        [_F32, _F32, _F32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int],
    ),
    "aether_dequantize_symmetric": (
        None,
        [_U8, _F32, _F32, ctypes.c_int64, ctypes.c_int, ctypes.c_float],
    ),
    "aether_dequantize_affine": (
        None,
        [_U8, _F32, _I16, _F32, ctypes.c_int64, ctypes.c_int],
    ),
    "aether_qgemv_affine": (
        None,
        [_U8, _F32, _I16, _F32, _F32, ctypes.c_int, ctypes.c_int, ctypes.c_int],
    ),
    # INT4 packed GEMV: 2x memory bandwidth vs INT8, ~2x decode tok/s on bandwidth-limited HW.
    # Research: Gerganov GGML Q4_0 (2023), Frantar GPTQ (2022).
    "aether_int4_gemv": (
        None,
        [
            _U8,  # codes: packed int4, shape (rows*cols/2,)
            _F32,  # scales: float32 per block
            np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS"),  # zero_points
            _F32,  # x: input vector
            _F32,  # y: output vector
            ctypes.c_int,  # rows
            ctypes.c_int,  # cols
            ctypes.c_int,  # block_size
        ],
    ),
    # GeGLU activation for Gemma/Gemma-2 FFN (Hendrycks 2016, Google Gemma 2024).
    "aether_geglu": (None, [_F32, _F32, _F32, ctypes.c_int64]),
    # Fused RMSNorm+SwiGLU+Linear: eliminates 2 intermediate buffers per FFN block.
    # Research: Shazeer 2020 (GLU Variants), ClusterFusion NeurIPS 2025.
    "aether_rmsnorm_swiglu_linear": (
        None,
        [_F32, _F32, _F32, _F32, _F32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float],
    ),
    "aether_argmax": (ctypes.c_int64, [_F32, ctypes.c_int64]),
}


def _cache_dir() -> Path:
    """Directory holding compiled kernel libraries."""
    override = os.environ.get("AETHER_KERNEL_CACHE")
    base = Path(override) if override else Path(tempfile.gettempdir()) / "aether_kernels"
    base.mkdir(parents=True, exist_ok=True)
    return base


_PACKAGED_CACHE_LOCK = threading.Lock()


def _cache_packaged_library(payload: bytes, suffix: str, identity: dict[str, Any]) -> Path:
    """Keep verified executable bytes in host cache independently of their AEG.

    Writes use a sibling temporary file and atomic replacement. Concurrent
    processes may publish the same bytes; an already loaded, verified winner
    is reused rather than replaced. The source artifact remains removable, and
    later emission does not depend on a POSIX library's unlinked source path.
    """
    payload_digest = hashlib.sha256(payload).hexdigest()
    key = hashlib.sha256(
        (payload_digest + json.dumps(identity, sort_keys=True)).encode()
    ).hexdigest()
    with _PACKAGED_CACHE_LOCK:
        directory = _cache_dir()
        destination = directory / f"aether_packaged_{key}{suffix}"
        if destination.is_file():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != payload_digest:
                raise NativeKernelError(
                    f"cached packaged native library hash mismatch: {destination}"
                )
            return destination.resolve()
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="aether_packaged_", suffix=".tmp", dir=directory, delete=False
            ) as staged:
                temporary = Path(staged.name)
                staged.write(payload)
                staged.flush()
                os.fsync(staged.fileno())
            try:
                os.replace(temporary, destination)
            except OSError:
                if (
                    not destination.is_file()
                    or hashlib.sha256(destination.read_bytes()).hexdigest() != payload_digest
                ):
                    raise
            return destination.resolve()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


@dataclass
class NativeCPUKernels:
    """Compiles and dispatches the native CPU kernels.

    Every method falls back to a numpy reference when no compiler is available, so
    behaviour is identical with or without a toolchain — only speed differs. Check
    :attr:`is_native` to see which path is active.
    """

    toolchain: CompilerToolchain | None = None
    #: Populated after a successful build.
    library_path: Path | None = None
    _lib: ctypes.CDLL | None = field(default=None, repr=False)
    _build_error: str | None = field(default=None, repr=False)
    _library_build_identity: dict[str, Any] | None = field(default=None, repr=False)
    _discovery_failures: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.toolchain is None:
            self.toolchain = detect_toolchain()
            self._discovery_failures = compiler_probe_failures()
        elif not self.toolchain.is_msvc:
            # Explicitly supplied toolchains must obey the same ISA contract as
            # discovered toolchains, including on anonymous Unix CPU hosts.
            self.toolchain = replace(
                self.toolchain, base_flags=_process_codegen_flags(self.toolchain.base_flags)
            )
            self.toolchain = _configure_linker_policy(self.toolchain)

    @classmethod
    def reference(cls) -> "NativeCPUKernels":
        """Create an independent NumPy provider without probing a compiler."""
        kernels = cls(toolchain=CompilerToolchain("disabled", ""))
        kernels.toolchain = None
        return kernels

    def independent(self) -> "NativeCPUKernels":
        """Own provider state without changing the process-wide host provider.

        Immutable toolchain settings and an already loaded host library can be
        shared. Loading an artifact then replaces only this provider's handle,
        path and build identity. No compiler is reprobed or tensor copied.
        """
        kernels = type(self).reference()
        kernels.toolchain = self.toolchain
        kernels.library_path = self.library_path
        kernels._lib = self._lib
        kernels._build_error = self._build_error
        kernels._library_build_identity = (
            dict(self._library_build_identity)
            if self._library_build_identity is not None else None
        )
        kernels._discovery_failures = dict(self._discovery_failures)
        return kernels

    # ── Build ────────────────────────────────────────────────────────────────

    @property
    def is_native(self) -> bool:
        """True when compiled kernels are loaded and in use."""
        return self._lib is not None

    @property
    def build_error(self) -> str | None:
        """Why compilation failed, when it did."""
        return self._build_error

    def build_identity(self) -> dict[str, Any]:
        """Platform, ISA and compiler contract of the loaded or proposed library.

        SDK environment contents are represented by a digest, not published in
        artifacts. Host-specialized output is deliberately reused only on the
        same CPU identity; a portable AEG can still recompile or use NumPy.
        """
        if self._library_build_identity is not None:
            return dict(self._library_build_identity)
        from aether.backends.capabilities import cpu_runtime_features

        features = cpu_runtime_features()
        flags = self.toolchain.base_flags if self.toolchain else ()
        compiler_env = self.toolchain.subprocess_environment() if self.toolchain else None
        environment = compiler_env or os.environ
        relevant = {
            name: environment.get(name, "")
            for name in ("PATH", "INCLUDE", "LIB", "LIBPATH", "CL", "_CL_", "CXXFLAGS", "LDFLAGS")
        }
        native = any(flag in {"-march=native", "-mcpu=native"} for flag in flags) or bool(
            self.toolchain and self.toolchain.is_msvc and (relevant["CL"] or relevant["_CL_"])
        )
        required = sorted(name for name, enabled in features.items() if enabled) if native else []
        for feature, option, dependencies in _EXPLICIT_X86_ISA:
            if option in flags:
                required.extend((feature, *dependencies))
        for flag in flags:
            if flag.lower() == "/arch:avx2":
                required.append("avx2")
            elif flag.lower() == "/arch:avx512":
                required.append("avx512f")
        compiler: dict[str, Any] = {}
        if self.toolchain is not None:
            executable = Path(self.toolchain.executable)
            compiler = {
                "name": self.toolchain.name,
                "executable": str(executable.resolve()),
                "flags": list(flags),
                "is_msvc": self.toolchain.is_msvc,
                "link_flags": list(self.toolchain.link_flags),
                "linker_policy": self.toolchain.linker_policy,
            }
            try:
                info = executable.stat()
                compiler.update(size_bytes=info.st_size, modified_ns=info.st_mtime_ns)
            except OSError:
                compiler["file_identity"] = "unavailable"
        return {
            "schema_version": 1,
            "build_recipe": _BUILD_RECIPE_VERSION,
            "platform": platform.system().lower(),
            "machine": _normalized_machine(),
            "pointer_bits": struct.calcsize("P") * 8,
            "isa_policy": "host_native" if native else "architecture_baseline",
            "host_cpu_signature": _host_cpu_signature(features) if native else None,
            "required_cpu_features": sorted(set(required)),
            "source_sha256": hashlib.sha256(CPU_KERNEL_SOURCE.encode()).hexdigest(),
            "compiler": compiler,
            "environment_sha256": hashlib.sha256(
                json.dumps(relevant, sort_keys=True).encode()
            ).hexdigest(),
        }

    def ensure_compiled(self) -> bool:
        """Compile and load the kernel library, reusing a cached build if present.

        Returns:
            True when native kernels are available, False when the numpy
            reference path will be used instead.
        """
        if self._lib is not None:
            return True
        if self.toolchain is None:
            self._build_error = (
                "installed host C++ compilers failed build/load checks: "
                + "; ".join(
                    f"{name}: {reason}" for name, reason in self._discovery_failures.items()
                )
                if self._discovery_failures
                else "no host C++ compiler found"
            )
            return False

        identity = self.build_identity()
        incompatibility = library_compatibility_error(identity)
        if incompatibility:
            self._build_error = incompatibility
            logger.warning("Native CPU build is not safe for this process: %s", incompatibility)
            return False
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        library = _cache_dir() / f"aether_cpu_{digest}{self.toolchain.library_suffix}"

        if not library.exists() and not self._compile(library):
            return False

        try:
            loaded = _open_shared_library(library, self.toolchain)
            self._lib = loaded
            self._bind_signatures()
        except (OSError, NativeKernelError) as exc:
            self._lib = None
            _release_library(locals().get("loaded"))
            self._build_error = f"could not load {library}: {exc}"
            logger.warning("Failed to load native kernels: %s", exc)
            return False

        self.library_path = library
        self._library_build_identity = identity
        self._build_error = None
        logger.info("Native CPU kernels loaded from %s", library.name)
        return True

    def load_library(
        self,
        library_path: str | Path,
        expected_sha256: str | None = None,
        build_identity: dict[str, Any] | None = None,
    ) -> bool:
        """Load a verified native library carried by an AEG artifact.

        The AEG loader performs manifest validation before calling this method;
        the optional digest check is retained here as a second boundary for
        callers that use the kernel provider directly. A supported build identity
        is required before loading, including for direct callers. The library is bound
        through the same signatures as the compiler cache path, so packaged
        kernels are actually executed by the CPU engine rather than merely
        listed in metadata.
        """
        path = Path(library_path).resolve()
        incompatibility = library_compatibility_error(build_identity)
        if incompatibility:
            self._build_error = incompatibility
            return False
        assert isinstance(build_identity, dict)
        if not path.is_file():
            self._build_error = f"native kernel library does not exist: {path}"
            return False
        try:
            payload = path.read_bytes()
        except OSError as exc:
            self._build_error = f"could not read packaged native kernels from {path}: {exc}"
            return False
        if expected_sha256:
            digest = hashlib.sha256(payload).hexdigest()
            expected = expected_sha256.removeprefix("sha256:")
            if digest.lower() != expected.lower():
                self._build_error = f"native kernel library hash mismatch for {path}"
                return False
        try:
            # A packaged library is loaded through the same dependency-resolving
            # path as a locally compiled one: an AEG built on a MinGW host carries
            # the same OpenMP import.
            # POSIX can unlink a loaded library while its code remains mapped;
            # emitters still need live executable bytes for later compilation.
            # Windows additionally requires this copy to leave the AEG removable.
            loaded_path = _cache_packaged_library(payload, path.suffix, build_identity)
            dependencies = self.toolchain
            if dependencies is None and os.name == "nt":
                dependencies = _packaged_windows_dependency_hint(build_identity)
            library = _open_shared_library(loaded_path, dependencies)
            previous = self._lib
            self._lib = library
            try:
                self._bind_signatures()
            except Exception:
                self._lib = previous
                raise
        except (OSError, NativeKernelError) as exc:
            if "library" in locals():
                _release_library(library)
            self._build_error = f"could not load packaged native kernels from {path}: {exc}"
            return False
        self.library_path = loaded_path
        self._library_build_identity = dict(build_identity) if build_identity is not None else None
        self._build_error = None
        logger.info("Loaded packaged native CPU kernels from %s", path.name)
        return True

    def _compile(self, output: Path) -> bool:
        """Compile the kernel source into ``output``."""
        assert self.toolchain is not None
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "aether_cpu_kernels.cpp"
            source.write_text(CPU_KERNEL_SOURCE, encoding="utf-8")
            staged = Path(tmp) / output.name
            command = self.toolchain.build_command(source, staged)
            try:
                result = subprocess.run(  # noqa: S603  # nosec B603 - argv from detected toolchain
                    command,
                    capture_output=True,
                    timeout=180,
                    cwd=tmp,
                    check=False,
                    text=True,
                    env=self.toolchain.subprocess_environment(),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                self._build_error = f"compiler invocation failed: {exc}"
                logger.warning("Kernel compilation failed: %s", exc)
                return False

            if result.returncode != 0 or not staged.exists():
                self._build_error = (result.stderr or result.stdout or "unknown error").strip()[
                    :500
                ]
                logger.warning("Kernel compilation failed: %s", self._build_error)
                return False

            # Move into the cache only once the build succeeded, so a failed or
            # concurrent build never leaves a partial library behind.
            try:
                shutil.move(str(staged), str(output))
            except OSError:
                # Another process may have won the race; that is fine.
                if not output.exists():
                    self._build_error = "could not install compiled library into cache"
                    return False
        return True

    def _bind_signatures(self) -> None:
        """Attach argument and return types to every exported symbol."""
        assert self._lib is not None
        for symbol, (restype, argtypes) in _SIGNATURES.items():
            try:
                function = getattr(self._lib, symbol)
            except AttributeError:
                msg = f"compiled library is missing symbol '{symbol}'"
                raise NativeKernelError(msg) from None
            function.restype = restype
            function.argtypes = argtypes

    # ── Kernels ──────────────────────────────────────────────────────────────

    def rmsnorm(self, x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Root-mean-square layer normalisation over the last axis."""
        arr = np.ascontiguousarray(x, dtype=np.float32)
        w = np.ascontiguousarray(weight, dtype=np.float32)
        rows = int(arr.size // arr.shape[-1])
        cols = int(arr.shape[-1])
        if w.size != cols:
            msg = f"weight has {w.size} elements but last axis is {cols}"
            raise ValueError(msg)
        if not self.ensure_compiled():
            variance = np.mean(arr.astype(np.float64) ** 2, axis=-1, keepdims=True)
            return (arr / np.sqrt(variance + eps) * w).astype(np.float32)
        out = np.empty_like(arr)
        self._lib.aether_rmsnorm(arr, w, out, rows, cols, eps)  # type: ignore[union-attr]
        return out

    def silu(self, x: np.ndarray) -> np.ndarray:
        """SiLU / Swish activation."""
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if not self.ensure_compiled():
            return (arr / (1.0 + np.exp(-arr.astype(np.float64)))).astype(np.float32)
        out = np.empty_like(arr)
        self._lib.aether_silu(arr, out, arr.size)  # type: ignore[union-attr]
        return out

    def swiglu(self, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        """SwiGLU FFN activation: ``silu(gate) * up``."""
        g = np.ascontiguousarray(gate, dtype=np.float32)
        u = np.ascontiguousarray(up, dtype=np.float32)
        if g.shape != u.shape:
            msg = f"gate shape {g.shape} does not match up shape {u.shape}"
            raise ValueError(msg)
        if not self.ensure_compiled():
            # Preserve the reference's FP64 evaluation and single final cast.
            # Only the private conversion buffer is writable, even if g and u alias.
            scratch = np.negative(g, dtype=np.float64)
            np.exp(scratch, out=scratch)
            np.add(scratch, 1.0, out=scratch)
            np.divide(g, scratch, out=scratch)
            np.multiply(scratch, u, out=scratch)
            return scratch.astype(np.float32)
        out = np.empty_like(g)
        self._lib.aether_swiglu(g, u, out, g.size)  # type: ignore[union-attr]
        return out

    def swiglu_owned(self, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        """Consume the private output of a dense projection. Keep views read-only."""
        if not (
            gate.dtype == up.dtype == np.float32 and gate.shape == up.shape
            and gate.flags.c_contiguous and up.flags.c_contiguous
            and gate.flags.owndata and gate.flags.writeable
            and not np.may_share_memory(gate, up) and self.ensure_compiled()
        ):
            return self.swiglu(gate, up)
        self._lib.aether_swiglu_owned(gate, up, gate.size)
        return gate

    def softmax_owned(self, scores: np.ndarray) -> np.ndarray:
        """Reuse a private FP32 score tile after masking has finished."""
        if not (scores.dtype == np.float32 and scores.flags.c_contiguous and scores.flags.writeable):
            return self.softmax(scores)
        cols = scores.shape[-1]
        if not cols:
            raise ValueError("empty attention rows")
        if self.ensure_compiled():
            self._lib.aether_softmax_owned(scores.reshape(-1), scores.size // cols, cols)
        else:
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
        return scores

    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Numerically stable row-wise softmax over the last axis."""
        arr = np.ascontiguousarray(x, dtype=np.float32)
        rows = int(arr.size // arr.shape[-1])
        cols = int(arr.shape[-1])
        if not self.ensure_compiled():
            # Only the output is writable. Reuse it through both elementwise
            # stages so callers can keep their scores without three temporaries.
            out = arr - arr.max(axis=-1, keepdims=True)
            np.exp(out, out=out)
            out /= out.sum(axis=-1, keepdims=True)
            return out
        out = np.empty_like(arr)
        self._lib.aether_softmax(arr.reshape(-1), out.reshape(-1), rows, cols)  # type: ignore[union-attr]
        return out

    def sgemm(self, a: np.ndarray, b: np.ndarray, force_native: bool = False) -> np.ndarray:
        """Single-precision matrix multiply ``a @ b``.

        GEMM is delegated to NumPy/BLAS for prefill and single-token decode;
        this avoids the portable C++ SGEMV path, which can be substantially
        slower than the host BLAS for large language-model projections.  The
        native implementation remains available through ``force_native``.

        Matmul already allocates its result. Reuse that FP32 allocation instead
        of copying it after every projection; output remains independent of
        both operands. https://numpy.org/doc/1.26/reference/generated/numpy.matmul.html

        Args:
            a: Left matrix, shape ``(M, K)``.
            b: Right matrix, shape ``(K, N)``.
            force_native: Use the compiled C++ kernel even when BLAS is available.

        Returns:
            The product as a float32 array of shape ``(M, N)``.
        """
        lhs = (
            a
            if isinstance(a, np.ndarray) and a.dtype == np.float32
            else np.asarray(a, dtype=np.float32)
        )
        rhs = (
            b
            if isinstance(b, np.ndarray) and b.dtype == np.float32
            else np.asarray(b, dtype=np.float32)
        )
        if lhs.ndim != 2 or rhs.ndim != 2:
            msg = f"sgemm requires 2-D inputs, got {lhs.ndim}-D and {rhs.ndim}-D"
            raise ValueError(msg)
        if lhs.shape[1] != rhs.shape[0]:
            msg = f"shapes {lhs.shape} and {rhs.shape} are not aligned for matmul"
            raise ValueError(msg)
        # Single-token decode is a matrix-vector operation, but the bundled
        # portable SGEMV kernel can be substantially slower than the host's
        # BLAS for large language-model projections (especially the
        # vocabulary head).  Use NumPy's BLAS-backed matmul here so CPU
        # generation remains responsive across hosts; retain the native
        # implementation as an explicit API through ``sgemv``.
        if lhs.shape[0] == 1 or not force_native or not self.ensure_compiled():
            product: np.ndarray[Any, np.dtype[np.float32]] = (lhs @ rhs).astype(
                np.float32, copy=False
            )
            return product
        lhs_c = np.ascontiguousarray(lhs)
        rhs_c = np.ascontiguousarray(rhs)
        m, k = lhs_c.shape
        n = rhs_c.shape[1]
        out = np.empty((m, n), dtype=np.float32)
        self._lib.aether_sgemm(lhs_c.reshape(-1), rhs_c.reshape(-1), out.reshape(-1), m, n, k)  # type: ignore[union-attr]
        return out

    def sgemv(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Fast single-precision matrix-vector product ``w @ x``.

        Optimised for the M=1 decode step where each weight projection is a
        single vector.  Uses the native ``aether_sgemv`` kernel (parallel over
        output rows) when compiled, otherwise falls back to numpy.

        Args:
            w: Weight matrix, shape ``(out_dim, in_dim)``.
            x: Input vector, shape ``(in_dim,)``.

        Returns:
            Output vector of shape ``(out_dim,)``.
        """
        w_c = np.ascontiguousarray(w, dtype=np.float32)
        x_c = np.ascontiguousarray(x.reshape(-1), dtype=np.float32)
        if w_c.ndim != 2 or w_c.shape[1] != x_c.size:
            msg = f"sgemv: weight {w_c.shape} and vector ({x_c.size},) are not aligned"
            raise ValueError(msg)
        rows, cols = w_c.shape
        if not self.ensure_compiled():
            return (w_c @ x_c).astype(np.float32)
        out = np.empty(rows, dtype=np.float32)
        self._lib.aether_sgemv(w_c.reshape(-1), x_c, out, rows, cols)  # type: ignore[union-attr]
        return out

    def rmsnorm_linear(
        self,
        x: np.ndarray,
        norm_weight: np.ndarray,
        proj_weight: np.ndarray,
        eps: float = 1e-5,
    ) -> np.ndarray:
        """Fused RMSNorm + linear projection in one pass.

        Eliminates the intermediate normalised-hidden-state buffer that would
        otherwise be allocated between the norm and the QKV projection.  When
        native kernels are unavailable, falls back to separate norm and matmul.

        Args:
            x:           Input tensor, shape ``(seq, hidden)``.
            norm_weight: RMSNorm scale vector, shape ``(hidden,)``.
            proj_weight: Projection weight, shape ``(out_dim, hidden)``.
            eps:         RMSNorm epsilon.

        Returns:
            Projected output of shape ``(seq, out_dim)``.
        """
        arr = np.ascontiguousarray(x, dtype=np.float32)
        nw = np.ascontiguousarray(norm_weight, dtype=np.float32)
        pw = np.ascontiguousarray(proj_weight, dtype=np.float32)
        rows = int(arr.size // arr.shape[-1])
        in_dim = int(arr.shape[-1])
        if pw.ndim != 2 or pw.shape[1] != in_dim:
            msg = f"proj_weight shape {pw.shape} incompatible with in_dim {in_dim}"
            raise ValueError(msg)
        out_dim = pw.shape[0]
        if not self.ensure_compiled():
            # Reference: separate norm + matmul
            var = np.mean(arr.astype(np.float64) ** 2, axis=-1, keepdims=True)
            normed = (arr / np.sqrt(var + eps) * nw).astype(np.float32)
            return (normed @ pw.T).astype(np.float32)
        out = np.empty((rows, out_dim), dtype=np.float32)
        self._lib.aether_rmsnorm_linear(  # type: ignore[union-attr]
            arr.reshape(-1),
            nw,
            pw.reshape(-1),
            out.reshape(-1),
            rows,
            in_dim,
            out_dim,
            eps,
        )
        return out

    def flash_attn(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        num_kv_heads: int,
        scale: float | None = None,
    ) -> np.ndarray:
        """Single-query online attention with shared KV heads.

        The native accumulator streams over history. The NumPy path needs
        one score per query head and position, without replication of K or V.

        Args:
            q:           Query tensor, shape ``(num_q_heads, head_dim)``.
            k:           Key cache, shape ``(seq_len, num_kv_heads, head_dim)``.
            v:           Value cache, shape ``(seq_len, num_kv_heads, head_dim)``.
            num_kv_heads: Number of key/value heads (GQA).
            scale:       Attention scale; defaults to ``1/sqrt(head_dim)``.

        Returns:
            Output tensor of shape ``(num_q_heads, head_dim)``.
        """
        import math

        q_c = np.ascontiguousarray(q, dtype=np.float32)
        k_c = np.ascontiguousarray(k, dtype=np.float32)
        v_c = np.ascontiguousarray(v, dtype=np.float32)
        if q_c.ndim != 2 or k_c.ndim != 3 or v_c.ndim != 3:
            raise ValueError("flash_attn: q must be 2-D, k/v must be 3-D")
        num_q_heads, head_dim = q_c.shape
        seq_len = k_c.shape[0]
        if min(num_q_heads, num_kv_heads, head_dim, seq_len) <= 0:
            raise ValueError("flash_attn: head counts, width and sequence length must be positive")
        if k_c.shape != v_c.shape:
            raise ValueError("flash_attn: k and v shapes must match")
        if k_c.shape[1] != num_kv_heads or k_c.shape[2] != head_dim:
            raise ValueError(
                f"flash_attn: k shape {k_c.shape} incompatible with "
                f"num_kv_heads={num_kv_heads}, head_dim={head_dim}"
            )
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("flash_attn: num_q_heads must be divisible by num_kv_heads")
        _scale = float(scale) if scale is not None else 1.0 / math.sqrt(head_dim)
        # An older AEG can contain a platform-compatible library that writes
        # only the first 512 channels. Never feed it a wider head.
        native = self.ensure_compiled()
        if native and head_dim > 512:
            native = (self._library_build_identity or {}).get("source_sha256") == hashlib.sha256(
                CPU_KERNEL_SOURCE.encode()
            ).hexdigest()
        if not native:
            groups = q_c.reshape(num_kv_heads, num_q_heads // num_kv_heads, head_dim)
            # Keep the old time-major score layout. Making time contiguous
            # can switch NumPy's sum to a different reduction order.
            scores = np.einsum("grd,sgd->sgr", groups, k_c, order="C").transpose(1, 2, 0)
            scores *= _scale
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            return np.einsum("grs,sgd->grd", scores, v_c).reshape(q_c.shape)
        out = np.empty_like(q_c)
        self._lib.aether_flash_attn(  # type: ignore[union-attr]
            q_c,
            k_c,
            v_c,
            out,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            _scale,
        )
        return out

    def rope(
        self,
        x: np.ndarray,
        cos_table: np.ndarray,
        sin_table: np.ndarray,
        position_offset: int = 0,
    ) -> np.ndarray:
        """Apply rotary position embeddings to ``(seq, heads, head_dim)``."""
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.ndim != 3:
            msg = f"rope expects (seq, heads, head_dim), got shape {arr.shape}"
            raise ValueError(msg)
        seq_len, num_heads, head_dim = arr.shape
        if head_dim % 2 != 0:
            msg = f"head_dim must be even for RoPE, got {head_dim}"
            raise ValueError(msg)
        cos = np.ascontiguousarray(cos_table, dtype=np.float32)
        sin = np.ascontiguousarray(sin_table, dtype=np.float32)
        half = head_dim // 2
        if (position_offset < 0 or cos.ndim != 2 or sin.ndim != 2
                or cos.shape[1] < half or sin.shape[1] < half
                or position_offset + seq_len > min(cos.shape[0], sin.shape[0])):
            raise ValueError("RoPE tables must cover the requested positions with half the head width")
        # Native row offsets assume a tightly packed half-width table. Wider
        # factor rows also work through the existing strided NumPy slices.
        if cos.shape[1] != half or sin.shape[1] != half or not self.ensure_compiled():
            out = arr.copy()
            c = cos[position_offset : position_offset + seq_len, :half][:, None, :]
            s = sin[position_offset : position_offset + seq_len, :half][:, None, :]
            lo, hi = arr[..., :half], arr[..., half:]
            out[..., :half] = lo * c - hi * s
            out[..., half:] = hi * c + lo * s
            return out
        out = arr.copy()
        self._lib.aether_rope(  # type: ignore[union-attr]
            out,
            cos,
            sin,
            seq_len,
            num_heads,
            head_dim,
            position_offset,
        )
        return out

    def argmax(self, logits: np.ndarray) -> int:
        """Index of the largest logit — greedy token selection."""
        arr = np.ascontiguousarray(logits, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            msg = "argmax on an empty array"
            raise ValueError(msg)
        # NumPy dispatches to the host's vectorized reduction. This also
        # bypasses the nondeterministic tie break in older packaged libraries.
        return int(arr.argmax())

    def dequantize(self, tensor: object) -> np.ndarray:
        """Dequantize a :class:`~aether.quantization.formats.QuantizedTensor`.

        Falls back to the pure-Python codec path when native kernels are
        unavailable or the format is not one of the block-integer families.
        """
        from aether.quantization.codecs import AffineIntCodec, SymmetricIntCodec, get_codec
        from aether.quantization.formats import dequantize_tensor

        codec = get_codec(tensor.precision)  # type: ignore[attr-defined]
        native_eligible = (
            self.ensure_compiled()
            and isinstance(codec, (AffineIntCodec, SymmetricIntCodec))
            and getattr(tensor, "packed", False) is False
        )
        if not native_eligible:
            return dequantize_tensor(tensor)  # type: ignore[arg-type]

        codes = np.ascontiguousarray(tensor.data, dtype=np.uint8).reshape(-1)  # type: ignore[attr-defined]
        scales = np.ascontiguousarray(tensor.scales, dtype=np.float32)  # type: ignore[attr-defined]
        total = int(tensor.num_elements)  # type: ignore[attr-defined]
        out = np.empty(total, dtype=np.float32)
        block_size = int(tensor.block_size)  # type: ignore[attr-defined]

        if isinstance(codec, AffineIntCodec):
            zero_points = np.ascontiguousarray(tensor.zero_points, dtype=np.int16)  # type: ignore[attr-defined]
            self._lib.aether_dequantize_affine(  # type: ignore[union-attr]
                codes, scales, zero_points, out, total, block_size
            )
        else:
            bias = float(1 << (codec.bits - 1))
            self._lib.aether_dequantize_symmetric(  # type: ignore[union-attr]
                codes, scales, out, total, block_size, bias
            )
        return out.reshape(tensor.shape)  # type: ignore[attr-defined]

    def int4_gemv(
        self,
        codes: np.ndarray,
        scales: np.ndarray,
        zero_points: np.ndarray,
        x: np.ndarray,
        rows: int,
        cols: int,
        block_size: int,
    ) -> np.ndarray:
        """INT4-packed matrix-vector product: ``W_q4 @ x``.

        Uses 4-bit quantized weights packed at 2 values per byte (Q4_0/Q4_K
        style).  This is 2x more memory-bandwidth efficient than INT8 GEMV and
        delivers roughly 2x higher decode token/s on bandwidth-limited hardware.

        Args:
            codes:       Packed uint8 array, shape ``(rows * cols // 2,)``.
            scales:      Float32 per-block scales, length ``rows*cols//block_size``.
            zero_points: Int8 per-block zero-points, same length as ``scales``.
            x:           Input activation vector, shape ``(cols,)``.
            rows, cols:  Weight matrix logical dimensions.
            block_size:  Number of elements per quantization block.

        Returns:
            Output vector of shape ``(rows,)``.

        Research: Gerganov GGML Q4_0 (2023), Frantar GPTQ (2022).
        """
        codes_c = np.ascontiguousarray(codes, dtype=np.uint8).reshape(-1)
        scales_c = np.ascontiguousarray(scales, dtype=np.float32)
        zp_c = np.ascontiguousarray(zero_points, dtype=np.int8)
        x_c = np.ascontiguousarray(x.reshape(-1), dtype=np.float32)
        out = np.empty(rows, dtype=np.float32)
        if not self.ensure_compiled():
            # Reference: unpack int4, dequantize, then dot product
            n = rows * cols
            dequant = np.empty(n, dtype=np.float32)
            for i in range(0, n, 2):
                byte_idx = i // 2
                packed = int(codes_c[byte_idx])
                for shift, offset in ((0, i), (4, i + 1)):
                    if offset < n:
                        raw = (packed >> shift) & 0x0F
                        blk = offset // block_size
                        dequant[offset] = (raw - float(zp_c[blk])) * float(scales_c[blk])
            w = dequant.reshape(rows, cols)
            return (w @ x_c).astype(np.float32)
        self._lib.aether_int4_gemv(  # type: ignore[union-attr]
            codes_c, scales_c, zp_c, x_c, out, rows, cols, block_size
        )
        return out

    def geglu(self, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        """GeGLU FFN activation: ``gate * gelu(up)``.

        Used by Gemma and Gemma-2 FFN blocks.  Falls back to a numpy
        reference when native kernels are unavailable.

        Args:
            gate: Gate projection output, shape ``(*,)``.
            up:   Up projection output, same shape as ``gate``.

        Returns:
            Activated FFN intermediate, same shape.

        Research: Hendrycks & Gimpel 2016; Google Gemma (2024).
        """
        g = np.ascontiguousarray(gate, dtype=np.float32)
        u = np.ascontiguousarray(up, dtype=np.float32)
        if g.shape != u.shape:
            raise ValueError(f"geglu: gate shape {g.shape} != up shape {u.shape}")
        if not self.ensure_compiled():
            import math

            gelu_u = 0.5 * u * (1.0 + np.vectorize(math.erf)(u.astype(np.float64) / math.sqrt(2)))
            return (g * gelu_u.astype(np.float32)).astype(np.float32)
        out = np.empty_like(g)
        self._lib.aether_geglu(g.reshape(-1), u.reshape(-1), out.reshape(-1), g.size)  # type: ignore[union-attr]
        return out

    def rmsnorm_swiglu_linear(
        self,
        x: np.ndarray,
        norm_weight: np.ndarray,
        w_gate: np.ndarray,
        w_up: np.ndarray,
        eps: float = 1e-5,
    ) -> np.ndarray:
        """Fused RMSNorm + SwiGLU FFN in one pass.

        Computes::

            normed = RMSNorm(x, norm_weight)
            gate   = normed @ W_gate.T
            up     = normed @ W_up.T
            out    = silu(gate) * up

        Eliminates **two intermediate buffers** per FFN block vs running
        each operation separately.  Throughput improvement is ~15-25% on
        memory-bound hardware.

        Args:
            x:           Input hidden states, shape ``(seq, hidden_dim)``.
            norm_weight: RMSNorm gain, shape ``(hidden_dim,)``.
            w_gate:      Gate projection weight, shape ``(ffn_dim, hidden_dim)``.
            w_up:        Up projection weight, shape ``(ffn_dim, hidden_dim)``.
            eps:         RMSNorm epsilon.

        Returns:
            FFN output, shape ``(seq, ffn_dim)``.

        Research: Shazeer 2020 (GLU Variants Improve Transformers); ClusterFusion 2025.
        """
        arr = np.ascontiguousarray(x, dtype=np.float32)
        nw = np.ascontiguousarray(norm_weight, dtype=np.float32)
        wg = np.ascontiguousarray(w_gate, dtype=np.float32)
        wu = np.ascontiguousarray(w_up, dtype=np.float32)
        rows = int(arr.size // arr.shape[-1])
        in_dim = int(arr.shape[-1])
        if wg.ndim != 2 or wg.shape[1] != in_dim:
            raise ValueError(f"w_gate shape {wg.shape} incompatible with in_dim {in_dim}")
        ffn_dim = wg.shape[0]
        if not self.ensure_compiled():
            var = np.mean(arr.astype(np.float64) ** 2, axis=-1, keepdims=True)
            normed = (arr / np.sqrt(var + eps) * nw).astype(np.float32)
            gate_out = (normed @ wg.T).astype(np.float32)
            up_out = (normed @ wu.T).astype(np.float32)
            return (
                gate_out / (1.0 + np.exp(-gate_out.astype(np.float64))).astype(np.float32) * up_out
            )
        out = np.empty((rows, ffn_dim), dtype=np.float32)
        self._lib.aether_rmsnorm_swiglu_linear(  # type: ignore[union-attr]
            arr.reshape(-1),
            nw,
            wg.reshape(-1),
            wu.reshape(-1),
            out.reshape(-1),
            rows,
            in_dim,
            ffn_dim,
            eps,
        )
        return out

    def _packed_decode_f32(self) -> tuple[Any, Any] | None:
        """Bind the optional symbols only from a current, ISA-checked build.

        Older and non-AVX2 packages must keep their existing required ABI.
        """
        from aether.backends.capabilities import cpu_runtime_features

        features = cpu_runtime_features()
        if not all(features.get(flag) for flag in ("avx", "avx2", "fma3")):
            return None
        if not self.ensure_compiled():
            return None
        if self.build_identity().get("source_sha256") != hashlib.sha256(
            CPU_KERNEL_SOURCE.encode()
        ).hexdigest():
            return None
        func = getattr(self._lib, "aether_packed_gemv_f32", None)
        pack = getattr(self._lib, "aether_pack_exact_f32", None)
        if func is None or pack is None:
            return None
        func.restype = ctypes.c_int
        func.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int]
        pack.restype = ctypes.c_int
        pack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        return func, pack

    def _packed_half_gemv(self, *, column_major: bool = False) -> Any | None:
        """Require process F16C support in addition to the existing AVX2/FMA checks."""
        from aether.backends.capabilities import cpu_runtime_features

        if not cpu_runtime_features().get("f16c") or self._packed_decode_f32() is None:
            return None
        name = "aether_column_half_gemv_f32" if column_major else "aether_packed_half_gemv_f32"
        func = getattr(self._lib, name, None)
        if func is not None:
            func.restype = ctypes.c_int
            func.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int]
        return func

    def _exact_half_packer(self) -> Any | None:
        """The optional encoder has the same ISA and build guards as its reader."""
        if self._packed_half_gemv() is None:
            return None
        func = getattr(self._lib, "aether_pack_exact_half_f32", None)
        if func is not None:
            func.restype = ctypes.c_int
            func.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        return func

    def available_kernels(self) -> list[str]:
        """Names of the exported native kernels."""
        return sorted(_SIGNATURES)

    def __repr__(self) -> str:
        backend = f"native/{self.toolchain.name}" if self.is_native else "numpy-reference"
        n = len(_SIGNATURES)
        return f"NativeCPUKernels({backend}, {n} kernels)"


#: Process-wide instance so the library is compiled at most once per run.
_INSTANCE: NativeCPUKernels | None = None


def get_native_kernels() -> NativeCPUKernels:
    """Return the shared :class:`NativeCPUKernels` instance."""
    global _INSTANCE  # noqa: PLW0603 - intentional process-wide kernel cache
    if _INSTANCE is None:
        _INSTANCE = NativeCPUKernels()
    return _INSTANCE
