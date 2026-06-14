#!/usr/bin/env python3
"""
Fused RMSNorm — Profiling Script (Stub)

Defines 6 profiling scenarios and provides CLI scaffolding for NCU/NSYS profiling.
Full profiling command execution will be implemented in Task 6.

Usage:
    python profiling/run_profile.py --list
    python profiling/run_profile.py --scenario decode-1 --dry-run
    python profiling/run_profile.py --scenario decode-1 --kernel rms_norm --warmup-only

    # Actual profiling (via ncu/nsys wrapper — Task 6):
    ncu --set detailed -o output.ncu -- python profiling/run_profile.py --scenario decode-1 --kernel rms_norm --warmup-only
"""

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List

import torch

# Allow importing from the parent directory (fused_rms_norm/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fused_kernel import rms_norm, add_rms_norm  # noqa: E402


# ============================================================
# Triton kernel name mapping
# ============================================================

# ncu --kernel-name regex: filters by the @triton.jit function name,
# not the Python wrapper name.
TRITON_KERNEL_NAMES = {
    "rms_norm": "rms_norm_kernel",
    "add_rms_norm": "add_rms_norm_kernel",
}


# ============================================================
# Scenario Definition
# ============================================================

@dataclass
class Scenario:
    """Single profiling scenario definition."""
    name: str
    N: int                         # number of tokens (batch dimension)
    hidden_size: int               # hidden dimension
    kernels: List[str]             # kernels to profile: ["rms_norm"], ["add_rms_norm"], or both
    ncu_set: str                   # ncu metric set: "detailed" or "roofline"
    tools: List[str]               # profiling tools: ["ncu"], ["nsys"], ["ncu", "nsys"]


SCENARIOS: List[Scenario] = [
    Scenario(
        name="decode-1",
        N=1,
        hidden_size=4096,
        kernels=["rms_norm", "add_rms_norm"],
        ncu_set="detailed",
        tools=["ncu", "nsys"],
    ),
    Scenario(
        name="decode-4",
        N=4,
        hidden_size=4096,
        kernels=["rms_norm", "add_rms_norm"],
        ncu_set="detailed",
        tools=["ncu"],
    ),
    Scenario(
        name="prefill",
        N=256,
        hidden_size=4096,
        kernels=["rms_norm", "add_rms_norm"],
        ncu_set="detailed",
        tools=["ncu", "nsys"],
    ),
    Scenario(
        name="qk-norm-med",
        N=16,
        hidden_size=128,
        kernels=["rms_norm"],
        ncu_set="detailed",
        tools=["ncu"],
    ),
    Scenario(
        name="qk-norm-large",
        N=128,
        hidden_size=128,
        kernels=["rms_norm"],
        ncu_set="detailed",
        tools=["ncu"],
    ),
    Scenario(
        name="roofline-ref",
        N=4,
        hidden_size=4096,
        kernels=["rms_norm"],
        ncu_set="roofline",
        tools=["ncu"],
    ),
]


# ============================================================
# Warmup (JIT compilation trigger)
# ============================================================

def warmup_kernel(scenario: Scenario, kernel_name: str) -> None:
    """Run kernel once to trigger Triton JIT compilation, then synchronize.

    This is called with --warmup-only. NCU/NSYS wraps the process and
    captures the second (non-JIT) kernel launch.
    """
    N = scenario.N
    hidden_size = scenario.hidden_size
    dtype = torch.bfloat16

    x = torch.randn(N, hidden_size, dtype=dtype, device="cuda")
    weight = torch.randn(hidden_size, device="cuda").abs() + 0.5

    if kernel_name == "rms_norm":
        _ = rms_norm(x, weight)
    elif kernel_name == "add_rms_norm":
        residual = torch.randn(N, hidden_size, dtype=dtype, device="cuda")
        _ = add_rms_norm(x, residual, weight)
    else:
        raise ValueError(f"Unknown kernel: {kernel_name}")

    torch.cuda.synchronize()


# ============================================================
# Command construction helpers (for dry-run)
# ============================================================

def _ncu_command(scenario: Scenario, kernel_name: str,
                 output_dir: str, script_path: str) -> str:
    """Build the ncu command string for a scenario + kernel combination.

    Output artifacts: {output_dir}/{scenario.name}_{kernel_name}_ncu.ncu-rep
                      {output_dir}/{scenario.name}_{kernel_name}_ncu.csv  (if --csv)
    """
    triton_kernel = TRITON_KERNEL_NAMES[kernel_name]
    base = f"{scenario.name}_{kernel_name}_ncu"
    output_path = os.path.join(output_dir, base)
    parts = [
        f"ncu --set {scenario.ncu_set}",
        f"--kernel-name regex:{triton_kernel}",
        "--clock-control base",
    ]
    # --csv flag with -o does NOT produce a CSV file in NVIDIA Nsight Compute.
    # CSV export is done as a post-processing step in run_profiling().
    parts += [
        f"--force-overwrite -o {output_path}",
        "--",
        f"python {script_path} --scenario {scenario.name} "
        f"--kernel {kernel_name} --warmup-only",
    ]
    return " ".join(parts)


def _nsys_command(scenario: Scenario, kernel_name: str,
                  output_dir: str, script_path: str) -> str:
    """Build the nsys command string for a scenario + kernel combination.

    Output artifact: {output_dir}/{scenario.name}_{kernel_name}_nsys.nsys-rep
    """
    base = f"{scenario.name}_{kernel_name}_nsys"
    output_path = os.path.join(output_dir, base)
    return (
        f"nsys profile --stats=true --trace=cuda --force-overwrite=true "
        f"-o {output_path} "
        f"python {script_path} --scenario {scenario.name} "
        f"--kernel {kernel_name} --warmup-only"
    )


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fused RMSNorm — NCU/NSYS profiling orchestration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # List all scenarios\n"
            "  python profiling/run_profile.py --list\n\n"
            "  # Dry-run (print commands without executing)\n"
            "  python profiling/run_profile.py --scenario decode-1 --dry-run\n\n"
            "  # Warmup only (used by ncu/nsys wrapper)\n"
            "  python profiling/run_profile.py --scenario decode-1 --kernel rms_norm --warmup-only\n"
        ),
    )

    parser.add_argument(
        "--scenario", "-s",
        type=str,
        default=None,
        help="Scenario name to run (see --list for available scenarios).",
    )
    parser.add_argument(
        "--kernel", "-k",
        type=str,
        default=None,
        choices=["rms_norm", "add_rms_norm"],
        help="Kernel to warmup/profile within the scenario.",
    )
    parser.add_argument(
        "--tool", "-t",
        type=str,
        default=None,
        choices=["ncu", "nsys"],
        help="Profiling tool (overrides scenario.tools). Used with --dry-run.",
    )
    parser.add_argument(
        "--warmup-only",
        action="store_true",
        help="Trigger JIT compilation and exit (no profiling). "
             "Called internally by ncu/nsys wrapper.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the profiling commands that would be executed, without running them.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print all available scenarios with their parameters and exit.",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "artifacts"),
        help="Output directory for profiling artifacts (default: ./artifacts).",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        default=True,
        dest="csv",
        help="Export ncu metrics to CSV alongside .ncu-rep (default: enabled).",
    )
    parser.add_argument(
        "--no-csv",
        action="store_false",
        dest="csv",
        help="Disable CSV export for ncu profiling.",
    )

    return parser


# ============================================================
# Display Helpers
# ============================================================

def print_scenario_table(scenarios: List[Scenario]) -> None:
    """Print all scenarios in a formatted table."""
    header = f"{'Name':<18} {'N':<6} {'Hidden':<8} {'Kernels':<28} {'NCU Set':<12} {'Tools':<12}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for s in scenarios:
        kernels_str = ", ".join(s.kernels)
        tools_str = ", ".join(s.tools)
        print(f"{s.name:<18} {s.N:<6} {s.hidden_size:<8} "
              f"{kernels_str:<28} {s.ncu_set:<12} {tools_str:<12}")
    print()


# ============================================================
# Profiling Execution
# ============================================================

def _resolve_tool_path(tool: str) -> str:
    """Locate ncu or nsys binary in PATH. Returns path or raises FileNotFoundError."""
    path = shutil.which(tool)
    if path is None:
        print(f"✗ Error: {tool} not found in PATH.")
        print("  Install NVIDIA Nsight Compute/Systems and ensure bin/ is in PATH.")
        sys.exit(1)
    return path


def run_profiling(scenario: Scenario, kernel_name: str,
                  tool: str, args: argparse.Namespace) -> None:
    """Execute a profiling run for a single scenario + kernel + tool combination.

    1. Ensures output directory exists
    2. Builds the correct ncu/nsys command
    3. Runs subprocess with timeout and error handling
    """
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    script_path = os.path.abspath(__file__)

    # Validate tool is available (fail-fast before building tensor data)
    _resolve_tool_path(tool)

    # Timeout: 15 min for ncu detailed, 10 min for ncu roofline, 5 min for nsys
    if tool == "ncu":
        timeout = 10 * 60 if scenario.ncu_set == "roofline" else 15 * 60
    else:
        timeout = 5 * 60

    # Build command
    if tool == "ncu":
        cmd_str = _ncu_command(scenario, kernel_name, output_dir, script_path)
    else:
        cmd_str = _nsys_command(scenario, kernel_name, output_dir, script_path)

    # Progress output
    base = f"{scenario.name}_{kernel_name}_{tool}"
    print(f"▶ Profiling: {base}")
    print(f"  Scenario: {scenario.name}  (N={scenario.N}, H={scenario.hidden_size})")
    print(f"  Output:   {output_dir}/")
    print(f"  Timeout:  {timeout}s")
    print(f"  Cmd:      {cmd_str}")
    print()

    try:
        result = subprocess.run(
            cmd_str, shell=True, check=True,
            timeout=timeout, capture_output=True, text=True,
        )
        if result.stdout:
            lines = result.stdout.strip().splitlines()
            shown = lines[-20:] if len(lines) > 20 else lines
            for line in shown:
                print(f"  [out] {line}")
        print(f"✓ Profiling complete: {base}")

        # Post-processing: export .ncu-rep to CSV (ncu --csv with -o doesn't produce CSV)
        if tool == "ncu" and args.csv:
            rep_path = os.path.join(output_dir, f"{base}.ncu-rep")
            csv_path = os.path.join(output_dir, f"{base}.csv")
            if os.path.exists(rep_path):
                export_cmd = f"ncu --import {rep_path} --csv"
                exp_result = subprocess.run(
                    export_cmd, shell=True, check=True,
                    timeout=120, capture_output=True, text=True,
                )
                with open(csv_path, "w") as f:
                    f.write(exp_result.stdout)
                n_lines = exp_result.stdout.count("\n")
                print(f"✓ CSV exported: {csv_path} ({n_lines} lines)")
    except subprocess.TimeoutExpired:
        print(f"✗ Profiling timed out after {timeout}s: {base}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        if e.returncode == 127:
            print(f"✗ {tool} not found in PATH. Install NVIDIA Nsight Compute/Systems.")
            sys.exit(1)
        print(f"✗ {tool} exited with code {e.returncode}: {base}")
        if e.stderr:
            print(f"  stderr: {e.stderr.strip()}")
        sys.exit(e.returncode)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # --list: print scenario table and exit
    if args.list:
        print_scenario_table(SCENARIOS)
        return

    # --dry-run: print profiling commands (no execution)
    if args.dry_run:
        if args.scenario is None:
            print("Error: --dry-run requires --scenario <name>.\n")
            parser.print_help()
            sys.exit(1)

        # Find matching scenario
        matches = [s for s in SCENARIOS if s.name == args.scenario]
        if not matches:
            print(f"Error: unknown scenario '{args.scenario}'."
                  f" Use --list to see available scenarios.")
            sys.exit(1)

        scenario = matches[0]
        script_path = os.path.abspath(__file__)
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Determine which tools to use
        tools = [args.tool] if args.tool else scenario.tools

        print(f"# Scenario: {scenario.name}")
        print(f"# N={scenario.N}, hidden_size={scenario.hidden_size}, "
              f"ncu_set={scenario.ncu_set}")
        print(f"# Output dir: {output_dir}")
        print()

        for kernel_name in scenario.kernels:
            for tool in tools:
                if tool == "ncu":
                    cmd = _ncu_command(scenario, kernel_name,
                                       output_dir, script_path)
                elif tool == "nsys":
                    cmd = _nsys_command(scenario, kernel_name,
                                        output_dir, script_path)
                else:
                    continue
                print(cmd)
                print()

        return

    # --warmup-only: run kernel once to trigger JIT compilation (for ncu/nsys)
    if args.warmup_only:
        if args.scenario is None or args.kernel is None:
            print("Error: --warmup-only requires --scenario and --kernel.\n")
            parser.print_help()
            sys.exit(1)

        matches = [s for s in SCENARIOS if s.name == args.scenario]
        if not matches:
            print(f"Error: unknown scenario '{args.scenario}'."
                  f" Use --list to see available scenarios.")
            sys.exit(1)

        scenario = matches[0]
        warmup_kernel(scenario, args.kernel)
        return

    # Profiling execution: --scenario X --tool {ncu,nsys}
    if args.scenario and args.tool:
        matches = [s for s in SCENARIOS if s.name == args.scenario]
        if not matches:
            print(f"Error: unknown scenario '{args.scenario}'."
                  f" Use --list to see available scenarios.")
            sys.exit(1)

        scenario = matches[0]
        kernels = [args.kernel] if args.kernel else scenario.kernels

        for kernel_name in kernels:
            run_profiling(scenario, kernel_name, args.tool, args)
        return

    # No action specified
    parser.print_help()


if __name__ == "__main__":
    main()
