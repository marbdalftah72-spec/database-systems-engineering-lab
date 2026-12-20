"""oslab — operating-systems simulators (pure stdlib).

* ``oslab.scheduler`` — FCFS / SJF / SRTF / RR / Priority / MLFQ with
  Gantt charts and turnaround/waiting/response metrics.
* ``oslab.paging`` — FIFO / LRU / OPT / Clock page replacement,
  working-set analysis, thrashing detection, effective access time.
* ``oslab.vm`` — virtual-memory address translation: TLB, single- and
  two-level page tables, demand paging with eviction + TLB shootdown.
"""

from . import paging, scheduler, vm
from .paging import (
    PagingResult,
    Step,
    ThrashingReport,
    avg_working_set_size,
    belady_anomaly,
    clock,
    detect_thrashing,
    effective_access_time,
    fault_curve,
    fifo,
    frames_needed,
    lru,
    opt,
    simulate as simulate_paging,
    working_set,
    working_set_sizes,
)
from .scheduler import (
    Process,
    ProcessMetrics,
    ScheduleResult,
    Segment,
    compare as compare_schedulers,
    fcfs,
    mlfq,
    priority,
    round_robin,
    sjf,
    srtf,
)
from .vm import (
    EXECUTE,
    READ,
    WRITE,
    AccessResult,
    AddressTranslator,
    DemandPager,
    PageFault,
    PageTable,
    ProtectionFault,
    TLB,
    Translation,
    TwoLevelPageTable,
    compose_address,
    offset_bits,
    split_address,
)

__all__ = [
    "scheduler", "paging", "vm",
    # scheduler
    "Process", "ProcessMetrics", "ScheduleResult", "Segment",
    "fcfs", "sjf", "srtf", "round_robin", "priority", "mlfq",
    "compare_schedulers",
    # paging
    "PagingResult", "Step", "ThrashingReport",
    "fifo", "lru", "opt", "clock", "simulate_paging",
    "fault_curve", "belady_anomaly",
    "working_set", "working_set_sizes", "avg_working_set_size",
    "detect_thrashing", "frames_needed", "effective_access_time",
    # vm
    "READ", "WRITE", "EXECUTE",
    "TLB", "PageTable", "TwoLevelPageTable", "AddressTranslator",
    "DemandPager", "Translation", "AccessResult",
    "PageFault", "ProtectionFault",
    "split_address", "compose_address", "offset_bits",
]
