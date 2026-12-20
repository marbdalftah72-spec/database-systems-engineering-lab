"""Tests for oslab: CPU scheduling, page replacement, VM translation.

Run:  PYTHONPATH=src python3 -m unittest tests.test_os_sched_mem -v
  or: python3 tests/test_os_sched_mem.py
Expected values are the classic Silberschatz textbook examples.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from oslab import (  # noqa: E402
    EXECUTE, READ, WRITE, AddressTranslator, DemandPager, PageFault,
    Process, ProtectionFault, TLB, TwoLevelPageTable,
    avg_working_set_size, belady_anomaly, clock, compose_address,
    detect_thrashing, effective_access_time, fault_curve, fcfs,
    fifo, frames_needed, lru, mlfq, offset_bits, opt, priority,
    round_robin, sjf, split_address, srtf, working_set,
    working_set_sizes,
)
from oslab import paging, scheduler  # noqa: E402

SILBERSCHATZ_REFS = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]
BELADY_REFS = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]


def order(result):
    return [s.pid for s in result.segments if not s.is_idle]


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

class TestFCFS(unittest.TestCase):
    def test_convoy_effect(self):
        r = fcfs([Process("P1", 0, 24), Process("P2", 0, 3), Process("P3", 0, 3)])
        self.assertEqual(order(r), ["P1", "P2", "P3"])
        self.assertEqual(r.avg_waiting, 17.0)
        self.assertEqual(r.avg_turnaround, 27.0)

    def test_arrival_order_not_input_order(self):
        r = fcfs([Process("P2", 5, 1), Process("P1", 0, 2)])
        self.assertEqual(order(r), ["P1", "P2"])

    def test_idle_gaps_and_utilization(self):
        r = fcfs([Process("P1", 5, 2), Process("P2", 10, 1)])
        self.assertEqual(r.gantt_str(), "| IDLE | P1 | IDLE | P2 |")
        self.assertEqual(r.idle_time, 8)
        self.assertEqual(r.busy_time, 3)
        self.assertAlmostEqual(r.cpu_utilization, 3 / 11)
        self.assertEqual(r.metrics["P1"].waiting, 0)
        self.assertEqual(r.metrics["P2"].turnaround, 1)


class TestSJF(unittest.TestCase):
    def test_textbook_example(self):
        r = sjf([Process("P1", 0, 6), Process("P2", 0, 8),
                 Process("P3", 0, 7), Process("P4", 0, 3)])
        self.assertEqual(order(r), ["P4", "P1", "P3", "P2"])
        self.assertEqual(r.avg_waiting, 7.0)

    def test_only_arrived_jobs_compete(self):
        # P2 is shorter but arrives after P1 has already started.
        r = sjf([Process("P1", 0, 10), Process("P2", 1, 1), Process("P3", 2, 2)])
        self.assertEqual(order(r), ["P1", "P2", "P3"])

    def test_tie_breaks_by_arrival(self):
        r = sjf([Process("P2", 1, 4), Process("P1", 0, 4), Process("P0", 0, 1)])
        self.assertEqual(order(r), ["P0", "P1", "P2"])


class TestSRTF(unittest.TestCase):
    def test_textbook_example(self):
        r = srtf([Process("P1", 0, 8), Process("P2", 1, 4),
                  Process("P3", 2, 9), Process("P4", 3, 5)])
        self.assertEqual(order(r), ["P1", "P2", "P4", "P1", "P3"])
        self.assertEqual(r.avg_waiting, 6.5)
        self.assertEqual(r.avg_turnaround, 13.0)

    def test_preempts_on_shorter_arrival(self):
        r = srtf([Process("P1", 0, 10), Process("P2", 2, 3)])
        self.assertEqual([(s.pid, s.start, s.end) for s in r.segments],
                         [("P1", 0, 2), ("P2", 2, 5), ("P1", 5, 13)])
        self.assertEqual(r.metrics["P2"].response, 0)
        self.assertEqual(r.metrics["P1"].waiting, 3)

    def test_no_preemption_when_remaining_is_shorter(self):
        r = srtf([Process("P1", 0, 4), Process("P2", 3, 4)])
        self.assertEqual(order(r), ["P1", "P2"])
        self.assertEqual(r.context_switches, 1)


class TestRoundRobin(unittest.TestCase):
    def test_textbook_example(self):
        r = round_robin([Process("P1", 0, 24), Process("P2", 0, 3),
                         Process("P3", 0, 3)], quantum=4)
        self.assertEqual(order(r), ["P1", "P2", "P3", "P1"])
        self.assertAlmostEqual(r.avg_waiting, 17 / 3)
        self.assertEqual(r.metrics["P1"].waiting, 6)

    def test_arrival_at_quantum_expiry_queues_first(self):
        r = round_robin([Process("P1", 0, 6), Process("P2", 2, 2)], quantum=2)
        self.assertEqual(order(r), ["P1", "P2", "P1"])

    def test_large_quantum_degenerates_to_fcfs(self):
        procs = [Process("P1", 0, 5), Process("P2", 1, 3)]
        self.assertEqual(order(round_robin(procs, 100)), order(fcfs(procs)))

    def test_quantum_one_fairness(self):
        r = round_robin([Process("P1", 0, 3), Process("P2", 0, 3)], quantum=1)
        self.assertEqual(order(r), ["P1", "P2"] * 3)
        self.assertEqual(r.metrics["P1"].completion, 5)
        self.assertEqual(r.metrics["P2"].completion, 6)

    def test_invalid_quantum(self):
        with self.assertRaises(ValueError):
            round_robin([Process("P1", 0, 1)], quantum=0)


class TestPriority(unittest.TestCase):
    PROCS = [Process("P1", 0, 10, 3), Process("P2", 0, 1, 1),
             Process("P3", 0, 2, 4), Process("P4", 0, 1, 5),
             Process("P5", 0, 5, 2)]

    def test_textbook_example(self):
        r = priority(self.PROCS)
        self.assertEqual(order(r), ["P2", "P5", "P1", "P3", "P4"])
        self.assertEqual(r.avg_waiting, 8.2)

    def test_preemptive_variant(self):
        r = priority([Process("P1", 0, 10, 3), Process("P2", 1, 1, 1)],
                     preemptive=True)
        self.assertEqual(order(r), ["P1", "P2", "P1"])
        self.assertEqual(r.metrics["P2"].waiting, 0)

    def test_nonpreemptive_does_not_preempt(self):
        r = priority([Process("P1", 0, 10, 3), Process("P2", 1, 1, 1)])
        self.assertEqual(order(r), ["P1", "P2"])
        self.assertEqual(r.metrics["P2"].waiting, 9)


class TestMLFQ(unittest.TestCase):
    def test_short_jobs_preempt_demoted_long_job(self):
        r = mlfq([Process("LONG", 0, 40), Process("S1", 10, 2),
                  Process("S2", 20, 2)], quanta=(8, 16, 32))
        self.assertEqual(order(r), ["LONG", "S1", "LONG", "S2", "LONG"])
        self.assertEqual(r.metrics["S1"].response, 0)
        self.assertEqual(r.metrics["S2"].waiting, 0)
        self.assertEqual(r.makespan, 44)

    def test_demotion_grows_slices(self):
        # One long job: slices 4 (L0), 8 (L1), then 16 (L2) merged.
        r = mlfq([Process("A", 0, 20), Process("B", 4, 1)], quanta=(4, 8, 16))
        # B arrives at t=4 into L0 and runs before A's L1 slice.
        self.assertEqual([(s.pid, s.start, s.end) for s in r.segments],
                         [("A", 0, 4), ("B", 4, 5), ("A", 5, 21)])

    def test_boost_restores_top_queue(self):
        r = mlfq([Process("A", 0, 30), Process("B", 0, 30)],
                 quanta=(4, 8), boost_interval=20)
        # After demotion slices are 8 long; the t=20 boost cuts them to 4.
        starts = [(s.pid, s.start, s.end) for s in r.segments]
        self.assertIn(("A", 20, 24), starts)
        self.assertIn(("B", 24, 28), starts)
        self.assertEqual(r.makespan, 60)

    def test_single_queue_is_round_robin(self):
        procs = [Process("P1", 0, 6), Process("P2", 0, 6)]
        self.assertEqual(order(mlfq(procs, quanta=(2,))),
                         order(round_robin(procs, quantum=2)))

    def test_invalid_quanta(self):
        with self.assertRaises(ValueError):
            mlfq([Process("P1", 0, 1)], quanta=())
        with self.assertRaises(ValueError):
            mlfq([Process("P1", 0, 1)], quanta=(4, 0))


class TestSchedulerMetrics(unittest.TestCase):
    def test_empty_workload(self):
        r = fcfs([])
        self.assertEqual(r.segments, [])
        self.assertEqual(r.avg_waiting, 0.0)
        self.assertEqual(r.cpu_utilization, 0.0)

    def test_duplicate_pid_rejected(self):
        with self.assertRaises(ValueError):
            fcfs([Process("P1", 0, 1), Process("P1", 0, 2)])

    def test_invalid_process_rejected(self):
        with self.assertRaises(ValueError):
            Process("P1", 0, 0)
        with self.assertRaises(ValueError):
            Process("P1", -1, 1)

    def test_metrics_identities_hold_for_all_algorithms(self):
        procs = [Process("P1", 0, 8, 2), Process("P2", 1, 4, 1),
                 Process("P3", 2, 9, 3), Process("P4", 3, 5, 2)]
        for name, fn in scheduler.ALGORITHMS.items():
            with self.subTest(algorithm=name):
                r = fn(procs)
                total_burst = sum(p.burst for p in procs)
                self.assertEqual(r.busy_time, total_burst)
                for m in r.metrics.values():
                    self.assertEqual(m.turnaround, m.waiting + m.burst)
                    self.assertGreaterEqual(m.waiting, 0)
                    self.assertGreaterEqual(m.response, 0)
                    self.assertLessEqual(m.response, m.waiting + m.burst)

    def test_compare_sorted_by_waiting_sjf_wins(self):
        procs = [Process("P1", 0, 24), Process("P2", 0, 3), Process("P3", 0, 3)]
        results = scheduler.compare(procs)
        waitings = [r.avg_waiting for r in results]
        self.assertEqual(waitings, sorted(waitings))
        self.assertLess(results[0].avg_waiting, fcfs(procs).avg_waiting)

    def test_gantt_timeline_has_times(self):
        r = fcfs([Process("P1", 0, 5), Process("P2", 1, 3)])
        timeline = r.gantt_timeline()
        self.assertIn("P1", timeline)
        self.assertIn("8", timeline.splitlines()[1])


# ---------------------------------------------------------------------------
# Paging
# ---------------------------------------------------------------------------

class TestPageReplacement(unittest.TestCase):
    def test_fifo_textbook(self):
        r = fifo(SILBERSCHATZ_REFS, 3)
        self.assertEqual(r.faults, 15)
        self.assertEqual(r.hits, 5)
        self.assertAlmostEqual(r.fault_rate, 0.75)

    def test_lru_textbook(self):
        self.assertEqual(lru(SILBERSCHATZ_REFS, 3).faults, 12)

    def test_opt_textbook_and_is_optimal(self):
        self.assertEqual(opt(SILBERSCHATZ_REFS, 3).faults, 9)
        for fn in (fifo, lru, clock):
            self.assertLessEqual(opt(SILBERSCHATZ_REFS, 3).faults,
                                 fn(SILBERSCHATZ_REFS, 3).faults)

    def test_clock_textbook_string(self):
        self.assertEqual(clock(SILBERSCHATZ_REFS, 3).faults, 14)

    def test_frames_keyword_alias(self):
        self.assertEqual(fifo([1, 2, 3, 1], frames=2).faults, 4)

    def test_all_fit_no_eviction(self):
        for fn in (fifo, lru, opt, clock):
            r = fn([1, 2, 3, 1, 2, 3], 3)
            self.assertEqual(r.faults, 3)
            self.assertTrue(all(s.victim is None for s in r.steps))

    def test_single_frame(self):
        self.assertEqual(lru([1, 1, 2, 2, 1], 1).faults, 3)
        self.assertEqual(fifo([1, 2, 1, 2], 1).faults, 4)

    def test_trace_snapshots_and_victims(self):
        r = fifo([1, 2, 3, 4], 3)
        self.assertEqual(r.steps[0].frames, (1, None, None))
        self.assertEqual(r.steps[3].victim, 1)
        self.assertEqual(r.final_frames, (4, 2, 3))
        self.assertIn("FAULT", r.trace_str())

    def test_fifo_hit_does_not_refresh_order(self):
        # 1 is hit, yet FIFO still evicts it first; LRU evicts 2.
        self.assertEqual(fifo([1, 2, 3, 1, 4], 3).steps[-1].victim, 1)
        self.assertEqual(lru([1, 2, 3, 1, 4], 3).steps[-1].victim, 2)

    def test_clock_second_chance(self):
        # All bits set: hand sweeps a full circle clearing bits, evicts 1.
        r = clock([1, 2, 3, 1, 2, 4], 3)
        self.assertEqual(r.steps[-1].victim, 1)
        # Page 2 not re-referenced: its bit was cleared... victim is 2
        # when 1 and 3 were touched after loading.
        r2 = clock([1, 2, 3, 1, 3, 4], 3)
        self.assertEqual(r2.steps[-1].victim, 1)  # full sweep, hand at slot 0

    def test_belady_anomaly(self):
        self.assertEqual(fifo(BELADY_REFS, 3).faults, 9)
        self.assertEqual(fifo(BELADY_REFS, 4).faults, 10)
        self.assertEqual(belady_anomaly(BELADY_REFS), [(3, 9, 10)])

    def test_stack_algorithms_never_anomalous(self):
        for algo in ("lru", "opt"):
            curve = fault_curve(BELADY_REFS, 6, algo)
            self.assertEqual(curve, sorted(curve, reverse=True))

    def test_fault_curve(self):
        self.assertEqual(fault_curve(BELADY_REFS, 4, "fifo"), [12, 12, 9, 10])

    def test_compare_sorted_opt_first(self):
        results = paging.compare(SILBERSCHATZ_REFS, 3)
        self.assertEqual(results[0].algorithm, "OPT")
        self.assertEqual([r.faults for r in results],
                         sorted(r.faults for r in results))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fifo([1, 2], 0)
        with self.assertRaises(ValueError):
            paging.simulate([1, 2], 2, "random-ish")
        self.assertEqual(fifo([], 3).faults, 0)
        self.assertEqual(fifo([], 3).fault_rate, 0.0)


class TestWorkingSetThrashing(unittest.TestCase):
    def test_working_set_sizes(self):
        self.assertEqual(working_set_sizes([1, 2, 3, 1, 2, 4], 3),
                         [1, 2, 3, 3, 3, 3])
        self.assertEqual(working_set([1, 2, 1], 2)[-1], frozenset({1, 2}))
        self.assertEqual(avg_working_set_size([1, 2, 3, 1, 2, 4], 3), 2.5)

    def test_frames_needed(self):
        self.assertEqual(frames_needed([1, 2, 3, 4, 1, 2], 4), 4)
        self.assertEqual(frames_needed([1, 2, 1, 2], 4), 2)

    def test_thrashing_detected_when_working_set_exceeds_frames(self):
        report = detect_thrashing([1, 2, 3, 4] * 10, num_frames=2,
                                  window=10, threshold=0.5)
        self.assertTrue(report.is_thrashing)
        self.assertEqual(report.peak_fault_rate, 1.0)
        self.assertIn("THRASHING", report.summary())

    def test_no_thrashing_when_working_set_fits(self):
        report = detect_thrashing([1, 2, 1, 2] * 10, num_frames=2,
                                  window=10, threshold=0.5)
        self.assertFalse(report.is_thrashing)
        self.assertEqual(report.thrashing_intervals, [])

    def test_more_frames_cure_thrashing(self):
        refs = [1, 2, 3, 4] * 10
        self.assertTrue(detect_thrashing(refs, 3, window=10).is_thrashing)
        self.assertFalse(detect_thrashing(refs, 4, window=10).is_thrashing)


class TestEffectiveAccessTime(unittest.TestCase):
    def test_tlb_hit_ratio_weighting(self):
        # 0.8*(20+100) + 0.2*(20+200) = 96 + 44
        self.assertEqual(effective_access_time(0.8, 20, 100), 140.0)
        self.assertEqual(effective_access_time(1.0, 20, 100), 120.0)
        self.assertEqual(effective_access_time(0.0, 20, 100), 220.0)

    def test_page_fault_term_dominates(self):
        eat = effective_access_time(0.99, 20, 100, page_fault_rate=0.001,
                                    fault_service_time=8_000_000)
        self.assertGreater(eat, 8000)  # ~8us of fault cost per access

    def test_invalid_ratios(self):
        with self.assertRaises(ValueError):
            effective_access_time(1.5, 20, 100)


# ---------------------------------------------------------------------------
# Virtual memory / translation
# ---------------------------------------------------------------------------

class TestAddressMaths(unittest.TestCase):
    def test_split_and_compose(self):
        self.assertEqual(split_address(0x12345, 4096), (0x12, 0x345))
        self.assertEqual(compose_address(0x9, 0x345, 4096), 0x9345)
        self.assertEqual(offset_bits(4096), 12)
        self.assertEqual(offset_bits(2 * 1024 * 1024), 21)  # 2 MiB pages

    def test_offset_preserved(self):
        for offset in (0, 1, 2048, 4095):
            page, off = split_address(7 * 4096 + offset, 4096)
            self.assertEqual((page, off), (7, offset))

    def test_invalid_page_size(self):
        with self.assertRaises(ValueError):
            split_address(0, 3000)
        with self.assertRaises(ValueError):
            compose_address(1, 4096, 4096)


class TestTLB(unittest.TestCase):
    def test_hit_miss_stats(self):
        tlb = TLB(capacity=2)
        self.assertIsNone(tlb.lookup(1))
        tlb.insert(1, 10)
        self.assertEqual(tlb.lookup(1).frame, 10)
        self.assertEqual((tlb.hits, tlb.misses), (1, 1))
        self.assertEqual(tlb.hit_ratio, 0.5)

    def test_lru_eviction(self):
        tlb = TLB(capacity=2, policy="lru")
        tlb.insert(1, 10); tlb.insert(2, 20)
        tlb.lookup(1)                 # 1 now most-recent
        evicted = tlb.insert(3, 30)
        self.assertEqual(evicted, 2)
        self.assertIn(1, tlb)
        self.assertNotIn(2, tlb)

    def test_fifo_eviction_ignores_hits(self):
        tlb = TLB(capacity=2, policy="fifo")
        tlb.insert(1, 10); tlb.insert(2, 20)
        tlb.lookup(1)
        self.assertEqual(tlb.insert(3, 30), 1)

    def test_invalidate_and_flush(self):
        tlb = TLB(capacity=4)
        tlb.insert(1, 10); tlb.insert(2, 20)
        self.assertTrue(tlb.invalidate(1))
        self.assertFalse(tlb.invalidate(1))
        tlb.flush()
        self.assertEqual(len(tlb), 0)


class TestAddressTranslator(unittest.TestCase):
    def setUp(self):
        self.vm = AddressTranslator(page_size=4096, num_frames=64,
                                    tlb_entries=16)
        self.vm.map_page(5, frame=9)

    def test_translation_and_tlb_fill(self):
        first = self.vm.translate(5 * 4096 + 0x123)
        self.assertEqual(first.physical, 9 * 4096 + 0x123)
        self.assertFalse(first.tlb_hit)
        second = self.vm.translate(5 * 4096)
        self.assertTrue(second.tlb_hit)
        self.assertEqual(self.vm.tlb.hit_ratio, 0.5)

    def test_page_fault_on_unmapped(self):
        with self.assertRaises(PageFault) as ctx:
            self.vm.translate(7 * 4096)
        self.assertEqual(ctx.exception.page, 7)
        self.assertEqual(self.vm.page_faults, 1)

    def test_protection_fault(self):
        self.vm.map_page(6, frame=10, protection=READ)
        self.vm.translate(6 * 4096, access="r")
        with self.assertRaises(ProtectionFault):
            self.vm.translate(6 * 4096, access="w")
        with self.assertRaises(ProtectionFault):
            self.vm.translate(6 * 4096, access="x")

    def test_execute_only_page(self):
        self.vm.map_page(8, frame=11, protection=EXECUTE)
        self.assertEqual(self.vm.translate(8 * 4096, "x").frame, 11)
        with self.assertRaises(ProtectionFault):
            self.vm.translate(8 * 4096, "r")

    def test_remap_shoots_down_stale_tlb(self):
        self.vm.translate(5 * 4096)          # cache page 5 -> frame 9
        self.vm.map_page(5, frame=20)        # remap
        self.assertEqual(self.vm.translate(5 * 4096).frame, 20)

    def test_unmap_then_fault(self):
        self.vm.translate(5 * 4096)
        self.vm.unmap_page(5)
        with self.assertRaises(PageFault):
            self.vm.translate(5 * 4096)

    def test_dirty_and_referenced_bits(self):
        self.vm.translate(5 * 4096, access="r")
        pte = self.vm.page_table.lookup(5)
        self.assertTrue(pte.referenced)
        self.assertFalse(pte.dirty)
        self.vm.translate(5 * 4096, access="w")
        self.assertTrue(pte.dirty)

    def test_frame_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            self.vm.map_page(1, frame=64)

    def test_eat_from_measured_hit_ratio(self):
        for _ in range(9):
            self.vm.translate(5 * 4096)
        # 1 miss + 8 hits -> ratio 8/9
        eat = self.vm.effective_access_time(tlb_time=20, mem_time=100)
        self.assertAlmostEqual(eat, (8 / 9) * 120 + (1 / 9) * 220)


class TestTwoLevelPageTable(unittest.TestCase):
    def test_32bit_4k_split(self):
        table = TwoLevelPageTable(page_size=4096, virtual_bits=32)
        self.assertEqual((table.outer_bits, table.inner_bits), (10, 10))
        self.assertEqual(table.outer_entries, 1024)
        self.assertEqual(table.inner_entries, 1024)

    def test_translate_and_lazy_inner_tables(self):
        table = TwoLevelPageTable(page_size=4096, virtual_bits=32)
        self.assertEqual(table.allocated_inner_tables, 0)
        table.map(0x12345, frame=7)
        self.assertEqual(table.allocated_inner_tables, 1)
        self.assertEqual(table.translate(0x12345 * 4096 + 0x42),
                         7 * 4096 + 0x42)
        with self.assertRaises(PageFault):
            table.translate(0x999 * 4096)

    def test_memory_saving_vs_flat(self):
        table = TwoLevelPageTable(page_size=4096, virtual_bits=32)
        table.map(0, frame=0)
        self.assertEqual(table.flat_memory_bytes(), 4 * 1024 * 1024)
        self.assertEqual(table.memory_bytes(), 8192)  # outer + 1 inner
        self.assertLess(table.memory_bytes(), table.flat_memory_bytes() // 100)

    def test_unmap_frees_inner_table(self):
        table = TwoLevelPageTable(page_size=4096, virtual_bits=32)
        table.map(5, frame=1)
        self.assertTrue(table.unmap(5))
        self.assertEqual(table.allocated_inner_tables, 0)
        self.assertFalse(table.unmap(5))


class TestDemandPager(unittest.TestCase):
    def test_fault_counts_match_paging_simulator(self):
        for policy, fn in (("fifo", fifo), ("lru", lru), ("clock", clock)):
            with self.subTest(policy=policy):
                pager = DemandPager(num_frames=3, policy=policy)
                pager.access_pages(SILBERSCHATZ_REFS)
                self.assertEqual(pager.faults, fn(SILBERSCHATZ_REFS, 3).faults)

    def test_demand_load_then_tlb_hit(self):
        pager = DemandPager(num_frames=4)
        first = pager.access(3 * 4096 + 100)
        self.assertTrue(first.page_fault)
        self.assertEqual(first.physical, first.frame * 4096 + 100)
        second = pager.access(3 * 4096)
        self.assertFalse(second.page_fault)
        self.assertTrue(second.tlb_hit)

    def test_eviction_shoots_down_tlb(self):
        pager = DemandPager(num_frames=2, policy="lru", tlb_entries=8)
        pager.access_pages([1, 2, 1])        # 1,2 resident + in TLB
        result = pager.access_pages([3])[0]  # evicts 2 (LRU)
        self.assertEqual(result.evicted_page, 2)
        self.assertNotIn(2, pager.tlb)
        self.assertFalse(pager.is_resident(2))
        self.assertEqual(pager.resident_pages, [1, 3])

    def test_dirty_victim_writeback(self):
        pager = DemandPager(num_frames=2, policy="lru")
        pager.access(0, access="w")          # page 0 dirty
        pager.access(4096)                   # page 1 clean
        result = pager.access(8192)          # evicts dirty page 0
        self.assertTrue(result.wrote_back)
        self.assertEqual(pager.writebacks, 1)
        clean = pager.access(12288)          # evicts clean page 1
        self.assertFalse(clean.wrote_back)

    def test_stats_and_fault_rate(self):
        pager = DemandPager(num_frames=3, policy="lru")
        pager.access_pages(SILBERSCHATZ_REFS)
        stats = pager.stats()
        self.assertEqual(stats["accesses"], 20)
        self.assertEqual(stats["faults"], 12)
        self.assertAlmostEqual(stats["fault_rate"], 0.6)
        self.assertEqual(stats["evictions"], 9)
        self.assertEqual(stats["resident_pages"], [0, 1, 7])

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            DemandPager(num_frames=3, policy="opt")  # needs future knowledge


if __name__ == "__main__":
    unittest.main(verbosity=2)
