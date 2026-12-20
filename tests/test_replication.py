"""Tests for the deterministic primary/replica replication simulation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replication import (Cluster, LeaseExpiredError, NoPrimaryError,
                         ReplicationMode, StaleReadError)
from replication import chaos
from replication.metrics import percentile, summarise


def write_n(cluster, n, prefix="k"):
    return [cluster.write(f"{prefix}{i}", f"v{i}") for i in range(n)]


class TestModesAndCommit(unittest.TestCase):
    def test_quorum_write_commits_with_majority_acks(self):
        c = Cluster(5, mode="quorum", seed=42)
        r = c.write("a", "1")
        self.assertTrue(r.committed)
        self.assertEqual(r.required_acks, 3)
        self.assertGreaterEqual(r.acks, 3)
        self.assertGreater(r.latency_ticks, 0)

    def test_async_write_returns_immediately(self):
        c = Cluster(3, mode="async", seed=42)
        r = c.write("a", "1")
        self.assertTrue(r.committed)
        self.assertEqual(r.latency_ticks, 0)
        self.assertEqual(r.acks, 1)
        self.assertEqual(c.nodes[0].kv["a"], "1")

    def test_sync_write_waits_for_every_replica(self):
        c = Cluster(5, mode="sync", seed=42)
        r = c.write("a", "1")
        self.assertTrue(r.committed)
        self.assertEqual(r.required_acks, 5)
        self.assertEqual(r.acks, 5)

    def test_sync_latency_at_least_quorum_latency(self):
        lat = {}
        for mode in ("async", "quorum", "sync"):
            c = Cluster(5, mode=mode, seed=42)
            write_n(c, 10)
            lat[mode] = c.metrics()["commit_latency_ticks"]["mean"]
        self.assertEqual(lat["async"], 0.0)
        self.assertLessEqual(lat["quorum"], lat["sync"])

    def test_sync_write_times_out_with_dead_replica(self):
        c = Cluster(3, mode="sync", seed=42)
        c.kill_node(2)
        r = c.write("a", "1", timeout_ticks=40)
        self.assertFalse(r.committed)
        self.assertEqual(r.acks, 2)
        self.assertEqual(r.required_acks, 3)

    def test_quorum_write_survives_one_dead_replica_of_three(self):
        c = Cluster(3, mode="quorum", seed=42)
        c.kill_node(2)
        self.assertTrue(c.write("a", "1").committed)

    def test_per_write_mode_override(self):
        c = Cluster(3, mode="quorum", seed=42)
        r = c.write("a", "1", mode="async")
        self.assertEqual(r.mode, "async")
        self.assertEqual(r.latency_ticks, 0)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            Cluster(3, mode="eventually-maybe")

    def test_single_node_cluster(self):
        c = Cluster(1, mode="quorum", seed=1)
        self.assertTrue(c.write("a", "1").committed)
        self.assertEqual(c.read("a", consistency="strong").value, "1")

    def test_lsn_sequence_gap_free(self):
        c = Cluster(3, mode="quorum", seed=42)
        results = write_n(c, 8)
        self.assertEqual([r.lsn for r in results], list(range(1, 9)))

    def test_overwrite_same_key_latest_wins_everywhere(self):
        c = Cluster(3, mode="quorum", seed=42)
        c.write("k", "old")
        c.write("k", "new")
        c.run_ticks(40)
        for node in c.nodes:
            self.assertEqual(node.kv["k"], "new")
        self.assertTrue(c.logs_converged())

    def test_replicas_apply_only_after_commit_broadcast(self):
        c = Cluster(3, mode="async", seed=42)
        c.write("a", "1")
        # Nothing shipped yet in tick terms: replicas have not applied.
        self.assertEqual(c.nodes[1].applied_index, 0)
        c.run_ticks(40)
        self.assertEqual(c.nodes[1].applied_index, 1)
        self.assertEqual(c.nodes[1].kv["a"], "1")


class TestLagMeasurement(unittest.TestCase):
    def test_lag_report_shape(self):
        c = Cluster(3, mode="quorum", seed=42)
        write_n(c, 4)
        report = c.lag_report()
        self.assertEqual(len(report), 2)
        for row in report:
            self.assertGreaterEqual(row.lag_entries, 0)
            self.assertGreaterEqual(row.lag_bytes, 0)

    def test_async_lag_then_catchup_to_zero(self):
        c = Cluster(3, mode="async", seed=42)
        write_n(c, 6)
        self.assertEqual(c.max_lag_entries(), 6)
        c.run_ticks(60)
        self.assertEqual(c.max_lag_entries(), 0)
        self.assertTrue(all(r.lag_bytes == 0 for r in c.lag_report()))

    def test_slow_replica_lags_more_than_fast(self):
        report = chaos.slow_replica_lag()
        slow = report["slow_replica_lag_during"]
        fast = report["fast_replica_lag_during"]
        self.assertGreater(slow["lag_entries"], fast["lag_entries"])
        self.assertGreater(slow["ack_delay_mean"], fast["ack_delay_mean"])
        self.assertEqual(report["slow_replica_lag_after_catchup"]
                         ["lag_entries"], 0)
        self.assertTrue(report["converged"])

    def test_lag_bytes_positive_when_behind(self):
        c = Cluster(3, mode="async", seed=42)
        c.write("big", "x" * 500)
        row = c.lag_report()[0]
        self.assertGreater(row.lag_bytes, 500)

    def test_ack_delay_samples_recorded(self):
        c = Cluster(3, mode="quorum", seed=42)
        write_n(c, 5)
        c.run_ticks(40)
        stats = c.metrics()["ack_delay_ticks"]
        self.assertGreater(stats["count"], 0)
        self.assertGreater(stats["mean"], 0)
        self.assertGreaterEqual(stats["p95"], stats["p50"])

    def test_percentile_and_summarise(self):
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.0)
        self.assertEqual(summarise([2, 4])["mean"], 3.0)
        self.assertEqual(summarise([])["count"], 0)

    def test_mode_latency_comparison(self):
        out = chaos.mode_latency_comparison()
        self.assertEqual(out["async"]["commit_latency_ticks"]["mean"], 0.0)
        self.assertGreater(out["sync"]["commit_latency_ticks"]["mean"],
                           out["quorum"]["commit_latency_ticks"]["mean"])
        self.assertGreater(out["async"]["max_lag_at_last_return"],
                           out["quorum"]["max_lag_at_last_return"])
        for mode in out.values():
            self.assertEqual(mode["max_lag_after_settle"], 0)
            self.assertTrue(mode["converged"])


class TestElectionAndFailover(unittest.TestCase):
    def test_failover_elects_new_primary_higher_term(self):
        c = Cluster(5, mode="quorum", seed=42)
        write_n(c, 5)
        c.run_ticks(30)
        report = c.failover()
        self.assertIsNotNone(report["new_primary"])
        self.assertNotEqual(report["new_primary"], report["old_primary"])
        self.assertGreater(report["new_term"], 1)
        self.assertGreater(report["duration_ticks"], 0)

    def test_quorum_failover_loses_no_committed_entries(self):
        report = chaos.kill_primary_quorum_no_loss()
        self.assertEqual(report["lost_committed_entries"], 0)
        self.assertEqual(report["writes_after_failover_committed"], 5)
        self.assertTrue(report["converged"])

    def test_async_failover_can_lose_acked_writes(self):
        report = chaos.async_data_loss_window()
        self.assertEqual(report["lost_acked_count"], 5)
        self.assertEqual(report["rewound_on_rejoin"], 5)
        self.assertTrue(report["converged_after_rejoin"])

    def test_write_with_no_primary_raises(self):
        c = Cluster(3, mode="quorum", seed=42)
        c.kill_node(0)
        with self.assertRaises(NoPrimaryError):
            c.write("a", "1")

    def test_election_restriction_stale_candidate_cannot_win(self):
        # Node 2 misses writes while down; after the primary dies the
        # up-to-date node 1 must win, not the stale node 2.
        c = Cluster(3, mode="quorum", seed=42)
        c.kill_node(2)
        write_n(c, 4)
        c.run_ticks(20)
        c.revive_node(2)
        c.kill_node(0)
        new = c.wait_for_primary(300)
        self.assertIsNotNone(new)
        self.assertEqual(new.node_id, 1)
        self.assertEqual(new.last_lsn, 4)

    def test_revived_ex_primary_does_not_reclaim_leadership(self):
        c = Cluster(3, mode="quorum", seed=42)
        write_n(c, 3)
        c.run_ticks(30)
        c.failover()
        new_primary = c.primary().node_id
        c.revive_node(0)
        c.run_ticks(60)
        self.assertEqual(c.primary().node_id, new_primary)
        self.assertEqual(c.nodes[0].role.value, "replica")
        self.assertTrue(c.logs_converged())

    def test_two_successive_failovers(self):
        c = Cluster(5, mode="quorum", seed=42)
        write_n(c, 3)
        c.run_ticks(30)
        first = c.failover()
        self.assertTrue(c.write("x", "1").committed)
        second = c.failover()
        self.assertIsNotNone(second["new_primary"])
        self.assertGreater(second["new_term"], first["new_term"])
        self.assertEqual(second["lost_committed_entries"], 0)

    def test_prevote_partitioned_node_does_not_inflate_term(self):
        c = Cluster(5, mode="quorum", seed=42)
        write_n(c, 3)
        c.run_ticks(30)
        c.partition([[0, 1, 2, 3], [4]])   # lone replica, leader healthy
        c.run_ticks(150)
        self.assertEqual(c.nodes[4].term, 1)   # prevote never bumps term
        c.heal_partition()
        c.run_ticks(40)
        self.assertEqual(c.primary().node_id, 0)  # undisrupted
        self.assertTrue(c.write("after", "heal").committed)


class TestSplitBrainPrevention(unittest.TestCase):
    def test_minority_primary_fences_itself(self):
        report = chaos.split_brain_attempt()
        self.assertFalse(report["old_primary_still_primary_in_minority"])
        self.assertIsNotNone(report["majority_primary"])
        self.assertTrue(report["majority_write_committed"])
        self.assertEqual(len(report["primaries_after_heal"]), 1)
        self.assertTrue(report["converged_after_heal"])

    def test_minority_quorum_write_never_commits(self):
        report = chaos.quorum_unavailable_write_timeout()
        self.assertFalse(report["minority_write_committed"])
        self.assertEqual(report["minority_write_acks"], 2)
        self.assertEqual(report["minority_write_required"], 3)
        self.assertIsNone(report["doomed_key_on_old_primary"])
        self.assertEqual(report["real_key_on_old_primary"], "history")
        self.assertTrue(report["converged_after_heal"])

    def test_lease_expiry_blocks_writes(self):
        c = Cluster(5, mode="quorum", seed=42)
        write_n(c, 2)
        c.run_ticks(30)
        c.partition([[0], [1, 2, 3, 4]])
        c.run_ticks(60)                    # lease expires, majority elects
        self.assertNotEqual(c.nodes[0].role.value, "primary")
        # The router now reaches only the majority primary.
        self.assertTrue(c.write("majority", "ok").committed)

    def test_no_two_primaries_same_term(self):
        c = Cluster(5, mode="quorum", seed=42)
        write_n(c, 3)
        c.run_ticks(30)
        c.partition([[0, 1], [2, 3, 4]])
        for _ in range(20):
            c.run_ticks(10)
            primaries = [n for n in c.nodes
                         if n.alive and n.role.value == "primary"]
            terms = [n.term for n in primaries]
            self.assertEqual(len(terms), len(set(terms)))
        c.heal_partition()
        c.run_ticks(80)
        primaries = [n for n in c.nodes
                     if n.alive and n.role.value == "primary"]
        self.assertEqual(len(primaries), 1)

    def test_cascading_failure_safety_over_availability(self):
        report = chaos.cascading_failure()
        self.assertIsNotNone(report["primary_after_two_losses"])
        self.assertTrue(report["write_after_two_losses_committed"])
        self.assertIsNone(report["primary_after_three_losses"])
        self.assertIn("leaderless",
                      report["write_after_three_losses_error"])


class TestReadRouting(unittest.TestCase):
    def test_strong_read_from_primary(self):
        c = Cluster(3, mode="async", seed=42)
        c.write("a", "1")
        r = c.read("a", consistency="strong")
        self.assertEqual(r.value, "1")
        self.assertEqual(r.served_by, 0)

    def test_read_your_writes_never_stale(self):
        report = chaos.read_your_writes_under_lag()
        self.assertIsNone(report["stale_value"])
        self.assertEqual(report["stale_by_entries"], 1)
        self.assertEqual(report["ryw_value"], "100")
        self.assertEqual(report["ryw_after_catchup_value"], "100")
        # After catch-up the read is offloaded to a replica.
        self.assertNotEqual(report["ryw_after_catchup_served_by"], 0)

    def test_ryw_waits_for_replica_when_primary_down(self):
        c = Cluster(3, mode="quorum", seed=42)
        c.write("a", "1", client_id="alice")
        c.run_ticks(40)
        c.failover()
        r = c.read("a", client_id="alice",
                   consistency="read_your_writes", wait_ticks=60)
        self.assertEqual(r.value, "1")

    def test_ryw_raises_when_floor_unreachable(self):
        c = Cluster(3, mode="async", seed=42)
        c.write("a", "1", client_id="alice")
        c.kill_node(0)                     # only lagging replicas remain
        with self.assertRaises(StaleReadError):
            c.read("a", client_id="alice",
                   consistency="read_your_writes", wait_ticks=5)

    def test_monotonic_reads_session_floor(self):
        c = Cluster(3, mode="quorum", seed=42)
        write_n(c, 3)
        c.run_ticks(40)
        c.read("k2", client_id="alice", consistency="strong")
        sess = c.session("alice")
        self.assertGreaterEqual(sess.freshness_floor, 3)
        r = c.read("k0", client_id="alice",
                   consistency="read_your_writes")
        self.assertGreaterEqual(r.applied_lsn, 3)

    def test_stale_read_reports_staleness(self):
        c = Cluster(3, mode="async", seed=42)
        write_n(c, 4)
        r = c.read("k3", client_id="bob", consistency="stale")
        self.assertEqual(r.stale_by_entries, 4)
        self.assertIsNone(r.value)

    def test_unknown_consistency_rejected(self):
        c = Cluster(3, mode="quorum", seed=42)
        with self.assertRaises(ValueError):
            c.read("a", consistency="linearizable-ish")


class TestChaosAndRecovery(unittest.TestCase):
    def test_packet_loss_eventually_converges(self):
        report = chaos.packet_loss_retry()
        self.assertEqual(report["committed"], 6)
        self.assertGreater(report["messages_dropped"], 0)
        self.assertTrue(report["converged"])

    def test_replica_crash_rejoin_catchup(self):
        report = chaos.replica_crash_rejoin_catchup()
        self.assertEqual(report["committed_while_down"], 6)
        self.assertEqual(report["lag_while_down"][2], 6)
        self.assertIsNotNone(report["catchup_ticks"])
        self.assertLess(report["catchup_ticks"], 60)
        self.assertTrue(report["converged"])

    def test_partition_heal_converges_logs(self):
        c = Cluster(5, mode="quorum", seed=42)
        write_n(c, 3)
        c.run_ticks(30)
        c.partition([[0, 1], [2, 3, 4]])
        c.run_ticks(90)
        c.write("majority", "history")
        c.run_ticks(30)
        c.heal_partition()
        c.run_ticks(100)
        self.assertTrue(c.logs_converged())
        for node in c.nodes:
            self.assertEqual(node.kv["majority"], "history")

    def test_drop_rate_validation(self):
        c = Cluster(3, mode="quorum", seed=42)
        with self.assertRaises(ValueError):
            c.set_drop_rate(1.0)
        with self.assertRaises(ValueError):
            c.set_drop_rate(-0.1)

    def test_all_scenarios_run(self):
        reports = chaos.run_all(seed=42)
        self.assertEqual(len(reports), len(chaos.SCENARIOS))
        for name, report in reports.items():
            self.assertIsInstance(report, dict, name)


class TestDeterminism(unittest.TestCase):
    def _run_script(self, seed):
        c = Cluster(5, mode="quorum", seed=seed)
        write_n(c, 10)
        c.run_ticks(30)
        c.failover()
        write_n(c, 5, prefix="b")
        c.run_ticks(60)
        return c

    def test_same_seed_identical_events_and_metrics(self):
        a, b = self._run_script(42), self._run_script(42)
        self.assertEqual(a.events, b.events)
        self.assertEqual(a.metrics(), b.metrics())
        self.assertEqual(a.snapshot(), b.snapshot())

    def test_different_seed_still_correct(self):
        c = self._run_script(1234)
        self.assertTrue(c.logs_converged())
        self.assertIsNotNone(c.primary())

    def test_metrics_shape(self):
        c = Cluster(3, mode="quorum", seed=42)
        write_n(c, 3)
        m = c.metrics()
        for key in ("tick", "mode", "primary", "term", "writes_committed",
                    "commit_latency_ticks", "ack_delay_ticks",
                    "elections_won", "messages_sent", "lag"):
            self.assertIn(key, m)
        self.assertEqual(m["writes_committed"], 3)

    def test_mode_enum_parse(self):
        self.assertIs(ReplicationMode.parse("sync"), ReplicationMode.SYNC)
        self.assertIs(ReplicationMode.parse(ReplicationMode.ASYNC),
                      ReplicationMode.ASYNC)


if __name__ == "__main__":
    unittest.main()
