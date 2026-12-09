"""Tests for the loopback-only Chitin-PoW testnet PoC."""

import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pqmine.partial_isd import PartialISDParams, solve_and_verify
from pqmine.verifier import PoWParams, Share, verify_share
from pqmine.testnet import (
    Block,
    BlockHeader,
    Chain,
    ChainParams,
    LocalNode,
    TestnetError,
    cumulative_work,
    make_genesis,
    mine_next_block,
    validate_chain,
    validate_block,
)


class TestnetConsensusTests(unittest.TestCase):
    def setUp(self):
        self.params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
        )
        self.chain = Chain(self.params, miner_id="alice")

    def test_genesis_and_mined_block_validate(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(validate_block(block, self.chain.tip, self.params))
        self.assertTrue(self.chain.add_block(block))
        self.assertEqual(self.chain.height, 1)
        self.assertTrue(validate_chain(self.chain.blocks, self.params))

    def test_wrong_nonce_replay_is_rejected(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        for nonce in range(block.nonce + 1, block.nonce + 129):
            replay = Block(block.header, nonce, block.support)
            if not validate_block(replay, self.chain.tip, self.params):
                break
        else:
            self.fail("bounded nonce search found no invalid replay")
        self.assertFalse(validate_block(replay, self.chain.tip, self.params))

    def test_duplicate_support_is_rejected(self):
        header = BlockHeader(
            version=1, height=1, previous_hash=self.chain.tip.block_id,
            timestamp=1, miner_id="alice", matched_bits=self.params.pow.matched_bits,
        )
        bad = Block(header, nonce=0, support=(1, 1))
        self.assertFalse(validate_block(bad, self.chain.tip, self.params))

    def test_chain_rejects_wrong_parent_and_height(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(self.chain.add_block(block))
        wrong_header = BlockHeader(
            version=1, height=3, previous_hash="00" * 32,
            timestamp=2, miner_id="alice", matched_bits=self.params.pow.matched_bits,
        )
        wrong = Block(wrong_header, nonce=0, support=(1,))
        self.assertFalse(self.chain.add_block(wrong))

    def test_json_round_trip_preserves_block(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        decoded = Block.from_dict(block.to_dict())
        self.assertEqual(decoded, block)
        self.assertEqual(decoded.block_id, block.block_id)

    def test_cumulative_work_rejects_non_decreasing_ancestry(self):
        parent = Block(
            BlockHeader(1, 2, "00" * 32, 1, "parent"),
            0,
            (1,),
        )
        child = Block(
            BlockHeader(1, 2, parent.block_id, 2, "child"),
            0,
            (1,),
        )
        with self.assertRaises(TestnetError):
            cumulative_work(child, {parent.block_id: parent})

    def test_json_decoder_rejects_numeric_coercion_and_bad_identifiers(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        payload = block.to_dict()

        cases = [
            ("header.version", {"header": {**payload["header"], "version": True}}),
            ("header.timestamp", {"header": {**payload["header"], "timestamp": 1.5}}),
            ("header.miner_id", {"header": {**payload["header"], "miner_id": 7}}),
            ("header.previous_hash", {"header": {**payload["header"], "previous_hash": "x"}}),
            ("nonce", {"nonce": True}),
            ("support", {"support": {"0": 1}}),
            ("support index", {"support": [True]}),
            ("block_id", {"block_id": payload["block_id"].upper()}),
        ]
        for field, change in cases:
            with self.subTest(field=field):
                malformed = dict(payload)
                malformed.update(change)
                with self.assertRaises(TestnetError):
                    Block.from_dict(malformed)

    def test_competing_valid_branch_with_more_work_wins(self):
        first = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(self.chain.add_block(first))
        side_parent = self.chain.genesis
        side = mine_next_block(
            Chain.from_blocks(self.params, [side_parent]),
            self.params,
            miner_id="bob",
            max_nonces=128,
        )
        self.assertTrue(self.chain.add_block(side))
        self.assertEqual(self.chain.tip.block_id, max(first.block_id, side.block_id))
        self.assertEqual(self.chain.height, 1)

    def test_longer_side_branch_reorganizes_tip(self):
        first = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(self.chain.add_block(first))
        side_chain = Chain.from_blocks(self.params, [self.chain.genesis])
        side_one = mine_next_block(side_chain, self.params, miner_id="bob", max_nonces=128)
        self.assertTrue(side_chain.add_block(side_one))
        side_two = mine_next_block(side_chain, self.params, miner_id="bob", max_nonces=128)
        self.assertTrue(side_chain.add_block(side_two))
        self.assertTrue(self.chain.add_block(side_one))
        self.assertTrue(self.chain.add_block(side_two))
        self.assertEqual(self.chain.tip.block_id, side_two.block_id)
        self.assertEqual(
            [b.block_id for b in self.chain.blocks],
            [self.chain.genesis.block_id, side_one.block_id, side_two.block_id],
        )

    def test_equal_height_tie_uses_deterministic_block_id(self):
        left = mine_next_block(self.chain, self.params, miner_id="left", max_nonces=128)
        right = mine_next_block(
            Chain.from_blocks(self.params, [self.chain.genesis]),
            self.params,
            miner_id="right",
            max_nonces=128,
        )
        self.assertTrue(self.chain.add_block(left))
        self.assertTrue(self.chain.add_block(right))
        self.assertEqual(self.chain.tip.block_id, max(left.block_id, right.block_id))

    def test_cumulative_work_beats_taller_lower_difficulty_branch(self):
        params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
            target_block_seconds=10,
            retarget_interval=2,
            max_retarget_step=4,
        )
        main = Chain(params)
        first = mine_next_block(main, params, miner_id="main", max_nonces=128)
        self.assertTrue(main.add_block(first))
        low = Chain.from_blocks(params, [main.genesis])
        low_one = mine_next_block(low, params, miner_id="low", max_nonces=128)
        self.assertTrue(low.add_block(low_one))
        low_two = mine_next_block(low, params, miner_id="low", max_nonces=128)
        self.assertTrue(low.add_block(low_two))
        low_three = mine_next_block(low, params, miner_id="low", max_nonces=128)
        self.assertTrue(low.add_block(low_three))
        self.assertTrue(main.add_block(low_one))
        self.assertTrue(main.add_block(low_two))
        self.assertTrue(main.add_block(low_three))
        self.assertEqual(main.tip.block_id, low_three.block_id)

    def test_shorter_high_work_branch_beats_taller_low_work_branch(self):
        params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
            target_block_seconds=10,
            retarget_interval=2,
            max_retarget_step=4,
        )
        high = Chain(params)
        high_blocks = []
        for timestamp in (10, 30, 50, 70):
            block = mine_next_block(
                high, params, miner_id="high", max_nonces=128,
                timestamp=timestamp,
            )
            self.assertTrue(high.add_block(block))
            high_blocks.append(block)
        low = Chain(params)
        low_blocks = []
        for timestamp in (10, 100, 101, 200, 300):
            block = mine_next_block(
                low, params, miner_id="low", max_nonces=128,
                timestamp=timestamp,
            )
            self.assertTrue(low.add_block(block))
            low_blocks.append(block)
        for block in low_blocks:
            self.assertTrue(high.add_block(block))
        self.assertEqual(high.height, 4)
        self.assertEqual(low.height, 5)
        self.assertEqual(high.tip.block_id, high_blocks[-1].block_id)

    def test_equal_height_tie_is_stable_after_persistence(self):
        left = mine_next_block(self.chain, self.params, miner_id="left", max_nonces=128)
        right = mine_next_block(
            Chain.from_blocks(self.params, [self.chain.genesis]),
            self.params,
            miner_id="right",
            max_nonces=128,
        )
        self.assertTrue(self.chain.add_block(left))
        self.assertTrue(self.chain.add_block(right))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tie.json"
            self.chain.save(path)
            restored = Chain.load(path, self.params)
        self.assertEqual(restored.tip.block_id, self.chain.tip.block_id)
        self.assertEqual(restored.height, 1)

    def test_duplicate_block_is_rejected(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(self.chain.add_block(block))
        self.assertFalse(self.chain.add_block(block))

    def test_profile_id_is_bound_to_genesis_and_header(self):
        self.assertEqual(self.chain.profile_id, self.params.profile_id)
        self.assertIn(self.params.profile_id, self.chain.genesis.header.profile_id)
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertEqual(block.header.profile_id, self.params.profile_id)

    def test_persistence_restart_round_trip(self):
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(self.chain.add_block(block))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chain.json"
            self.chain.save(path)
            restored = Chain.load(path, self.params)
            self.assertEqual(restored.height, self.chain.height)
            self.assertEqual(restored.tip.block_id, self.chain.tip.block_id)

    def test_persistence_keeps_side_branch(self):
        first = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertTrue(self.chain.add_block(first))
        side = mine_next_block(
            Chain.from_blocks(self.params, [self.chain.genesis]),
            self.params, miner_id="bob", max_nonces=128,
        )
        self.assertTrue(self.chain.add_block(side))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chain.json"
            self.chain.save(path)
            restored = Chain.load(path, self.params)
            self.assertTrue(restored.has_block(first.block_id))
            self.assertTrue(restored.has_block(side.block_id))

    def test_profile_mismatch_is_rejected(self):
        other = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=7),
            max_future_seconds=3600,
        )
        block = mine_next_block(self.chain, self.params, miner_id="alice", max_nonces=128)
        self.assertFalse(Chain(other).add_block(block))


class DifficultyConsensusTests(unittest.TestCase):

    def test_profile_above_satisfiability_cap_is_rejected(self):
        with self.assertRaises(TestnetError):
            ChainParams(
                pow=PoWParams(
                    n_columns=32,
                    syndrome_bits=32,
                    w_max=1,
                    matched_bits=2,
                ),
            )

    def setUp(self):
        self.params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
            target_block_seconds=10,
            retarget_interval=2,
            max_retarget_step=4,
            median_time_window=3,
        )

    def test_header_commits_initial_difficulty(self):
        chain = Chain(self.params)
        block = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=2,
        )
        self.assertEqual(block.header.matched_bits, 8)
        self.assertTrue(chain.add_block(block))

    def test_retarget_changes_difficulty_only_at_window_boundary(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=2,
        )
        self.assertTrue(chain.add_block(first))
        second = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=4,
        )
        self.assertEqual(second.header.matched_bits, 8)
        self.assertTrue(chain.add_block(second))
        third = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=6,
        )
        self.assertEqual(third.header.matched_bits, 9)
        self.assertTrue(chain.add_block(third))
        fourth = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=8,
        )
        self.assertEqual(fourth.header.matched_bits, 9)

    def test_fast_window_increases_difficulty(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=1,
        )
        self.assertTrue(chain.add_block(first))
        second = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=2,
        )
        self.assertTrue(chain.add_block(second))
        third = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=3,
        )
        self.assertEqual(third.header.matched_bits, 9)

    def test_target_window_holds_difficulty(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=10,
        )
        self.assertTrue(chain.add_block(first))
        second = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=30,
        )
        self.assertTrue(chain.add_block(second))
        third = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=50,
        )
        self.assertEqual(third.header.matched_bits, 8)

    def test_non_monotonic_timestamp_is_rejected(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=10,
        )
        self.assertTrue(chain.add_block(first))
        second = Block(
            BlockHeader(
                version=1,
                height=2,
                previous_hash=chain.tip.block_id,
                timestamp=9,
                miner_id="alice",
                matched_bits=self.params.pow.matched_bits,
                profile_id=self.params.profile_id,
            ),
            nonce=0,
            support=(),
        )
        self.assertFalse(chain.add_block(second))

    def test_timestamp_must_exceed_parent_time(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=10,
        )
        self.assertTrue(chain.add_block(first))
        second = Block(
            BlockHeader(
                version=1,
                height=2,
                previous_hash=chain.tip.block_id,
                timestamp=10,
                miner_id="alice",
                matched_bits=self.params.pow.matched_bits,
                profile_id=self.params.profile_id,
            ),
            nonce=0,
            support=(),
        )
        self.assertFalse(chain.add_block(second))

    def test_timestamp_above_parent_time_is_accepted(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=10,
        )
        self.assertTrue(chain.add_block(first))
        candidate = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=11,
        )
        self.assertGreater(candidate.header.timestamp, first.header.timestamp)

    def test_timestamp_grinding_beyond_consensus_step_is_rejected(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=10,
        )
        self.assertTrue(chain.add_block(first))
        with self.assertRaises(TestnetError):
            mine_next_block(
                chain, self.params, miner_id="alice", max_nonces=128,
                timestamp=10 + self.params.max_future_seconds + 1,
            )

    def test_timestamp_step_boundary_is_accepted(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=10,
        )
        self.assertTrue(chain.add_block(first))
        second = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=50,
        )
        self.assertEqual(second.header.timestamp, 50)
        self.assertTrue(chain.add_block(second))

    def test_median_time_past_rejects_stale_timestamp(self):
        chain = Chain(self.params)
        for timestamp in (10, 20, 30):
            block = mine_next_block(
                chain, self.params, miner_id="alice", max_nonces=128,
                timestamp=timestamp,
            )
            self.assertTrue(chain.add_block(block))
        candidate = Block(
            BlockHeader(
                version=1,
                height=4,
                previous_hash=chain.tip.block_id,
                timestamp=20,
                miner_id="alice",
                matched_bits=chain.tip.header.matched_bits,
                profile_id=self.params.profile_id,
            ),
            nonce=0,
            support=(),
        )
        self.assertFalse(chain.add_block(candidate))

    def test_median_time_past_allows_timestamp_above_recent_median(self):
        chain = Chain(self.params)
        for timestamp in (10, 20, 30):
            block = mine_next_block(
                chain, self.params, miner_id="alice", max_nonces=128,
                timestamp=timestamp,
            )
            self.assertTrue(chain.add_block(block))
        candidate = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=31,
        )
        self.assertGreater(candidate.header.timestamp, 30)

    def test_wrong_retargeted_difficulty_is_rejected(self):
        chain = Chain(self.params)
        first = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=2,
        )
        self.assertTrue(chain.add_block(first))
        second = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=4,
        )
        self.assertTrue(chain.add_block(second))
        expected = mine_next_block(
            chain, self.params, miner_id="alice", max_nonces=128, timestamp=6,
        )
        forged_header = BlockHeader(
            version=expected.header.version,
            height=expected.header.height,
            previous_hash=expected.header.previous_hash,
            timestamp=expected.header.timestamp,
            miner_id=expected.header.miner_id,
            profile_id=expected.header.profile_id,
            matched_bits=expected.header.matched_bits + 1,
        )
        forged = Block(forged_header, expected.nonce, expected.support)
        self.assertFalse(chain.add_block(forged))


class ChainWalkConsensusTests(unittest.TestCase):
    """validate_chain must hand validate_block the ancestry it accumulated.

    validate_block applies the median-time-past rule from the validated
    ancestors it is given. Without them it rejects a valid multi-block walk
    because the recent ancestry is missing. These tests also isolate the
    timestamp rule using otherwise valid proofs.
    """

    def setUp(self):
        # Three mined blocks cross one retarget boundary after height two.
        self.params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
            target_block_seconds=10,
            retarget_interval=2,
            max_retarget_step=4,
            median_time_window=3,
        )

    def _mined_chain(self, timestamps):
        chain = Chain(self.params, miner_id="alice")
        for timestamp in timestamps:
            block = mine_next_block(
                chain, self.params, miner_id="alice", max_nonces=128,
                timestamp=timestamp,
            )
            self.assertTrue(chain.add_block(block))
        return chain

    def test_multi_block_chain_with_retarget_boundary_validates(self):
        chain = self._mined_chain((2, 4, 6))
        blocks = chain.blocks
        self.assertEqual([b.header.height for b in blocks], [0, 1, 2, 3])
        # The parent-only view is insufficient past the first transition, which
        # is exactly what validate_chain must supply.
        self.assertTrue(validate_block(blocks[1], blocks[0], self.params))
        self.assertTrue(validate_chain(blocks, self.params))

    def _candidate_with_valid_pow(self, chain, timestamp):
        tip = chain.tip
        # These fixtures extend height three, away from a retarget boundary.
        self.assertEqual(tip.header.height, 3)
        header = BlockHeader(
            version=1,
            height=4,
            previous_hash=tip.block_id,
            timestamp=timestamp,
            miner_id="alice",
            matched_bits=tip.header.matched_bits,
            profile_id=self.params.profile_id,
        )
        header_bytes = self.params.network.encode("ascii") + b"\x00" + header.canonical_bytes()
        pow_params = replace(self.params.pow, matched_bits=header.matched_bits)
        attack_params = PartialISDParams(
            syndrome_bits=pow_params.syndrome_bits,
            matched_bits=pow_params.matched_bits,
            max_weight=pow_params.w_max,
            max_candidates=128,
        )
        for nonce in range(128):
            _, share = solve_and_verify(header_bytes, nonce, pow_params, attack_params)
            if share is not None:
                self.assertTrue(verify_share(share, pow_params).valid)
                return Block(header, share.nonce, tuple(sorted(share.support)))
        self.fail("bounded fixture could not find valid PoW")

    def test_stale_timestamp_past_median_is_rejected_by_chain_walk(self):
        chain = self._mined_chain((10, 20, 30))
        blocks = list(chain.blocks)
        stale = self._candidate_with_valid_pow(chain, 20)
        self.assertFalse(validate_chain(blocks + [stale], self.params))

    def test_timestamp_above_median_below_parent_is_accepted(self):
        chain = self._mined_chain((10, 20, 30))
        candidate = self._candidate_with_valid_pow(chain, 21)
        self.assertLess(candidate.header.timestamp, chain.tip.header.timestamp)
        self.assertTrue(validate_chain(list(chain.blocks) + [candidate], self.params))

    def test_broken_linkage_is_rejected_by_chain_walk(self):
        chain = self._mined_chain((2, 4, 6))
        blocks = list(chain.blocks)
        tipped = blocks[2]
        mislinked = Block(
            BlockHeader(
                version=1,
                height=tipped.header.height,
                # Points at genesis while its height and proof come from the
                # block on top of it: a different linkage, same payload.
                previous_hash=blocks[0].block_id,
                timestamp=tipped.header.timestamp,
                miner_id=tipped.header.miner_id,
                matched_bits=tipped.header.matched_bits,
                profile_id=self.params.profile_id,
            ),
            nonce=tipped.nonce,
            support=tipped.support,
        )
        self.assertNotEqual(mislinked.block_id, tipped.block_id)
        # A valid proof bound to the wrong parent must not be reusable.
        self.assertFalse(validate_chain(blocks[:2] + [mislinked], self.params))
        # A truncated chain that skips a height is not a valid sequence either.
        self.assertFalse(validate_chain(blocks[:1] + blocks[2:], self.params))


class TestnetNodeTests(unittest.TestCase):

    def setUp(self):
        self.params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
        )
        self.nodes = []

    def tearDown(self):
        for node in self.nodes:
            node.stop()

    def test_two_loopback_nodes_sync_a_mined_block(self):
        a = LocalNode(self.params, "alice")
        b = LocalNode(self.params, "bob")
        self.nodes = [a, b]
        a.start(port=0)
        b.start(port=0)
        a.peers = [b.url]
        block = a.mine_and_broadcast(max_nonces=128)
        self.assertEqual(a.chain.height, 1)
        self.assertEqual(b.chain.tip.block_id, block.block_id)
        self.assertFalse(b.receive_block(block))  # duplicate broadcast is rejected
        self.assertEqual(b.chain.height, 1)
        status = json.loads(urlopen(b.url + "/status", timeout=2).read())
        self.assertEqual(status["height"], 1)

    def test_http_chain_endpoint_is_loopback_testnet_only(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        raw = urlopen(node.url + "/chain", timeout=2).read()
        payload = json.loads(raw)
        self.assertEqual(payload["network"], "chitin-pow-loopback-testnet")
        self.assertEqual(payload["height"], 0)
        self.assertEqual(payload["profile_id"], self.params.profile_id)

    def test_http_graph_endpoint_exposes_all_known_branches(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        first = node.mine_and_broadcast(max_nonces=128)
        side = mine_next_block(
            Chain.from_blocks(self.params, [node.chain.genesis]),
            self.params, miner_id="side", max_nonces=128,
        )
        self.assertTrue(node.chain.add_block(side))
        payload = json.loads(urlopen(node.url + "/graph", timeout=2).read())
        ids = {item["block_id"] for item in payload["blocks"]}
        self.assertEqual(payload["network"], self.params.network)
        self.assertIn(first.block_id, ids)
        self.assertIn(side.block_id, ids)
        self.assertEqual(len(ids), 3)
        self.assertEqual(payload["tip"], node.chain.tip.block_id)

    def test_oversized_and_malformed_block_payloads_are_rejected(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        for payload in (b"not-json", b"{}", b"x" * (node.params.max_payload_bytes + 1)):
            request = Request(
                node.url + "/block", data=payload,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with self.assertRaises(HTTPError) as error:
                urlopen(request, timeout=2)
            self.assertEqual(error.exception.code, 400)

    def test_http_profile_mismatch_is_rejected(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        other = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=7),
            max_future_seconds=3600,
        )
        foreign = mine_next_block(Chain(other), other, miner_id="foreign", max_nonces=128)
        request = Request(
            node.url + "/block", data=json.dumps(foreign.to_dict()).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(request, timeout=2)
        self.assertEqual(error.exception.code, 400)

    def test_http_sync_imports_a_branch(self):
        source = LocalNode(self.params, "source")
        target = LocalNode(self.params, "target")
        self.nodes = [source, target]
        source.start(port=0)
        target.start(port=0)
        block = source.mine_and_broadcast(max_nonces=128)
        # Target did not receive it; import the full source chain explicitly.
        request = Request(
            target.url + "/sync", data=json.dumps(source.chain.to_dict()).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=2) as response:
            payload = json.loads(response.read())
        self.assertTrue(payload["accepted"])
        self.assertEqual(target.chain.tip.block_id, block.block_id)
        self.assertEqual(payload["height"], 1)

    def test_http_sync_selects_cumulative_work_tip(self):
        source = LocalNode(self.params, "source")
        target = LocalNode(self.params, "target")
        self.nodes = [source, target]
        source.start(port=0)
        target.start(port=0)
        source.mine_and_broadcast(max_nonces=128)
        second = source.mine_and_broadcast(max_nonces=128)
        with urlopen(Request(
            target.url + "/sync",
            data=json.dumps(source.chain.to_dict()).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        ), timeout=2) as response:
            result = json.loads(response.read())
        self.assertTrue(result["accepted"])
        self.assertEqual(target.chain.tip.block_id, second.block_id)
        self.assertEqual(target.chain.work, source.chain.work)

    def test_http_sync_selects_high_work_branch_from_full_graph(self):
        params = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=8),
            max_future_seconds=3600,
            target_block_seconds=10,
            retarget_interval=2,
            max_retarget_step=4,
        )
        high = Chain(params)
        high_blocks = []
        for timestamp in (10, 30, 50, 70):
            block = mine_next_block(
                high, params, miner_id="high", max_nonces=128, timestamp=timestamp,
            )
            self.assertTrue(high.add_block(block))
            high_blocks.append(block)
        low = Chain(params)
        low_blocks = []
        for timestamp in (10, 100, 101, 200, 300):
            block = mine_next_block(
                low, params, miner_id="low", max_nonces=128, timestamp=timestamp,
            )
            self.assertTrue(low.add_block(block))
            low_blocks.append(block)
        self.assertGreater(high.work, low.work)
        for block in low_blocks:
            self.assertTrue(high.add_block(block))

        source = LocalNode(params, "source")
        target = LocalNode(params, "target")
        source.chain = high
        self.nodes = [source, target]
        source.start(port=0)
        target.start(port=0)
        payload = json.dumps(high.to_dict(include_all=True)).encode()
        with urlopen(Request(
            target.url + "/sync", data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        ), timeout=2) as response:
            result = json.loads(response.read())
        self.assertTrue(result["accepted"])
        self.assertEqual(target.chain.tip.block_id, high_blocks[-1].block_id)
        self.assertEqual(target.chain.work, high.work)

    def test_http_sync_rejects_wrong_profile(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        other = ChainParams(
            pow=PoWParams(n_columns=32, syndrome_bits=32, w_max=4, matched_bits=7),
            max_future_seconds=3600,
        )
        foreign = LocalNode(other, "foreign")
        foreign.start(port=0)
        try:
            request = Request(
                node.url + "/sync", data=json.dumps(foreign.chain.to_dict()).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with self.assertRaises(HTTPError) as error:
                urlopen(request, timeout=2)
            self.assertEqual(error.exception.code, 400)
        finally:
            foreign.stop()

    def test_http_sync_payload_limit_applies(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        payload = b"x" * (node.params.max_payload_bytes + 1)
        request = Request(
            node.url + "/sync", data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(request, timeout=2)
        self.assertEqual(error.exception.code, 400)

    def test_sync_import_is_transactional_on_orphan(self):
        source = LocalNode(self.params, "source")
        target = LocalNode(self.params, "target")
        self.nodes = [source, target]
        source.start(port=0)
        target.start(port=0)
        first = source.mine_and_broadcast(max_nonces=128)
        payload = source.chain.to_dict()
        payload["blocks"].append({
            "header": {
                "version": 1, "height": 99, "previous_hash": "11" * 32,
                "timestamp": 99, "miner_id": "orphan",
                "profile_id": self.params.profile_id,
            },
            "nonce": 0, "support": [0],
        })
        before = target.chain.tip.block_id
        self.assertFalse(target.receive_chain(payload))
        self.assertEqual(target.chain.tip.block_id, before)
        self.assertFalse(target.chain.has_block(first.block_id))

    def test_restart_loads_persisted_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "node.json"
            first = LocalNode(self.params, "first", state_path=path)
            first.start(port=0)
            block = first.mine_and_broadcast(max_nonces=128)
            first.stop()
            restarted = LocalNode(self.params, "restarted", state_path=path)
            self.nodes.append(restarted)
            restarted.start(port=0)
            self.assertEqual(restarted.chain.tip.block_id, block.block_id)
            self.assertEqual(restarted.chain.height, 1)
            restarted.stop()

    def test_reconcile_peer_chain_after_missed_blocks(self):
        source = LocalNode(self.params, "source")
        target = LocalNode(self.params, "target")
        self.nodes = [source, target]
        source.start(port=0)
        target.start(port=0)
        source.mine_and_broadcast(max_nonces=128)
        source.mine_and_broadcast(max_nonces=128)
        self.assertEqual(target.chain.height, 0)
        self.assertTrue(target.reconcile_peer(source.url))
        self.assertEqual(target.chain.tip.block_id, source.chain.tip.block_id)

    def test_automatic_peer_sync_recovers_missed_blocks(self):
        source = LocalNode(self.params, "source")
        target = LocalNode(self.params, "target")
        self.nodes = [source, target]
        source.start(port=0)
        target.start(port=0, auto_sync_interval=0.05)
        target.peers = [source.url]
        source.mine_and_broadcast(max_nonces=128)
        source.mine_and_broadcast(max_nonces=128)
        deadline = time.time() + 3
        while time.time() < deadline and target.chain.height < source.chain.height:
            time.sleep(0.05)
        self.assertEqual(target.chain.height, source.chain.height)
        self.assertEqual(target.chain.tip.block_id, source.chain.tip.block_id)

    def test_peer_limit_is_enforced(self):
        node = LocalNode(self.params, "alice")
        self.assertEqual(node.max_peers, 8)
        for index in range(node.max_peers):
            node.add_peer(f"http://127.0.0.1:{40000 + index}")
        with self.assertRaises(TestnetError):
            node.add_peer("http://127.0.0.1:49999")

    def test_reconcile_rejects_oversized_peer_response(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0)
        node.max_sync_bytes = 256
        self.assertFalse(node.reconcile_peer(node.url))
        self.assertEqual(node.chain.height, 0)

    def test_dead_peer_backoff_prevents_hot_loop(self):
        node = LocalNode(self.params, "alice")
        self.nodes = [node]
        node.start(port=0, auto_sync_interval=0.05)
        node.add_peer("http://127.0.0.1:9")
        time.sleep(0.30)
        status = json.loads(urlopen(node.url + "/status", timeout=2).read())
        self.assertLessEqual(status["sync"]["attempts"], 3)
        self.assertGreaterEqual(status["sync"]["backoff_skips"], 1)


if __name__ == "__main__":
    unittest.main()
