#!/usr/bin/env python3
"""
Block 管理 + Prefix Caching 测试

直接测试 BlockManager：
- allocate/deallocate/may_append/can_allocate
- Prefix Caching：相同前缀的序列共享 block
- 引用计数：共享 block 在所有引用释放后才归还
- 边界条件：block_size 整数倍长度、超出 block_size 的序列
"""

import json
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def test_basic_allocate_deallocate():
    """测试基本的分配和释放"""
    block_size = 256
    num_blocks = 10
    bm = BlockManager(num_blocks, block_size)

    # 创建一个短序列（1 个 block）
    seq = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=100))

    assert bm.can_allocate(seq), "应该能分配"
    bm.allocate(seq)
    assert len(seq.block_table) == 1
    assert len(bm.free_block_ids) == num_blocks - 1
    assert len(bm.used_block_ids) == 1

    bm.deallocate(seq)
    assert len(seq.block_table) == 0
    assert len(bm.free_block_ids) == num_blocks
    assert len(bm.used_block_ids) == 0

    return {"test": "basic_allocate_deallocate", "passed": True}


def test_multi_block_allocation():
    """测试多 block 分配"""
    block_size = 256
    num_blocks = 10
    bm = BlockManager(num_blocks, block_size)

    # 创建一个需要 2 个 block 的序列
    token_ids = list(range(300))  # 300 tokens > 256
    seq = Sequence(token_ids, SamplingParams(max_tokens=100))

    assert seq.num_blocks == 2
    assert bm.can_allocate(seq)
    bm.allocate(seq)
    assert len(seq.block_table) == 2
    assert len(bm.free_block_ids) == num_blocks - 2

    bm.deallocate(seq)
    assert len(bm.free_block_ids) == num_blocks

    return {"test": "multi_block_allocation", "passed": True}


def test_can_allocate_insufficient_blocks():
    """测试 block 不足时的拒绝"""
    block_size = 256
    num_blocks = 2
    bm = BlockManager(num_blocks, block_size)

    # 需要 2 个 block
    seq1 = Sequence(list(range(300)), SamplingParams(max_tokens=100))
    bm.allocate(seq1)

    # 再创建一个需要 2 个 block 的序列
    seq2 = Sequence(list(range(300)), SamplingParams(max_tokens=100))
    assert not bm.can_allocate(seq2), "应该无法分配（block 不足）"

    bm.deallocate(seq1)
    assert bm.can_allocate(seq2), "释放后应该能分配"

    return {"test": "can_allocate_insufficient", "passed": True}


def test_prefix_caching():
    """测试 Prefix Caching：相同前缀的序列共享 block"""
    block_size = 256
    num_blocks = 10
    bm = BlockManager(num_blocks, block_size)

    # 两个序列共享相同的前缀
    common_prefix = list(range(256))  # 刚好 1 个 block
    seq1 = Sequence(common_prefix + [1000, 1001], SamplingParams(max_tokens=100))
    seq2 = Sequence(common_prefix + [2000, 2001], SamplingParams(max_tokens=100))

    bm.allocate(seq1)
    used_after_seq1 = len(bm.used_block_ids)

    bm.allocate(seq2)
    used_after_seq2 = len(bm.used_block_ids)

    # seq2 应该复用了 seq1 的第一个 block
    assert seq1.block_table[0] == seq2.block_table[0], "应该共享同一个 block"
    assert used_after_seq2 == used_after_seq1 + 1, "应该只多分配 1 个 block（第二个 block）"

    # 验证引用计数
    shared_block = bm.blocks[seq1.block_table[0]]
    assert shared_block.ref_count == 2, "共享 block 的引用计数应为 2"

    # 释放 seq1（seq1 的独占 block 被释放，共享 block 保留）
    bm.deallocate(seq1)
    assert shared_block.ref_count == 1, "释放 seq1 后引用计数应为 1"
    assert len(bm.used_block_ids) == used_after_seq2 - 1, "seq1 的独占 block 已释放，共享 block 仍在使用"

    # 释放 seq2
    bm.deallocate(seq2)
    assert shared_block.ref_count == 0, "释放 seq2 后引用计数应为 0"
    assert len(bm.used_block_ids) == 0, "所有 block 已释放"

    return {"test": "prefix_caching", "passed": True}


def test_reference_counting():
    """测试引用计数：共享 block 在所有引用释放后才归还"""
    block_size = 256
    num_blocks = 5
    bm = BlockManager(num_blocks, block_size)

    prefix = list(range(256))
    seq1 = Sequence(prefix + [1], SamplingParams(max_tokens=100))
    seq2 = Sequence(prefix + [2], SamplingParams(max_tokens=100))
    seq3 = Sequence(prefix + [3], SamplingParams(max_tokens=100))

    bm.allocate(seq1)
    bm.allocate(seq2)
    bm.allocate(seq3)

    shared_block = bm.blocks[seq1.block_table[0]]
    assert shared_block.ref_count == 3

    bm.deallocate(seq1)
    assert shared_block.ref_count == 2
    assert shared_block.block_id in bm.used_block_ids

    bm.deallocate(seq2)
    assert shared_block.ref_count == 1
    assert shared_block.block_id in bm.used_block_ids

    bm.deallocate(seq3)
    assert shared_block.ref_count == 0
    assert shared_block.block_id not in bm.used_block_ids

    return {"test": "reference_counting", "passed": True}


def test_may_append():
    """测试 may_append：decode 过程中的 block 管理"""
    block_size = 256
    num_blocks = 5
    bm = BlockManager(num_blocks, block_size)

    # 创建一个 block_size - 1 长度的序列（再加 1 个 token 就满一个 block）
    token_ids = list(range(block_size - 1))
    seq = Sequence(token_ids, SamplingParams(max_tokens=1000))
    bm.allocate(seq)

    assert len(seq.block_table) == 1

    # 添加 1 个 token，使 block 刚好满
    seq.append_token(9999)
    bm.may_append(seq)
    assert len(seq.block_table) == 1, "block 刚好满，不需要新 block"

    # 再添加 1 个 token，需要新 block
    seq.append_token(9998)
    bm.may_append(seq)
    assert len(seq.block_table) == 2, "溢出需要新 block"

    bm.deallocate(seq)

    return {"test": "may_append", "passed": True}


def test_boundary_block_size_multiple():
    """测试边界条件：block_size 整数倍长度"""
    block_size = 256
    num_blocks = 5
    bm = BlockManager(num_blocks, block_size)

    # 恰好 1 个 block
    seq1 = Sequence(list(range(block_size)), SamplingParams(max_tokens=100))
    assert seq1.num_blocks == 1
    bm.allocate(seq1)
    assert len(seq1.block_table) == 1

    # 恰好 2 个 block
    seq2 = Sequence(list(range(block_size * 2)), SamplingParams(max_tokens=100))
    assert seq2.num_blocks == 2
    bm.allocate(seq2)
    assert len(seq2.block_table) == 2

    bm.deallocate(seq1)
    bm.deallocate(seq2)

    return {"test": "boundary_block_size_multiple", "passed": True}


def main():
    print("=" * 60)
    print("Block 管理 + Prefix Caching 测试")
    print("=" * 60)

    tests = [
        test_basic_allocate_deallocate,
        test_multi_block_allocation,
        test_can_allocate_insufficient_blocks,
        test_prefix_caching,
        test_reference_counting,
        test_may_append,
        test_boundary_block_size_multiple,
    ]

    results = []
    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            result = test_fn()
            results.append(result)
            passed += 1
            print(f"  PASS: {result['test']}")
        except AssertionError as e:
            results.append({"test": test_fn.__name__, "passed": False, "error": str(e)})
            failed += 1
            print(f"  FAIL: {test_fn.__name__} - {e}")
        except Exception as e:
            results.append({"test": test_fn.__name__, "passed": False, "error": str(e)})
            failed += 1
            print(f"  ERROR: {test_fn.__name__} - {e}")

    print(f"\n结果: {passed} passed, {failed} failed, {len(tests)} total")

    output = {
        "test_name": "block_manager",
        "passed": passed,
        "failed": failed,
        "total": len(tests),
        "all_passed": failed == 0,
        "results": results,
    }
    with open("tests/test_preemptive_scheduling/block_manager_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n结果已保存到 tests/test_preemptive_scheduling/block_manager_results.json")
    return output


if __name__ == "__main__":
    main()
