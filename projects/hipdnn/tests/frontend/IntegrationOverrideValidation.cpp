// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Frontend integration tests for overridable tensor shapes (RFC 0008,
// validation path). Covers:
//   * All 8 validation rules from RFC §4.2.1, exercised via BOTH the
//     parallel-array overload AND the map-keyed convenience overload where the
//     map representation can express the invalid input.
//   * Frontend pack/unpack round-trip of `is_override_shape_enabled`.
//   * Rule 4 max-shape handling and rule 8 stride-ordering handling.
//   * RFC §7.1 "overrides without flag" rejection.
//
// These integration tests use backend graph lowering and plugin-backed handles;
// GPU-less environments skip them through the common test utility.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "OverrideTestUtils.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <test_plugins/TestPluginCommon.hpp>
#include <test_plugins/TestPluginConstants.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef HIPDNN_ENABLE_SDPA

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{

using ScopedHipdnnHandle
    = std::unique_ptr<std::remove_pointer_t<hipdnnHandle_t>, decltype(&hipdnnDestroy)>;

/// Build a minimal pointwise (RELU) graph with the supplied declared strides
/// and `set_override_shape_enabled(true)`. This is the standard "valid graph
/// to override against" used by every validation test below. Thin wrapper
/// over the shared `buildPointwiseReluGraph` helper.
std::shared_ptr<Graph> createOverridableGraph(const std::string& graphName,
                                              const std::vector<int64_t>& declaredDims,
                                              const std::vector<int64_t>& declaredStrides)
{
    return hipdnn_tests::override_test_utils::buildPointwiseReluGraph(
        graphName, declaredDims, declaredStrides, /*overrideShapeEnabled=*/true);
}

// Bring the shared `compileGraph(graph, handle)` helper into the file's
// anonymous namespace so existing call sites resolve unqualified.
using hipdnn_tests::override_test_utils::compileGraph;

/// Common fixture: load the override-implementing fake (so plan creation
/// succeeds for an override-flag graph) and reset TLS state per test.
class IntegrationOverrideValidationBase : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipInit(0), hipSuccess);
        int deviceId = 0;
        ASSERT_EQ(hipGetDevice(&deviceId), hipSuccess);
        // Reset the TLS LastCallRecord across every override-execute fake
        // plugin that may be loaded. Plugins not loaded in this test process
        // are silently skipped by the no-load symbol lookup.
        hipdnn_tests::override_test_utils::resetAllOverrideFakePluginRecords();

        _implementingPlugin = std::make_unique<ScopedTestPluginLibrary>(
            hipdnn_tests::plugin_constants::testOverrideImplementingPluginPath());

        const std::array<const char*, 1> paths
            = {hipdnn_tests::plugin_constants::testOverrideImplementingPluginPath().c_str()};

        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            ASSERT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
            _handle = nullptr;
        }
        _implementingPlugin.reset();
    }

    /// Convenience: build a 4-D tensor with NCHW packed strides and a tiny
    /// device-side allocation so `variantPack` pointer values are valid.
    static std::vector<int64_t> packedStrides(const std::vector<int64_t>& dims)
    {
        return hipdnn_data_sdk::utilities::generateStrides(dims);
    }

    hipdnnHandle_t _handle = nullptr;
    std::unique_ptr<ScopedTestPluginLibrary> _implementingPlugin;
};

/// Helper: invoke the parallel-array overload and assert validation rejects
/// with `ErrorCode::INVALID_VALUE`. The override-implementing fake plugin
/// must NOT have been called (fixture loads only that plugin). When
/// `expectedRuleSubstring` is non-empty, the returned error message must
/// contain it.
void expectArrayRejected(std::shared_ptr<Graph>& graph,
                         [[maybe_unused]] hipdnnHandle_t handle,
                         const ScopedTestPluginLibrary& implementingPlugin,
                         std::unordered_map<int64_t, void*>& variantPack,
                         const std::vector<int64_t>& uids,
                         const std::vector<std::vector<int64_t>>& shapes,
                         const std::vector<std::vector<int64_t>>& strides,
                         const std::string& expectedRuleSubstring = "")
{
    resetLastCallRecord(implementingPlugin, "OverrideImplementing");
    auto result = graph->execute(handle, variantPack, nullptr, uids, shapes, strides);
    EXPECT_EQ(result.code, ErrorCode::INVALID_VALUE)
        << "Parallel-array overload should have rejected: " << result.err_msg;
    if(!expectedRuleSubstring.empty())
    {
        EXPECT_NE(result.err_msg.find(expectedRuleSubstring), std::string::npos)
            << "Rejection message must identify the failing rule explicitly: " << result.err_msg;
    }
    const auto* record = getLastCallRecord(implementingPlugin, "OverrideImplementing");
    ASSERT_NE(record, nullptr);
    EXPECT_EQ(record->whichEntry, TestPluginExecuteEntry::NONE)
        << "Validation must reject before any backend call.";
}

/// Helper: invoke the map-keyed overload with the same logical payload and
/// assert it rejects with the same `ErrorCode::INVALID_VALUE`.
void expectMapRejected(std::shared_ptr<Graph>& graph,
                       [[maybe_unused]] hipdnnHandle_t handle,
                       const ScopedTestPluginLibrary& implementingPlugin,
                       std::unordered_map<int64_t, void*>& variantPack,
                       const std::unordered_map<int64_t, OverrideEntry>& overrides)
{
    resetLastCallRecord(implementingPlugin, "OverrideImplementing");
    auto result = graph->execute(handle, variantPack, nullptr, overrides);
    EXPECT_EQ(result.code, ErrorCode::INVALID_VALUE)
        << "Map overload should have rejected: " << result.err_msg;
    const auto* record = getLastCallRecord(implementingPlugin, "OverrideImplementing");
    ASSERT_NE(record, nullptr);
    EXPECT_EQ(record->whichEntry, TestPluginExecuteEntry::NONE)
        << "Validation must reject before any backend call.";
}

} // namespace

// ============================================================================
// Per-rule validation tests (RFC §4.2.1, 8 rules) — tested in both overloads
// when the map-keyed representation can express the invalid input.
//
// Rules 1 and 5 only have a parallel-array form (rule 1 is "array length
// consistency", rule 5 is "duplicate UIDs in the parallel-array form"). The
// map overload cannot construct an inconsistent-length input or duplicate
// UIDs by construction, so for those two rules we only have the array form
// by construction, so they are covered by the array form only.
// ============================================================================

class IntegrationOverrideValidation : public IntegrationOverrideValidationBase
{
};

// ----------------------- Rule 1 — Length consistency -----------------------

/// RFC §4.2.1 r1: `override_uids`, `override_shapes`, `override_strides`
/// must all have equal length. The parallel-array overload exposes this rule;
/// the map overload cannot violate it (the values are constructed in lockstep).
TEST_F(IntegrationOverrideValidation, Rule1LengthInconsistencyArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule1_LengthInconsistency", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    // 2 uids, 1 shape, 2 strides — violates r1.
    const std::vector<int64_t> uids = {1, 2};
    const std::vector<std::vector<int64_t>> shapes = {dims};
    const std::vector<std::vector<int64_t>> strides = {packedStrides(dims), packedStrides(dims)};
    expectArrayRejected(graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides);
}

// ----------------------- Rule 2 — Unknown UID -----------------------

TEST_F(IntegrationOverrideValidation, Rule2UnknownUidArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule2_UnknownUid", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    // UID 999 is not a graph tensor.
    const std::vector<int64_t> uids = {999};
    const std::vector<std::vector<int64_t>> shapes = {dims};
    const std::vector<std::vector<int64_t>> strides
        = {hipdnn_data_sdk::utilities::generateStrides(dims)};
    expectArrayRejected(
        graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides, "rule 2");
}

TEST_F(IntegrationOverrideValidation, Rule2UnknownUidMapForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule2_UnknownUid_Map", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[999] = OverrideEntry{dims, packedStrides(dims)};
    expectMapRejected(graph, _handle, *_implementingPlugin, variantPack, overrides);
}

// ----------------------- Rule 3 — Rank mismatch -----------------------

TEST_F(IntegrationOverrideValidation, Rule3RankMismatchArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule3_RankMismatch", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    // Declared rank = 4; supply rank-3 override shape.
    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {{3, 4, 4}};
    const std::vector<std::vector<int64_t>> strides = {{16, 4, 1}};
    expectArrayRejected(
        graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides, "rule 3");
}

TEST_F(IntegrationOverrideValidation, Rule3RankMismatchMapForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule3_RankMismatch_Map", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[1] = OverrideEntry{{3, 4, 4}, {16, 4, 1}};
    expectMapRejected(graph, _handle, *_implementingPlugin, variantPack, overrides);
}

// ----------------------- Rule 4 — Max-shape exceeded -----------------------

/// Plain rule-4 test (parallel-array): override shape value larger than declared.
TEST_F(IntegrationOverrideValidation, Rule4MaxShapeExceededArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule4_MaxShapeExceeded", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    // override H = 8 > declared 4.
    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {{1, 3, 8, 4}};
    const std::vector<std::vector<int64_t>> strides = {{int64_t{3} * 8 * 4, int64_t{8} * 4, 4, 1}};
    expectArrayRejected(
        graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides, "rule 4");
}

TEST_F(IntegrationOverrideValidation, Rule4MaxShapeExceededMapForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule4_MaxShapeExceeded_Map", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[1] = OverrideEntry{
        {1, 3, 8, 4}, {static_cast<int64_t>(3) * 8 * 4, static_cast<int64_t>(8) * 4, 4, 1}};
    expectMapRejected(graph, _handle, *_implementingPlugin, variantPack, overrides);
}

/// Rule 4 currently compares all declared shape values. When wildcards (`-1`)
/// are introduced and the rule changes to "for non-wildcard dimensions only",
/// this test will break and signal the test author to add wildcard-specific
/// coverage. Until then, the test asserts every-shape-value comparison via two
/// equivalent cases: one where the first axis exceeds and one where the last
/// axis exceeds. Both must reject.
TEST_F(IntegrationOverrideValidation, Rule4AllDimsComparedFirstAxis)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph
        = createOverridableGraph("Rule4_AllDimsCompared_FirstAxis", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    // First axis (N) exceeded.
    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {{2, 3, 4, 4}};
    const std::vector<std::vector<int64_t>> strides = {packedStrides({2, 3, 4, 4})};
    expectArrayRejected(graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides);
}

TEST_F(IntegrationOverrideValidation, Rule4AllDimsComparedLastAxis)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph
        = createOverridableGraph("Rule4_AllDimsCompared_LastAxis", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    // Last axis (W) exceeded.
    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {{1, 3, 4, 8}};
    const std::vector<std::vector<int64_t>> strides = {packedStrides({1, 3, 4, 8})};
    expectArrayRejected(graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides);
}

// ----------------------- Rule 5 — Duplicate UIDs -----------------------

/// Rule 5 is parallel-array specific (the map de-duplicates by construction).
TEST_F(IntegrationOverrideValidation, Rule5DuplicateUidsArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule5_DuplicateUids", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    const std::vector<int64_t> uids = {1, 1};
    const std::vector<std::vector<int64_t>> shapes = {dims, dims};
    const std::vector<std::vector<int64_t>> strides = {packedStrides(dims), packedStrides(dims)};
    expectArrayRejected(graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides);
}

// ----------------------- Rule 6 — Positive dim values -----------------------

TEST_F(IntegrationOverrideValidation, Rule6NonPositiveDimArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule6_NonPositiveDim", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {{1, 3, 0, 4}}; // zero is not positive
    const std::vector<std::vector<int64_t>> strides = {packedStrides(dims)};
    expectArrayRejected(
        graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides, "rule 6");
}

TEST_F(IntegrationOverrideValidation, Rule6NonPositiveDimMapForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule6_NonPositiveDim_Map", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[1] = OverrideEntry{{1, 3, 0, 4}, packedStrides(dims)};
    expectMapRejected(graph, _handle, *_implementingPlugin, variantPack, overrides);
}

// ----------------------- Rule 7 — Positive stride values -----------------------

TEST_F(IntegrationOverrideValidation, Rule7NonPositiveStrideArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule7_NonPositiveStride", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {dims};
    const std::vector<std::vector<int64_t>> strides = {{48, 16, 0, 1}}; // zero stride
    expectArrayRejected(
        graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides, "rule 7");
}

TEST_F(IntegrationOverrideValidation, Rule7NonPositiveStrideMapForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule7_NonPositiveStride_Map", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[1] = OverrideEntry{dims, {48, 16, 0, 1}};
    expectMapRejected(graph, _handle, *_implementingPlugin, variantPack, overrides);
}

// ----------------------- Rule 8 — Stride-ordering preserved -----------------------

/// Declared strides `{H*W, W, 1}` (row-major NCHW packed) imply axis
/// ordering argsort_descending = [N, C, H, W]. Override strides must
/// produce the same argsort. Reject any override whose argsort differs.
///
/// Negative case: declared {48, 16, 4, 1} (NCHW, descending) vs. override
/// {1, 4, 16, 48} (NHWC-like ascending) — strict reverse order.
TEST_F(IntegrationOverrideValidation, Rule8StrideOrderingMismatchArrayForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule8_StrideOrdering", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {dims};
    // Declared argsort_descending(48,16,4,1) = {0,1,2,3}; override argsort
    // {1,4,16,48} = {3,2,1,0} — different argsort, must reject.
    const std::vector<std::vector<int64_t>> strides = {{1, 4, 16, 48}};
    expectArrayRejected(
        graph, _handle, *_implementingPlugin, variantPack, uids, shapes, strides, "rule 8");
}

TEST_F(IntegrationOverrideValidation, Rule8StrideOrderingMismatchMapForm)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule8_StrideOrdering_Map", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[1] = OverrideEntry{dims, {1, 4, 16, 48}};
    expectMapRejected(graph, _handle, *_implementingPlugin, variantPack, overrides);
}

/// Positive control: same argsort_descending as declared → must NOT reject
/// for rule-8 reasons. Uses the same numerical strides as declared so all
/// rules pass and the call reaches the override entry.
TEST_F(IntegrationOverrideValidation, Rule8StrideOrderingMatchAccepted)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = createOverridableGraph("Rule8_StrideOrdering_Accepted", dims, packedStrides(dims));
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {dims};
    const std::vector<std::vector<int64_t>> strides
        = {hipdnn_data_sdk::utilities::generateStrides(dims)};

    auto result = graph->execute(_handle, variantPack, nullptr, uids, shapes, strides);
    EXPECT_EQ(result.code, ErrorCode::OK)
        << "Override matching declared stride argsort must not reject for "
           "rule 8: "
        << result.err_msg;
}

/// Rule 8 used to be guarded by `declaredStrides.size() == stride.size()`,
/// which silently no-op'd the entire rule when the declared-stride rank
/// differed from the override-stride rank. Rule 3 catches override-rank vs.
/// declared-DIM mismatches, but a graph whose declared strides differ in rank
/// from its declared dims (a graph-construction issue) used to slip through
/// rule 8 unchecked. The size-equality guard has been removed and replaced
/// with an explicit rank-mismatch error so the inconsistency is surfaced.
TEST_F(IntegrationOverrideValidation, Rule8RankMismatchDeclaredStridesShorter)
{
    // Build a graph where the input tensor's declared dims has rank 4 but
    // declared strides has rank 3. This is constructed inline because
    // `createOverridableGraph` ties declared dims and strides to the same
    // vector by design.
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    // Intentionally mismatched: rank-3 declared strides on a rank-4 dim.
    const std::vector<int64_t> declaredStridesShort = {16, 4, 1};
    const std::vector<int64_t> packedRank4 = {48, 16, 4, 1};

    auto graph = std::make_shared<Graph>();
    graph->set_name("Rule8_RankMismatch_DeclaredStridesShorter")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT)
        .set_override_shape_enabled(true);

    auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1)
        .set_name("X")
        .set_dim(dims)
        .set_stride(declaredStridesShort) // rank-3 stride on rank-4 dim
        .set_data_type(DataType::FLOAT);

    PointwiseAttributes attrs;
    attrs.set_name("relu_node");
    attrs.set_mode(PointwiseMode::RELU_FWD);

    // The output tensor uses well-formed packed strides; only X has the
    // rank-mismatched declared strides we want to exercise.
    auto y = graph->pointwise(x, attrs);
    y->set_uid(2)
        .set_dim(dims)
        .set_stride(packedRank4)
        .set_data_type(DataType::FLOAT)
        .set_output(true);

    // Pre-validation may accept or reject the malformed declared-stride
    // rank; either path is fine because the inconsistency must be surfaced
    // somewhere. Drive the graph as far as possible without aborting. If the
    // graph reaches override-execute, require the rule 8 diagnostic; if graph
    // validation rejects first, the generic tensor shape/stride diagnostic is
    // the expected earlier gate.
    auto stageResult = graph->validate();
    bool reachedOverrideExecuteValidation = false;
    if(stageResult.code == ErrorCode::OK)
    {
        stageResult = graph->build_operation_graph(_handle);
    }
    if(stageResult.code == ErrorCode::OK)
    {
        stageResult = graph->create_execution_plans();
    }
    if(stageResult.code == ErrorCode::OK)
    {
        stageResult = graph->check_support();
    }
    if(stageResult.code == ErrorCode::OK)
    {
        stageResult = graph->build_plans();
    }
    if(stageResult.code == ErrorCode::OK)
    {
        // All compile stages accepted the malformed graph — the rank
        // inconsistency must then be surfaced at execute time. Override
        // stride matches the declared DIM rank (4) so rule 3 passes,
        // but its rank still differs from the declared STRIDE rank (3).
        std::unordered_map<int64_t, void*> variantPack;
        variantPack[1] = nullptr;
        variantPack[2] = nullptr;

        const std::vector<int64_t> uids = {1};
        const std::vector<std::vector<int64_t>> shapes = {dims};
        const std::vector<std::vector<int64_t>> strides = {packedRank4};
        resetLastCallRecord(*_implementingPlugin, "OverrideImplementing");
        reachedOverrideExecuteValidation = true;
        stageResult = graph->execute(_handle, variantPack, nullptr, uids, shapes, strides);
        const auto* record = getLastCallRecord(*_implementingPlugin, "OverrideImplementing");
        ASSERT_NE(record, nullptr);
        EXPECT_EQ(record->whichEntry, TestPluginExecuteEntry::NONE)
            << "Validation must reject before any backend call.";
    }

    // Pin the gate: SOME stage must reject with a non-OK code. If the
    // malformed graph reaches override-execute, the error message must call
    // out rule 8 specifically. If graph validation catches it earlier, that is
    // also correct and the rule 8 validation is unreachable.
    EXPECT_NE(stageResult.code, ErrorCode::OK)
        << "Rank-mismatched declared strides must be surfaced (no silent no-op): "
        << stageResult.err_msg;
    if(reachedOverrideExecuteValidation)
    {
        EXPECT_NE(stageResult.err_msg.find("rule 8"), std::string::npos)
            << "Surfaced error must identify rule 8 as the failing rule: " << stageResult.err_msg;
    }
}

// ============================================================================
// C.6 — Reject "overrides without flag" (RFC §7.1).
// ============================================================================

class IntegrationOverrideValidationFlagAbsent : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipInit(0), hipSuccess);
        int deviceId = 0;
        ASSERT_EQ(hipGetDevice(&deviceId), hipSuccess);
        hipdnn_tests::override_test_utils::resetAllOverrideFakePluginRecords();

        _implementingPlugin = std::make_unique<ScopedTestPluginLibrary>(
            hipdnn_tests::plugin_constants::testOverrideImplementingPluginPath());

        const std::array<const char*, 1> paths
            = {hipdnn_tests::plugin_constants::testOverrideImplementingPluginPath().c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            ASSERT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
            _handle = nullptr;
        }
        _implementingPlugin.reset();
    }

    hipdnnHandle_t _handle = nullptr;
    std::unique_ptr<ScopedTestPluginLibrary> _implementingPlugin;
};

/// RFC §7.1: calling the override-execute overload on a graph that did not
/// `set_override_shape_enabled(true)` must reject with `INVALID_VALUE` and
/// must NOT invoke the backend.
TEST_F(IntegrationOverrideValidationFlagAbsent, ArrayFormRejectedWhenFlagAbsent)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};

    // Build a graph WITHOUT set_override_shape_enabled.
    auto graph = hipdnn_tests::override_test_utils::buildPointwiseReluGraph(
        "FlagAbsent_Array", dims, /*strides=*/{}, /*overrideShapeEnabled=*/false);
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    const std::vector<int64_t> uids = {1};
    const std::vector<std::vector<int64_t>> shapes = {dims};
    const std::vector<std::vector<int64_t>> strides
        = {hipdnn_data_sdk::utilities::generateStrides(dims)};

    resetLastCallRecord(*_implementingPlugin, "OverrideImplementing");
    auto result = graph->execute(_handle, variantPack, nullptr, uids, shapes, strides);
    EXPECT_EQ(result.code, ErrorCode::INVALID_VALUE)
        << "Override-execute on a graph that did not opt in must reject "
           "(RFC §7.1): "
        << result.err_msg;
    const auto* record = getLastCallRecord(*_implementingPlugin, "OverrideImplementing");
    ASSERT_NE(record, nullptr);
    EXPECT_EQ(record->whichEntry, TestPluginExecuteEntry::NONE);
}

TEST_F(IntegrationOverrideValidationFlagAbsent, MapFormRejectedWhenFlagAbsent)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};

    auto graph = hipdnn_tests::override_test_utils::buildPointwiseReluGraph(
        "FlagAbsent_Map", dims, /*strides=*/{}, /*overrideShapeEnabled=*/false);
    compileGraph(graph, _handle);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = nullptr;
    variantPack[2] = nullptr;

    std::unordered_map<int64_t, OverrideEntry> overrides;
    overrides[1] = OverrideEntry{dims, hipdnn_data_sdk::utilities::generateStrides(dims)};

    resetLastCallRecord(*_implementingPlugin, "OverrideImplementing");
    auto result = graph->execute(_handle, variantPack, nullptr, overrides);
    EXPECT_EQ(result.code, ErrorCode::INVALID_VALUE) << result.err_msg;
    const auto* record = getLastCallRecord(*_implementingPlugin, "OverrideImplementing");
    ASSERT_NE(record, nullptr);
    EXPECT_EQ(record->whichEntry, TestPluginExecuteEntry::NONE);
}

// ============================================================================
// Frontend pack/unpack round-trip of `is_override_shape_enabled`.
// ============================================================================

/// Build a graph with `set_override_shape_enabled(true)`, serialize,
/// deserialize, and assert the flag survived.
///
/// Uses `to_binary()` which auto-lowers via the backend descriptor, mirroring
/// the existing `IntegrationGraphLifting` round-trip pattern. Deserialization
/// uses no handle so restored graph finalization is not required.
TEST(IntegrationOverrideRoundTrip, OverrideShapeEnabledFlagSurvivesSerialization)
{
    SKIP_IF_NO_DEVICES();

    const std::array<const char*, 1> paths
        = {hipdnn_tests::plugin_constants::testGoodPluginPath().c_str()};
    ASSERT_EQ(
        hipdnnSetEnginePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);
    hipdnnHandle_t rawHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
    const ScopedHipdnnHandle handle(rawHandle, hipdnnDestroy);

    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = std::make_shared<Graph>();
    graph->set_name("RoundTrip_OverrideShapeEnabled")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT)
        .set_override_shape_enabled(true);

    EXPECT_TRUE(graph->is_override_shape_enabled())
        << "Setter must round-trip via the in-memory getter immediately.";

    auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1).set_dim(dims).set_stride({48, 16, 4, 1}).set_data_type(DataType::FLOAT);
    PointwiseAttributes attrs;
    attrs.set_mode(PointwiseMode::RELU_FWD);
    auto y = graph->pointwise(x, attrs);
    y->set_uid(2)
        .set_dim(dims)
        .set_stride({48, 16, 4, 1})
        .set_data_type(DataType::FLOAT)
        .set_output(true);

    auto result = graph->validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    // Lower to the backend operation graph so `to_binary()` exercises
    // `assembleGraphDescriptor()` — without this step the wire round-trip is
    // not actually performed.
    result = graph->build_operation_graph(handle.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    auto [data, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    auto restored = std::make_shared<Graph>();
    auto deserResult = restored->deserialize(nullptr, data);
    ASSERT_EQ(deserResult.code, ErrorCode::OK) << deserResult.err_msg;

    EXPECT_TRUE(restored->is_override_shape_enabled())
        << "is_override_shape_enabled must survive a serialize/deserialize round-trip.";
}

TEST(IntegrationOverrideRoundTrip, OverrideShapeEnabledFlagSurvivesJsonRoundTrip)
{
    SKIP_IF_NO_DEVICES();

    const std::array<const char*, 1> paths
        = {hipdnn_tests::plugin_constants::testGoodPluginPath().c_str()};
    ASSERT_EQ(
        hipdnnSetEnginePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);
    hipdnnHandle_t rawHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
    const ScopedHipdnnHandle handle(rawHandle, hipdnnDestroy);

    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = hipdnn_tests::override_test_utils::buildPointwiseReluGraph(
        "RoundTrip_OverrideShapeEnabledJson",
        dims,
        /*strides=*/{},
        /*overrideShapeEnabled=*/true);
    auto result = graph->validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph->build_operation_graph(handle.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    auto [json, serErr] = graph->to_json();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    auto restored = std::make_shared<Graph>();
    auto deserResult = restored->from_json(json);
    ASSERT_EQ(deserResult.code, ErrorCode::OK) << deserResult.err_msg;
    EXPECT_TRUE(restored->is_override_shape_enabled())
        << "is_override_shape_enabled must survive a JSON serialize/deserialize round-trip.";
}

/// End-to-end check that a graph with the default-false
/// `is_override_shape_enabled` value survives lowering through
/// `build_operation_graph()` plus a full serialize/deserialize round-trip
/// without flipping to true.
TEST(IntegrationOverrideRoundTrip, OverrideShapeEnabledDefaultFalseSurvivesBuildOperationGraph)
{
    SKIP_IF_NO_DEVICES();

    const std::array<const char*, 1> paths
        = {hipdnn_tests::plugin_constants::testGoodPluginPath().c_str()};
    ASSERT_EQ(
        hipdnnSetEnginePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);
    hipdnnHandle_t rawHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
    const ScopedHipdnnHandle handle(rawHandle, hipdnnDestroy);

    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = std::make_shared<Graph>();
    // Intentionally do NOT call set_override_shape_enabled; the default is false.
    graph->set_name("BuildOpGraph_DefaultFalse")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1).set_dim(dims).set_stride({48, 16, 4, 1}).set_data_type(DataType::FLOAT);
    PointwiseAttributes attrs;
    attrs.set_mode(PointwiseMode::RELU_FWD);
    auto y = graph->pointwise(x, attrs);
    y->set_uid(2)
        .set_dim(dims)
        .set_stride({48, 16, 4, 1})
        .set_data_type(DataType::FLOAT)
        .set_output(true);

    EXPECT_FALSE(graph->is_override_shape_enabled())
        << "Pre-validate: default (unset) must read as false.";

    auto result = graph->validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    EXPECT_FALSE(graph->is_override_shape_enabled())
        << "Post-validate: default-false must not flip to true during validation.";

    // Critical step the existing default-false round-trip test omits: the
    // backend lowering. `assembleGraphDescriptor()` is the path that
    // propagates the flag into the backend graph descriptor; a regression
    // there is invisible without this call.
    result = graph->build_operation_graph(handle.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    EXPECT_FALSE(graph->is_override_shape_enabled())
        << "Post-build_operation_graph: default-false must survive backend "
           "lowering.";

    auto [data, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    auto restored = std::make_shared<Graph>();
    auto deserResult = restored->deserialize(nullptr, data);
    ASSERT_EQ(deserResult.code, ErrorCode::OK) << deserResult.err_msg;

    EXPECT_FALSE(restored->is_override_shape_enabled())
        << "Default-false must survive build_operation_graph + "
           "serialize/deserialize end-to-end.";
}

/// Round-trip the default (unset) case: a graph that never called
/// `set_override_shape_enabled` must deserialize to `false` via the
/// in-memory getter (matches the wire default for legacy graphs).
TEST(IntegrationOverrideRoundTrip, OverrideShapeEnabledDefaultFalseSurvivesSerialization)
{
    SKIP_IF_NO_DEVICES();

    const std::array<const char*, 1> paths
        = {hipdnn_tests::plugin_constants::testGoodPluginPath().c_str()};
    ASSERT_EQ(
        hipdnnSetEnginePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);
    hipdnnHandle_t rawHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
    const ScopedHipdnnHandle handle(rawHandle, hipdnnDestroy);

    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graph = std::make_shared<Graph>();
    graph->set_name("RoundTrip_DefaultFalse")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1).set_dim(dims).set_stride({48, 16, 4, 1}).set_data_type(DataType::FLOAT);
    PointwiseAttributes attrs;
    attrs.set_mode(PointwiseMode::RELU_FWD);
    auto y = graph->pointwise(x, attrs);
    y->set_uid(2)
        .set_dim(dims)
        .set_stride({48, 16, 4, 1})
        .set_data_type(DataType::FLOAT)
        .set_output(true);

    EXPECT_FALSE(graph->is_override_shape_enabled())
        << "Default (unset) must read as false from the in-memory getter.";

    auto result = graph->validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    auto [data, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    auto restored = std::make_shared<Graph>();
    auto deserResult = restored->deserialize(nullptr, data);
    ASSERT_EQ(deserResult.code, ErrorCode::OK) << deserResult.err_msg;

    EXPECT_FALSE(restored->is_override_shape_enabled())
        << "Default-false must survive serialize/deserialize as false.";
}

#endif // HIPDNN_ENABLE_SDPA
