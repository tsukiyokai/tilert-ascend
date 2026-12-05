

#ifndef SPARSE_FLASH_ATTENTION_KERNEL_MLA_H
#define SPARSE_FLASH_ATTENTION_KERNEL_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_attention_common.h"
#include "sparse_flash_attention_service_cube_mla.h"
#include "sparse_flash_attention_service_vector_mla.h"

using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;


struct TempLoopInfo {
    uint32_t bn2IdxInCurCore = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t s2LoopTimes = 0U;
    uint64_t s2BasicSizeTail = 0U;
    uint64_t curActualSeqLen = 0ULL;
    uint64_t curActualSeqLenOri = 0ULL;
    uint64_t actS1Size = 1ULL;
    int32_t nextTokensPerBatch = 0;
    uint32_t tndCoreStartKVSplitPos;
    uint64_t mBasicSizeTail = 0U;
    uint32_t gS1Idx = 0U;
    bool curActSeqLenIsZero = false;
    bool tndIsS2SplitCore;
};

template <typename SFAT>
class SparseFlashAttentionMla {
public:

    using T = float;
    using Q_T = typename SFAT::queryType;
    using KV_T = typename SFAT::kvType;
    using OUT_T = typename SFAT::outputType;
    using Q_ROPE_T = Q_T;
    using K_ROPE_T = KV_T;
    using UPDATE_T = T;
    using MM1_OUT_T = T;
    using MM2_OUT_T = T;

    __aicore__ inline SparseFlashAttentionMla(){};
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* sparseIndices, __gm__ uint8_t* actualSeqLengthsQ,
                                __gm__ uint8_t* actualSeqLengths, __gm__ uint8_t* blockTable, __gm__ uint8_t* queryRope,
                                __gm__ uint8_t* keyRope, __gm__ uint8_t* attentionOut, __gm__ uint8_t* softmaxMax,
                                __gm__ uint8_t* softmaxSum, __gm__ uint8_t* workspace,
                                const SparseFlashAttentionTilingDataMla* __restrict tiling, __gm__ uint8_t* gmTiling,
                                TPipe* tPipe);

    __aicore__ inline void Process();
    __aicore__ inline void SetTreeMaskGm(uint64_t addr) { sfaKernelVectorService.treeMaskGmAddr_ = addr; }

private:
    static constexpr bool PAGE_ATTENTION = SFAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SFAT::templateMode;
    static constexpr bool FLASH_DECODE = SFAT::flashDecode;
    static constexpr SFA_LAYOUT LAYOUT_T = SFAT::layout;
    static constexpr SFA_LAYOUT KV_LAYOUT_T = SFAT::kvLayout;

    static constexpr uint32_t PRELOAD_NUM = 2;
    static constexpr uint32_t N_BUFFER_M_BASIC_SIZE = 256;
    static constexpr uint32_t SFA_PRELOAD_TASK_CACHE_SIZE = 3;

    static constexpr uint32_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint32_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint32_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint32_t SYNC_C2_V2_FLAG = 9;
    static constexpr uint32_t SYNC_C2_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_NUPDATE_C2_FLAG = 5;

    static constexpr uint64_t SYNC_MM2RES_BUF1_FLAG = 10;
    static constexpr uint64_t SYNC_MM2RES_BUF2_FLAG = 11;
    static constexpr uint64_t SYNC_FDOUTPUT_BUF_FLAG = 12;

    static constexpr uint32_t BLOCK_ELEMENT_NUM = SFAVectorService<SFAT>::BYTE_BLOCK / sizeof(T);

    static constexpr uint64_t kvHeadNum = 1ULL;
    static constexpr uint64_t headDim = 512ULL;
    static constexpr uint64_t headDimAlign = 512ULL;
    static constexpr uint64_t headDimRope = SFAT::hasRope ? 64ULL : 0ULL;
    static constexpr uint32_t msdIterNum = 2U;

    static constexpr uint32_t dbWorkspaceRatio = PRELOAD_NUM;

    const SparseFlashAttentionTilingDataMla* __restrict tilingData = nullptr;

    TPipe* pipe = nullptr;

    uint64_t mSizeVStart = 0ULL;
    int64_t threshold = 0;
    uint64_t topKBaseOffset = 0ULL;
    uint64_t s2BatchBaseOffset = 0;
    uint64_t tensorACoreOffset = 0ULL;
    uint64_t tensorBCoreOffset = 0ULL;
    uint64_t tensorARopeCoreOffset = 0ULL;
    uint64_t tensorBRopeCoreOffset = 0ULL;
    uint64_t tensorBOffset = 0ULL;
    uint64_t attenOutOffset = 0ULL;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    uint32_t usedCoreNum = 0U;

    __gm__ uint8_t* keyPtr = nullptr;
    __gm__ uint8_t* valuePtr = nullptr;

    ConstInfo sfaKernelConstInfo{};
    TempLoopInfo sfaKernelLoopInfo{};

    SFAMatmulService<SFAT> matmulService;
    SFAVectorService<SFAT> sfaKernelVectorService;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<Q_ROPE_T> qRopeGm;
    GlobalTensor<K_ROPE_T> kRopeGm;

    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;
    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<int32_t> topKGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;


    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;

    GlobalTensor<int32_t> mm2ResInt32Gm;
    GlobalTensor<UPDATE_T> vec2ResGm;

    GlobalTensor<T> accumOutGm;
    GlobalTensor<T> lseSumFdGm;
    GlobalTensor<T> lseMaxFdGm;

    GlobalTensor<T> lseSumFaGm;
    GlobalTensor<T> lseMaxFaGm;


    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengths);
    __aicore__ inline void InitOutputSingleCore();

    __aicore__ inline void ProcessBalance();
    __aicore__ inline void PreloadPipeline(uint32_t loop, uint64_t s2Start, uint64_t s2LoopIdx,
                                           RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE], uint32_t& curTopKIdx,
                                           uint64_t& curOffsetInSparseBlock, bool skipMergeKv = false,
                                           bool skipMm1 = false);

    __aicore__ inline void GetActualSeqLen(uint32_t bIdx, uint32_t s1Idx = 0);
    __aicore__ inline void GetSparseActualSeqLen(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
    __aicore__ inline void CalcSinnerTopKBegin(RunInfo& sfaKernelRunInfo, uint32_t& curTopKIdx,
                                               uint64_t& curOffsetInSparseBlock);
    __aicore__ inline void UpdateInnerLoopCond();
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
    __aicore__ inline void CalcParams(uint32_t loop, uint64_t s2Start, uint32_t s2LoopIdx, RunInfo& sfaKernelRunInfo);
    __aicore__ inline void GetAxisStartIdx(uint32_t bN2EndPrev, uint32_t gS1EndPrev, uint32_t s2EndPrev);
    __aicore__ inline uint64_t GetBalanceActualSeqLengths(GlobalTensor<int32_t>& actualSeqLengths, uint32_t bIdx);
    __aicore__ inline uint32_t GetActualSeqLenKV(uint32_t bIdx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx, uint32_t& bIdx, uint32_t& n2Idx);
    __aicore__ inline void UpdateInner(uint32_t& s2End, uint32_t& curS2End, uint32_t s1Idx, bool isEnd);
    __aicore__ inline void GetPreNextTokensLeftUp();

    __aicore__ inline void ComputeMm1(const RunInfo& sfaKernelRunInfo);

    __aicore__ inline void ComputeMm2(const RunInfo& sfaKernelRunInfo);
    __aicore__ inline void Bmm2DataCopyOut(uint64_t attenOutOffset, LocalTensor<OUT_T>& attenOutUb, uint32_t startRow,
                                           uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
};

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitTilingData()
{
    usedCoreNum = tilingData->singleCoreParams.usedCoreNum;
    sfaKernelConstInfo.splitKVNum = tilingData->splitKVParams.s2;
    sfaKernelConstInfo.mmResUbSize = tilingData->singleCoreTensorSize.mmResUbSize;
    sfaKernelConstInfo.bmm2ResUbSize = tilingData->singleCoreTensorSize.bmm2ResUbSize;
    sfaKernelConstInfo.vec1ResUbSize = sfaKernelConstInfo.mmResUbSize * msdIterNum;

    sfaKernelConstInfo.batchSize = tilingData->baseParams.batchSize;
    sfaKernelConstInfo.qHeadNum = sfaKernelConstInfo.gSize = tilingData->baseParams.nNumOfQInOneGroup;
    sfaKernelConstInfo.kvSeqSize = tilingData->baseParams.seqSize;
    sfaKernelConstInfo.qSeqSize = tilingData->baseParams.qSeqSize;
    sfaKernelConstInfo.maxBlockNumPerBatch = tilingData->baseParams.maxBlockNumPerBatch;
    sfaKernelConstInfo.kvCacheBlockSize = tilingData->baseParams.blockSize;
    sfaKernelConstInfo.outputLayout = static_cast<SFA_LAYOUT>(tilingData->baseParams.outputLayout);
    sfaKernelConstInfo.mBaseSize = tilingData->innerSplitParams.mBaseSize;
    sfaKernelConstInfo.s2BaseSize = tilingData->innerSplitParams.s2BaseSize;
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (sfaKernelConstInfo.mBaseSize <= 16U && sfaKernelConstInfo.s2BaseSize == 512U && headDim == 512ULL) {
            sfaKernelConstInfo.mmResUbSize = 16U * 512U;
            sfaKernelConstInfo.bmm2ResUbSize = 16U * 512U;
            sfaKernelConstInfo.vec1ResUbSize = sfaKernelConstInfo.mmResUbSize * msdIterNum;
        }
    }
    sfaKernelConstInfo.kvHeadNum = kvHeadNum;
    sfaKernelConstInfo.headDim = headDim;
    sfaKernelConstInfo.headDimRope = headDimRope;
    sfaKernelConstInfo.sparseBlockSize = tilingData->baseParams.sparseBlockSize;
    sfaKernelConstInfo.sparseBlockCount = tilingData->baseParams.sparseBlockCount;
    sfaKernelConstInfo.sparseMode = tilingData->baseParams.sparseMode;
    sfaKernelConstInfo.preTokens = tilingData->baseParams.preTokens;
    sfaKernelConstInfo.nextTokens = tilingData->baseParams.nextTokens;
    sfaKernelConstInfo.attentionMode = tilingData->baseParams.attentionMode;
    sfaKernelConstInfo.returnSoftmaxLse = tilingData->baseParams.returnSoftmaxLse;

    sfaKernelConstInfo.preLoadNum = PRELOAD_NUM;
    sfaKernelConstInfo.nBufferMBaseSize = N_BUFFER_M_BASIC_SIZE;
    sfaKernelConstInfo.syncV0C1 = SYNC_V0_C1_FLAG;
    sfaKernelConstInfo.syncC1V1 = SYNC_C1_V1_FLAG;
    sfaKernelConstInfo.syncV1C2 = SYNC_V1_C2_FLAG;
    sfaKernelConstInfo.syncC2V2 = SYNC_C2_V2_FLAG;
    sfaKernelConstInfo.syncC2V1 = SYNC_C2_V1_FLAG;
    sfaKernelConstInfo.syncV1NupdateC2 = SYNC_V1_NUPDATE_C2_FLAG;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        sfaKernelVectorService.InitBuffers(pipe);
    } else {
        matmulService.InitBuffers(pipe);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitActualSeqLen(__gm__ uint8_t* actualSeqLengthsQ,
                                                                       __gm__ uint8_t* actualSeqLengths)
{
    sfaKernelConstInfo.actualLenDimsQ = tilingData->baseParams.actualLenDimsQ;
    sfaKernelConstInfo.actualLenDimsKV = tilingData->baseParams.actualLenDimsKV;
    if (sfaKernelConstInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t*)actualSeqLengths, sfaKernelConstInfo.actualLenDimsKV);
    }
    if (sfaKernelConstInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t*)actualSeqLengthsQ, sfaKernelConstInfo.actualLenDimsQ);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if (sfaKernelConstInfo.outputLayout == SFA_LAYOUT::TND) {
        uint32_t tBase = bIdx == 0 ? 0 : actualSeqLengthsQGm.GetValue(bIdx - 1);
        uint32_t s1Count = sfaKernelLoopInfo.actS1Size;

        uint64_t attenOutOffset = (tBase + s1Idx) * kvHeadNum * sfaKernelConstInfo.gSize * headDim +
                                  n2Idx * sfaKernelConstInfo.gSize * headDim;
        matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], sfaKernelConstInfo.gSize * headDim, 0);
        if (sfaKernelConstInfo.returnSoftmaxLse) {
            uint64_t softmaxSumOffset =
                n2Idx * actualSeqLengthsQGm.GetValue(sfaKernelConstInfo.batchSize - 1) * sfaKernelConstInfo.gSize +
                (tBase + s1Idx) * sfaKernelConstInfo.gSize;
            uint64_t softmaxMaxOffset = softmaxSumOffset;
            matmul::InitOutput<T>(softmaxSumGm[softmaxSumOffset], sfaKernelConstInfo.gSize, 0);
            matmul::InitOutput<T>(softmaxMaxGm[softmaxMaxOffset], sfaKernelConstInfo.gSize, 0);
        }
    } else if (sfaKernelConstInfo.outputLayout == SFA_LAYOUT::BSND) {
        uint64_t attenOutOffset = bIdx * sfaKernelConstInfo.qSeqSize * kvHeadNum * sfaKernelConstInfo.gSize * headDim +
                                  s1Idx * kvHeadNum * sfaKernelConstInfo.gSize * headDim +
                                  n2Idx * sfaKernelConstInfo.gSize * headDim;
        matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], sfaKernelConstInfo.gSize * headDim, 0);
        if (sfaKernelConstInfo.returnSoftmaxLse) {
            uint64_t softmaxSumOffset = bIdx * kvHeadNum * sfaKernelConstInfo.qSeqSize * sfaKernelConstInfo.gSize +
                                        n2Idx * sfaKernelConstInfo.qSeqSize * sfaKernelConstInfo.gSize +
                                        s1Idx * sfaKernelConstInfo.gSize;
            uint64_t softmaxMaxOffset = softmaxSumOffset;
            matmul::InitOutput<T>(softmaxSumGm[softmaxSumOffset], sfaKernelConstInfo.gSize, 0);
            matmul::InitOutput<T>(softmaxMaxGm[softmaxMaxOffset], sfaKernelConstInfo.gSize, 0);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitOutputSingleCore()
{
    uint32_t coreNum = GetBlockNum();
    if (coreNum != 0) {
        uint64_t totalOutputSize = sfaKernelConstInfo.batchSize * sfaKernelConstInfo.qHeadNum *
                                   sfaKernelConstInfo.qSeqSize * sfaKernelConstInfo.headDim;
        uint64_t singleCoreSize = (totalOutputSize + (2 * coreNum) - 1) / (2 * coreNum);
        uint64_t tailSize = totalOutputSize - tmpBlockIdx * singleCoreSize;
        uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (tmpBlockIdx * singleCoreSize < totalOutputSize && singleInitOutputSize > 0) {
            matmul::InitOutput<OUT_T>(attentionOutGm[tmpBlockIdx * singleCoreSize], singleInitOutputSize, 0);
        }
        if (sfaKernelConstInfo.returnSoftmaxLse) {
            uint64_t totalReturnSoftmaxSize = sfaKernelConstInfo.batchSize * sfaKernelConstInfo.kvHeadNum *
                                              sfaKernelConstInfo.qSeqSize * sfaKernelConstInfo.gSize;
            uint64_t singleCoreReturnSoftmaxSize = (totalReturnSoftmaxSize + (2 * coreNum) - 1) / (2 * coreNum);
            uint64_t tailReturnSoftmaxSize = totalReturnSoftmaxSize - tmpBlockIdx * singleCoreReturnSoftmaxSize;
            uint64_t singleInitReturnSoftmaxSize = tailReturnSoftmaxSize < singleCoreReturnSoftmaxSize ?
                                                       tailReturnSoftmaxSize :
                                                       singleCoreReturnSoftmaxSize;
            if (tmpBlockIdx * singleCoreReturnSoftmaxSize < totalReturnSoftmaxSize && singleInitReturnSoftmaxSize > 0) {
                matmul::InitOutput<T>(softmaxSumGm[tmpBlockIdx * singleCoreReturnSoftmaxSize],
                                      singleInitReturnSoftmaxSize, 0);
                matmul::InitOutput<T>(softmaxMaxGm[tmpBlockIdx * singleCoreReturnSoftmaxSize],
                                      singleInitReturnSoftmaxSize, 0);
            }
        }
        SyncAll();
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetActualSeqLen(uint32_t bIdx, uint32_t s1Idx)
{
    sfaKernelLoopInfo.curActualSeqLenOri = GetActualSeqLenKV(bIdx);
    sfaKernelLoopInfo.actS1Size = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx);
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetSparseActualSeqLen(uint32_t bIdx, uint32_t s1Idx,
                                                                            uint32_t n2Idx)
{
    if (sfaKernelLoopInfo.nextTokensPerBatch < 0 && s1Idx < (-sfaKernelLoopInfo.nextTokensPerBatch)) {
        sfaKernelLoopInfo.curActualSeqLen = 0;
        return;
    }
    int64_t threshold = sfaKernelLoopInfo.curActualSeqLenOri;
    if (sfaKernelConstInfo.sparseMode == 3) {
        threshold = static_cast<int64_t>(sfaKernelLoopInfo.nextTokensPerBatch) + s1Idx + 1;
    }
    sfaKernelLoopInfo.curActualSeqLen =
        (sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize > threshold) ?
            threshold :
            (sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize);
}

template <typename SFAT>
__aicore__ inline uint32_t SparseFlashAttentionMla<SFAT>::GetActualSeqLenKV(uint32_t bIdx)
{
    if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
        if (bIdx > 0) {
            return actualSeqLengthsKVGm.GetValue(bIdx) - actualSeqLengthsKVGm.GetValue(bIdx - 1);
        } else if (bIdx == 0) {
            return actualSeqLengthsKVGm.GetValue(0);
        } else {
            return 0;
        }
    } else {
        if (sfaKernelConstInfo.actualLenDimsKV == 0) {
            return sfaKernelConstInfo.kvSeqSize;
        } else if (sfaKernelConstInfo.actualLenDimsKV == 1) {
            return actualSeqLengthsKVGm.GetValue(0);
        } else {
            return actualSeqLengthsKVGm.GetValue(bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if ASCEND_IS_AIV {
        InitAllZeroOutput(bIdx, s1Idx, n2Idx);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetPreNextTokensLeftUp()
{
    if (sfaKernelConstInfo.sparseMode == 3) {
        sfaKernelLoopInfo.nextTokensPerBatch = static_cast<int32_t>(sfaKernelLoopInfo.curActualSeqLenOri) -
                                               static_cast<int32_t>(sfaKernelLoopInfo.actS1Size);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::UpdateInnerLoopCond()
{
    if ((sfaKernelLoopInfo.curActualSeqLen == 0) || (sfaKernelLoopInfo.actS1Size == 0)) {
        sfaKernelLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    sfaKernelLoopInfo.curActSeqLenIsZero = false;
    sfaKernelLoopInfo.mBasicSizeTail =
        (sfaKernelLoopInfo.actS1Size * sfaKernelConstInfo.gSize) % sfaKernelConstInfo.mBaseSize;
    sfaKernelLoopInfo.mBasicSizeTail =
        (sfaKernelLoopInfo.mBasicSizeTail == 0) ? sfaKernelConstInfo.mBaseSize : sfaKernelLoopInfo.mBasicSizeTail;
    sfaKernelLoopInfo.s2LoopTimes = 0;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::UpdateInner(uint32_t& s2End, uint32_t& curS2End, uint32_t s1Idx,
                                                                  bool isEnd)
{
    uint32_t s1BaseSize = 1;
    int64_t s1Offset = s1BaseSize * s1Idx;
    int64_t s2LastToken =
        Min(s1Offset + sfaKernelLoopInfo.nextTokensPerBatch + s1BaseSize, sfaKernelLoopInfo.curActualSeqLenOri);
    s2LastToken = Min(sfaKernelConstInfo.sparseBlockSize * sfaKernelConstInfo.sparseBlockCount, s2LastToken);
    curS2End = (s2LastToken + sfaKernelConstInfo.s2BaseSize - 1) / sfaKernelConstInfo.s2BaseSize;
    sfaKernelLoopInfo.s2LoopTimes = isEnd ? sfaKernelConstInfo.s2End + 1 : curS2End;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::Init(
    __gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value, __gm__ uint8_t* sparseIndices,
    __gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengths, __gm__ uint8_t* blockTable,
    __gm__ uint8_t* queryRope, __gm__ uint8_t* keyRope, __gm__ uint8_t* attentionOut, __gm__ uint8_t* softmaxMax,
    __gm__ uint8_t* softmaxSum, __gm__ uint8_t* workspace, const SparseFlashAttentionTilingDataMla* __restrict tiling,
    __gm__ uint8_t* gmTiling, TPipe* tPipe)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx();
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx();
        aiCoreIdx = tmpBlockIdx;
    }


    tilingData = tiling;

    InitTilingData();
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengths);


    InitCalcParamsEach();
    pipe = tPipe;
    keyPtr = key;
    valuePtr = value;


    queryGm.SetGlobalBuffer((__gm__ Q_T*)query);
    keyGm.SetGlobalBuffer((__gm__ KV_T*)keyPtr);
    valueGm.SetGlobalBuffer((__gm__ KV_T*)valuePtr);
    if constexpr (SFAT::hasRope) {
        qRopeGm.SetGlobalBuffer((__gm__ Q_ROPE_T*)queryRope);
        kRopeGm.SetGlobalBuffer((__gm__ K_ROPE_T*)keyRope);
    }

    attentionOutGm.SetGlobalBuffer((__gm__ OUT_T*)attentionOut);
    softmaxMaxGm.SetGlobalBuffer((__gm__ T*)softmaxMax);
    softmaxSumGm.SetGlobalBuffer((__gm__ T*)softmaxSum);
    if ASCEND_IS_AIV {
        if (sfaKernelConstInfo.needInit && LAYOUT_T != SFA_LAYOUT::TND) {
            InitOutputSingleCore();
        }
    }

    if constexpr (PAGE_ATTENTION) {
        blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
    }
    topKGm.SetGlobalBuffer((__gm__ int32_t*)sparseIndices);


    uint64_t offset = 0;
    mm1ResGm.SetGlobalBuffer(
        (__gm__ MM1_OUT_T*)(workspace + offset +
                            aiCoreIdx * dbWorkspaceRatio * sfaKernelConstInfo.mmResUbSize * sizeof(MM1_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * sfaKernelConstInfo.mmResUbSize * sizeof(MM1_OUT_T);

    vec1ResGm.SetGlobalBuffer(
        (__gm__ KV_T*)(workspace + offset +
                       aiCoreIdx * dbWorkspaceRatio * sfaKernelConstInfo.mmResUbSize * sizeof(KV_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * sfaKernelConstInfo.mmResUbSize * sizeof(KV_T);

    mm2ResGm.SetGlobalBuffer(
        (__gm__ MM2_OUT_T*)(workspace + offset +
                            aiCoreIdx * dbWorkspaceRatio * sfaKernelConstInfo.bmm2ResUbSize * sizeof(MM2_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * sfaKernelConstInfo.bmm2ResUbSize * sizeof(MM2_OUT_T);
    mm2ResInt32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mm2ResGm.GetPhyAddr(0)));

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {

        kvMergeGm_.SetGlobalBuffer((__gm__ KV_T*)(workspace + offset + aiCoreIdx * 512 * 576 * 4 * sizeof(KV_T)));
        offset += GetBlockNum() * 512 * 576 * 4 * sizeof(KV_T);

        kvValidSizeGm_.SetGlobalBuffer(
            (__gm__ int32_t*)(workspace + offset + (aiCoreIdx * 2) * 128 * 4 * sizeof(int32_t)));
    }

    if constexpr (FLASH_DECODE) {
        accumOutGm.SetGlobalBuffer((__gm__ float*)(workspace + offset));
        offset = offset + tilingData->splitKVParams.accumOutSize * sizeof(float);
        lseSumFdGm.SetGlobalBuffer((__gm__ float*)(workspace + offset));
        lseMaxFdGm.SetGlobalBuffer((__gm__ float*)(workspace + offset) + tilingData->splitKVParams.logSumExpSize / 2);
        offset = offset + tilingData->splitKVParams.logSumExpSize * sizeof(float);
    }

    if ASCEND_IS_AIV {
        sfaKernelVectorService.InitParams(sfaKernelConstInfo, tilingData);
        sfaKernelVectorService.InitMm2ResInt32GmGlobalTensor(mm2ResInt32Gm);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            sfaKernelVectorService.InitVec0GlobalTensor(kvValidSizeGm_, kvMergeGm_, kRopeGm, keyGm, blockTableGm);
        }
        sfaKernelVectorService.InitVec1GlobalTensor(mm1ResGm, vec1ResGm, actualSeqLengthsQGm, actualSeqLengthsKVGm,
                                                    lseMaxFdGm, lseSumFdGm, topKGm, softmaxMaxGm, softmaxSumGm);
        sfaKernelVectorService.InitVec2GlobalTensor(accumOutGm, vec2ResGm, mm2ResGm, attentionOutGm);
    }

    if ASCEND_IS_AIC {
        matmulService.InitParams(sfaKernelConstInfo);
        matmulService.InitMm1GlobalTensor(queryGm, qRopeGm, keyGm, kRopeGm, mm1ResGm);
        matmulService.InitMm2GlobalTensor(vec1ResGm, valueGm, mm2ResGm, attentionOutGm);
        matmulService.InitPageAttentionInfo(kvMergeGm_, blockTableGm, topKGm, sfaKernelConstInfo.kvCacheBlockSize,
                                            sfaKernelConstInfo.maxBlockNumPerBatch);
    }

    if (pipe != nullptr) {
        InitBuffers();
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::InitCalcParamsEach()
{

    uint32_t actBatchS2 = 1;
    uint32_t totalBaseNum = 0;
    uint32_t s1GBaseSize = sfaKernelConstInfo.gSize;
    uint32_t coreNum = GetBlockNum();
    uint32_t currCoreIdx = aiCoreIdx;
    uint32_t actBatchS1 = 1;
    for (uint32_t bIdx = 0; bIdx < sfaKernelConstInfo.batchSize; bIdx++) {
        uint32_t actBatchS1 = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx);
        if (actBatchS1 < sfaKernelConstInfo.qSeqSize) {
            sfaKernelConstInfo.needInit = true;
        }
        totalBaseNum += actBatchS1 * actBatchS2;
    }
    bool keepAllCores = false;
    if constexpr (TEMPLATE_MODE == V_TEMPLATE && SFAT::hasRope) {
        keepAllCores = (sfaKernelConstInfo.batchSize == 1U && sfaKernelConstInfo.kvHeadNum == 1U &&
                        sfaKernelConstInfo.mBaseSize == sfaKernelConstInfo.gSize && coreNum == 24U &&
                        totalBaseNum >= 1U && totalBaseNum <= 18U &&
                        GetActualSeqLenKV(0) >= sfaKernelConstInfo.s2BaseSize * 4U);
    }
    uint32_t avgBaseNum = 1;
    if (totalBaseNum > coreNum) {
        avgBaseNum = (totalBaseNum + coreNum - 1) / coreNum;
    } else if (!keepAllCores) {
        usedCoreNum = totalBaseNum;
    }
    if (aiCoreIdx >= usedCoreNum) {
        return;
    }

    uint32_t accumBaseNum = 0;
    uint32_t targetBaseNum = 0;
    uint32_t lastValidBIdx = 0;
    uint32_t lastValidactBatchS1 = 0;
    bool setStart = false;
    targetBaseNum = (currCoreIdx + 1) * avgBaseNum;
    uint32_t targetStartBaseNum = targetBaseNum - avgBaseNum;
    for (uint32_t bN2Idx = 0; bN2Idx < sfaKernelConstInfo.batchSize * sfaKernelConstInfo.kvHeadNum; bN2Idx++) {
        uint32_t bIdx = bN2Idx / sfaKernelConstInfo.kvHeadNum;
        actBatchS1 = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx);
        for (uint32_t s1GIdx = 0; s1GIdx < actBatchS1; s1GIdx++) {
            accumBaseNum += 1;
            if (!setStart && accumBaseNum >= targetStartBaseNum) {
                sfaKernelConstInfo.bN2Start = bN2Idx;
                sfaKernelConstInfo.gS1Start = s1GIdx;
                setStart = true;
            }
            if (accumBaseNum >= targetBaseNum) {

                sfaKernelConstInfo.bN2End = bN2Idx;
                sfaKernelConstInfo.gS1End = s1GIdx;
                sfaKernelConstInfo.s2End = 0;
                sfaKernelConstInfo.coreStartKVSplitPos = 0;
                if (aiCoreIdx != 0) {
                    GetAxisStartIdx(sfaKernelConstInfo.bN2Start, sfaKernelConstInfo.gS1Start, 0);
                }
                return;
            }
        }
        if ((actBatchS1 > 0) && (actBatchS2 > 0)) {
            lastValidBIdx = bIdx;
            lastValidactBatchS1 = actBatchS1;
        }
    }
    if (!setStart) {
        sfaKernelConstInfo.bN2Start = lastValidBIdx;
        sfaKernelConstInfo.gS1Start = lastValidactBatchS1 - 1;
    }
    if (accumBaseNum < targetBaseNum) {

        sfaKernelConstInfo.coreStartKVSplitPos = 0;
        sfaKernelConstInfo.bN2End = lastValidBIdx;
        sfaKernelConstInfo.gS1End = lastValidactBatchS1 - 1;
        sfaKernelConstInfo.s2End = 0;
        if (aiCoreIdx != 0) {
            GetAxisStartIdx(sfaKernelConstInfo.bN2Start, sfaKernelConstInfo.gS1Start, 0);
        }
        return;
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::Bmm2DataCopyOut(uint64_t attenOutOffset,
                                                                      LocalTensor<OUT_T>& attenOutUb, uint32_t startRow,
                                                                      uint32_t dealRowCount, uint32_t columnCount,
                                                                      uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (SFAVectorService<SFAT>::BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[attenOutOffset + (mSizeVStart + startRow) * actualColumnCount], attenOutUb,
                dataCopyParams);
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::CalcParams(uint32_t loop, uint64_t s2Start, uint32_t s2LoopIdx,
                                                                 RunInfo& sfaKernelRunInfo)
{
    sfaKernelRunInfo.bIdx = sfaKernelLoopInfo.bIdx;
    sfaKernelRunInfo.gS1Idx = sfaKernelLoopInfo.gS1Idx;
    sfaKernelRunInfo.loop = loop;
    sfaKernelRunInfo.s2Idx = s2LoopIdx;
    sfaKernelRunInfo.curSInnerLoopTimes = sfaKernelLoopInfo.s2LoopTimes;

    sfaKernelRunInfo.tndIsS2SplitCore = sfaKernelLoopInfo.tndIsS2SplitCore;
    sfaKernelRunInfo.tndCoreStartKVSplitPos = sfaKernelLoopInfo.tndCoreStartKVSplitPos;
    sfaKernelRunInfo.isBmm2Output = false;

    sfaKernelRunInfo.actS1Size = sfaKernelLoopInfo.actS1Size;

    sfaKernelRunInfo.actMBaseSize = sfaKernelConstInfo.mBaseSize;
    uint32_t remainedGS1Size = sfaKernelLoopInfo.actS1Size * sfaKernelConstInfo.gSize - sfaKernelLoopInfo.gS1Idx;
    if (remainedGS1Size <= sfaKernelConstInfo.mBaseSize && remainedGS1Size > 0) {
        sfaKernelRunInfo.actMBaseSize = sfaKernelLoopInfo.mBasicSizeTail;
    }

    sfaKernelRunInfo.isValid = s2LoopIdx < sfaKernelLoopInfo.s2LoopTimes;

    if ASCEND_IS_AIV {
        sfaKernelRunInfo.mSize = sfaKernelRunInfo.actMBaseSize;
        sfaKernelRunInfo.mSizeV = (sfaKernelRunInfo.mSize <= 16) ? sfaKernelRunInfo.mSize :
                                                                   (((sfaKernelRunInfo.mSize + 15) / 16 + 1) / 2 * 16);
        sfaKernelRunInfo.mSizeVStart = 0;
        if (tmpBlockIdx % 2 == 1) {
            sfaKernelRunInfo.mSizeVStart = sfaKernelRunInfo.mSizeV;
            sfaKernelRunInfo.mSizeV = sfaKernelRunInfo.mSize - sfaKernelRunInfo.mSizeV;
        }
    }

    sfaKernelRunInfo.isChangeBatch = false;

    sfaKernelRunInfo.isFirstSInnerLoop = s2LoopIdx == s2Start;
    if (sfaKernelRunInfo.isFirstSInnerLoop) {
        sfaKernelLoopInfo.bn2IdxInCurCore++;
    }
    sfaKernelRunInfo.isLastS2Loop = s2LoopIdx == sfaKernelLoopInfo.s2LoopTimes - 1;
    sfaKernelRunInfo.bn2IdxInCurCore = sfaKernelLoopInfo.bn2IdxInCurCore - 1;
    uint64_t actualSeqQPrefixSum;
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        actualSeqQPrefixSum =
            (sfaKernelRunInfo.bIdx <= 0) ? 0 : actualSeqLengthsQGm.GetValue(sfaKernelRunInfo.bIdx - 1);
    } else {
        actualSeqQPrefixSum = (sfaKernelRunInfo.bIdx <= 0) ? 0 : sfaKernelRunInfo.bIdx * sfaKernelConstInfo.qSeqSize;
    }
    sfaKernelRunInfo.tndBIdxOffsetForQ = actualSeqQPrefixSum * sfaKernelConstInfo.qHeadNum * headDim;

    uint64_t actualSeqKVPrefixSum;
    if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
        actualSeqKVPrefixSum =
            (sfaKernelRunInfo.bIdx <= 0) ? 0 : actualSeqLengthsKVGm.GetValue(sfaKernelRunInfo.bIdx - 1);
    } else {
        actualSeqKVPrefixSum = (sfaKernelRunInfo.bIdx <= 0) ? 0 : sfaKernelRunInfo.bIdx * sfaKernelConstInfo.kvSeqSize;
    }
    sfaKernelRunInfo.tndBIdxOffsetForKV = actualSeqKVPrefixSum * sfaKernelConstInfo.kvHeadNum * headDim;

    if (sfaKernelRunInfo.isFirstSInnerLoop) {
        uint64_t tndBIdxRopeOffsetForQ = actualSeqQPrefixSum * sfaKernelConstInfo.qHeadNum * headDimRope;
        tensorACoreOffset = sfaKernelRunInfo.tndBIdxOffsetForQ + sfaKernelRunInfo.gS1Idx * headDim;
        tensorARopeCoreOffset = tndBIdxRopeOffsetForQ + sfaKernelRunInfo.gS1Idx * headDimRope;

        uint64_t tndBIdxRopeOffsetForK = actualSeqKVPrefixSum * sfaKernelConstInfo.kvHeadNum * headDimRope;
        tensorBCoreOffset = sfaKernelRunInfo.tndBIdxOffsetForKV + sfaKernelRunInfo.n2Idx * headDim;
        tensorBRopeCoreOffset = tndBIdxRopeOffsetForK + sfaKernelRunInfo.n2Idx * headDimRope;
        if (sfaKernelConstInfo.sparseMode == 3) {
            threshold = static_cast<int64_t>(sfaKernelLoopInfo.nextTokensPerBatch) +
                        sfaKernelRunInfo.gS1Idx / sfaKernelConstInfo.gSize + 1;
        } else {
            threshold = sfaKernelLoopInfo.curActualSeqLenOri;
        }
#ifdef K11089_L78_SFA_TOPK
        const uint32_t topkRowStride = (sfaKernelConstInfo.sparseBlockCount < 2048U) ? 2048U : sfaKernelConstInfo.sparseBlockCount;
#else
        const uint32_t topkRowStride = sfaKernelConstInfo.sparseBlockCount;
#endif
        if constexpr (LAYOUT_T == SFA_LAYOUT::BSND) {
            topKBaseOffset = sfaKernelRunInfo.bIdx * sfaKernelConstInfo.qSeqSize * sfaKernelConstInfo.kvHeadNum *
                                 topkRowStride +
                             sfaKernelRunInfo.gS1Idx / sfaKernelConstInfo.gSize * sfaKernelConstInfo.kvHeadNum *
                                 topkRowStride +
                             sfaKernelRunInfo.n2Idx * topkRowStride;
        } else if (LAYOUT_T == SFA_LAYOUT::TND) {
            topKBaseOffset = sfaKernelRunInfo.tndBIdxOffsetForQ / sfaKernelConstInfo.gSize /
                                 sfaKernelConstInfo.headDim * sfaKernelConstInfo.kvHeadNum *
                                 topkRowStride +
                             sfaKernelRunInfo.n2Idx * topkRowStride +
                             sfaKernelRunInfo.gS1Idx / sfaKernelConstInfo.gSize * sfaKernelConstInfo.kvHeadNum *
                                 topkRowStride;
        } else {
            topKBaseOffset =
                sfaKernelRunInfo.bIdx * sfaKernelConstInfo.kvHeadNum * sfaKernelConstInfo.qSeqSize *
                    topkRowStride +
                sfaKernelRunInfo.n2Idx * sfaKernelConstInfo.qSeqSize * topkRowStride +
                sfaKernelRunInfo.gS1Idx / sfaKernelConstInfo.gSize * topkRowStride;
        }
    }
    sfaKernelRunInfo.threshold = threshold;
    sfaKernelRunInfo.topKBaseOffset = topKBaseOffset;
    sfaKernelRunInfo.tensorAOffset = tensorACoreOffset;
    sfaKernelRunInfo.tensorARopeOffset = tensorARopeCoreOffset;
    sfaKernelRunInfo.attenOutOffset = tensorACoreOffset;
    sfaKernelRunInfo.tensorBOffset = tensorBCoreOffset;
    sfaKernelRunInfo.tensorBRopeOffset = tensorBRopeCoreOffset;

    uint64_t sInnerOffsetDataSize = sfaKernelRunInfo.s2Idx * sfaKernelConstInfo.s2BaseSize;
    sfaKernelRunInfo.s2BatchOffset = s2BatchBaseOffset + sInnerOffsetDataSize;

    sfaKernelRunInfo.curActualSeqLenOri = sfaKernelLoopInfo.curActualSeqLenOri;

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (sfaKernelLoopInfo.curActualSeqLen > sInnerOffsetDataSize) {
            sfaKernelRunInfo.actualSingleProcessSInnerSize = sfaKernelLoopInfo.curActualSeqLen - sInnerOffsetDataSize;
            sfaKernelRunInfo.actualSingleProcessSInnerSize =
                sfaKernelRunInfo.actualSingleProcessSInnerSize > sfaKernelConstInfo.s2BaseSize ?
                    sfaKernelConstInfo.s2BaseSize :
                    sfaKernelRunInfo.actualSingleProcessSInnerSize;
        } else {
            sfaKernelRunInfo.actualSingleProcessSInnerSize = 0;
        }
        sfaKernelRunInfo.actualSingleProcessSInnerSizeAlign = SFAAlign(
            (uint32_t)sfaKernelRunInfo.actualSingleProcessSInnerSize, (uint32_t)SFAVectorService<SFAT>::BYTE_BLOCK);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::ComputeMm1(const RunInfo& sfaKernelRunInfo)
{
    uint32_t nBufferLoopTimes =
        (sfaKernelRunInfo.actMBaseSize + sfaKernelConstInfo.nBufferMBaseSize - 1) / sfaKernelConstInfo.nBufferMBaseSize;
    uint32_t nBufferTail = sfaKernelRunInfo.actMBaseSize - (nBufferLoopTimes - 1) * sfaKernelConstInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo sfaKernelSplitInfo;
        sfaKernelSplitInfo.nBufferStartM = i * sfaKernelConstInfo.nBufferMBaseSize;
        sfaKernelSplitInfo.nBufferDealM =
            (i + 1 != nBufferLoopTimes) ? sfaKernelConstInfo.nBufferMBaseSize : nBufferTail;
        if constexpr (SFAT::hasRope) {
            matmulService.ComputeMm1(sfaKernelRunInfo, sfaKernelSplitInfo);
        } else {
            matmulService.ComputeMm1NoRope(sfaKernelRunInfo, sfaKernelSplitInfo);
        }
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC1V1);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::ComputeMm2(const RunInfo& sfaKernelRunInfo)
{
    uint32_t nBufferLoopTimes =
        (sfaKernelRunInfo.actMBaseSize + sfaKernelConstInfo.nBufferMBaseSize - 1) / sfaKernelConstInfo.nBufferMBaseSize;
    uint32_t nBufferTail = sfaKernelRunInfo.actMBaseSize - (nBufferLoopTimes - 1) * sfaKernelConstInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo sfaKernelSplitInfo;
        sfaKernelSplitInfo.nBufferStartM = i * sfaKernelConstInfo.nBufferMBaseSize;
        sfaKernelSplitInfo.nBufferDealM =
            (i + 1 != nBufferLoopTimes) ? sfaKernelConstInfo.nBufferMBaseSize : nBufferTail;
#ifndef K112516_SFA_V2
        CrossCoreWaitFlag(sfaKernelConstInfo.syncV1C2);
#endif
        matmulService.ComputeMm2(sfaKernelRunInfo, sfaKernelSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC2V2);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC2V1);
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::Process()
{
    if (aiCoreIdx < usedCoreNum) {
        if ASCEND_IS_AIV {
            sfaKernelVectorService.AllocEventID();
            sfaKernelVectorService.InitSoftmaxDefaultBuffer();
        } else {
            matmulService.AllocEventID();
        }
        ProcessBalance();

        if ASCEND_IS_AIV {
            sfaKernelVectorService.FreeEventID();
        } else {
            matmulService.FreeEventID();
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetBN2Idx(uint32_t bN2Idx, uint32_t& bIdx, uint32_t& n2Idx)
{
    bIdx = bN2Idx / kvHeadNum;
    n2Idx = bN2Idx % kvHeadNum;
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::ProcessBalance()
{
    RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE];
    uint32_t gloop = 0;
    int gS1LoopEnd;
    bool globalLoopStart = true;
    GetBN2Idx(0, sfaKernelLoopInfo.bIdx, sfaKernelLoopInfo.n2Idx);
    GetActualSeqLen(0);
    GetPreNextTokensLeftUp();
    uint32_t M = sfaKernelLoopInfo.actS1Size;
    bool useHelperOffload = false;
#if defined(DRAFT_SFA_TOPK) && (DRAFT_SFA_TOPK == 1024)
    bool useHelperOffload1024 = false;
#else
    constexpr bool useHelperOffload1024 = false;
#endif
    if constexpr (TEMPLATE_MODE == V_TEMPLATE && SFAT::hasRope) {
        bool isSimple = (sfaKernelConstInfo.batchSize == 1U && sfaKernelConstInfo.kvHeadNum == 1U &&
                         sfaKernelConstInfo.mBaseSize == sfaKernelConstInfo.gSize && sfaKernelConstInfo.s2Start == 0U &&
                         sfaKernelConstInfo.headDimRope > 0U);
        useHelperOffload = isSimple && (usedCoreNum == 24U && (M <= 18U || (M >= 25U && M <= 32U)) && M > 0U &&
                                        sfaKernelLoopInfo.curActualSeqLenOri >= sfaKernelConstInfo.s2BaseSize * 4U &&
                                        sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize >= sfaKernelConstInfo.s2BaseSize * 4U);
#if defined(DRAFT_SFA_TOPK) && (DRAFT_SFA_TOPK == 1024)
        useHelperOffload1024 = (!useHelperOffload) && isSimple &&
                               (usedCoreNum == 24U && M > 0U && M <= 12U &&
                                sfaKernelLoopInfo.curActualSeqLenOri >= sfaKernelConstInfo.s2BaseSize * 2U &&
                                sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize == sfaKernelConstInfo.s2BaseSize * 2U);
#endif
    }
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC2V1);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
        }
    }
    uint32_t helperStartCore = (M >= 25U) ? 16U : M;
    uint32_t skipMask = 0U;
    uint32_t syncMask = 0U;
    if (useHelperOffload || useHelperOffload1024) {
        if (aiCoreIdx >= helperStartCore) {
            uint32_t numSlots = 0U;
            uint32_t nOffload = (M <= 8U) ? 3U : ((M <= 14U) ? 2U : 1U);
            uint32_t firstS2 = 4U - nOffload;
            uint32_t totalTasks = nOffload * M;
            uint32_t H = 24U - M;
            if (useHelperOffload1024) {
                numSlots = (aiCoreIdx < 2U * M) ? 1U : 0U;
            } else if (M >= 25U) {
                numSlots = 6U;
#ifdef K112516_SFA_V2
            } else if (M == 16U) {
                numSlots = 4U;
#elif defined(K11070_SFA_M16_COOP) && (K11070_SFA_M16_COOP == 24 || K11070_SFA_M16_COOP == 32)
            } else if (M == 16U) {
                numSlots = (K11070_SFA_M16_COOP == 32) ? 4U : 3U;
#endif
            } else {
                uint32_t k = aiCoreIdx - M;
                numSlots = (k + 2U * H < totalTasks) ? 3U : ((k + H < totalTasks) ? 2U : ((k < totalTasks) ? 1U : 0U));
            }
            for (uint32_t slot = 0U; slot < numSlots; slot++) {
                if (!useHelperOffload1024 && M >= 25U && slot == 4U) {
                    if ASCEND_IS_AIV {
                        for (uint32_t w = 0U; w < 4U; w++) {
                            CrossCoreWaitFlag(sfaKernelConstInfo.syncC1V1);
                        }
                        AscendC::SyncAll<true>();
                    }
                }
#ifdef K112516_SFA_V2
                if (!useHelperOffload1024 && M == 16U && slot == 2U) {
                    if ASCEND_IS_AIV {
                        for (uint32_t w = 0U; w < 2U; w++) {
                            CrossCoreWaitFlag(sfaKernelConstInfo.syncC1V1);
                        }
                        AscendC::SyncAll<true>();
                    }
                }
#endif
                uint32_t c, qIdx, s2Idx, dstCore, hLoop, kvSlot;
                uint32_t mm1Slot = 0U;
                if (useHelperOffload1024) {
                    c = aiCoreIdx - M;
                    s2Idx = 1U;
                    qIdx = c;
                    dstCore = c;
                    hLoop = 1U;
                    kvSlot = 4U * c + 1U;
                    mm1Slot = 32U + c;
                } else if (M >= 25U) {
                    uint32_t k = aiCoreIdx - 16U;
                    uint32_t isUpper = (slot < 4U) ? (slot >> 1U) : (slot - 4U);
                    s2Idx = (slot < 4U) ? (slot & 1U) : 3U;
                    c = 2U * k + isUpper;
                    qIdx = 2U * c + 1U;
                    dstCore = (slot < 4U) ? aiCoreIdx : c;
                    hLoop = (slot < 4U) ? slot : 0U;
                    kvSlot = (slot < 4U) ? (64U + 2U * c + s2Idx) : (4U * c);
                    mm1Slot = (slot >= 4U) ? (2U * c + 1U) : (((c & 1U) == 0U ? 32U : 103U) + c + (s2Idx & 1U));
#if defined(K112516_SFA_V2) || (defined(K11070_SFA_M16_COOP) && (K11070_SFA_M16_COOP == 24 || K11070_SFA_M16_COOP == 32))
                } else if (M == 16U) {
                    uint32_t k = aiCoreIdx - 16U;
#ifdef K112516_SFA_V2
                    if constexpr (true) {
#else
                    if constexpr (K11070_SFA_M16_COOP == 32) {
#endif
                        c = 2U * k + (slot & 1U);
                        s2Idx = 2U + (slot >> 1U);
                        mm1Slot = (s2Idx == 2U) ? (32U + c) : (104U + c);
                    } else {
                        c = (slot < 2U) ? k : (k + 8U);
                        s2Idx = (slot == 0U) ? 2U : 3U;
                        mm1Slot = (s2Idx == 2U) ? (64U + c) : (32U + c);
                    }
                    qIdx = c;
                    dstCore = c;
                    hLoop = s2Idx;
                    kvSlot = 4U * c + s2Idx;
#endif
                } else {
                    uint32_t t = (aiCoreIdx - M) + slot * H;
                    uint32_t blk = (t >= 2U * M) ? 2U : ((t >= M) ? 1U : 0U);
                    c = t - blk * M;
                    s2Idx = firstS2 + blk;
                    qIdx = c;
                    dstCore = c;
                    hLoop = s2Idx;
                    kvSlot = 4U * c + s2Idx;
                    mm1Slot = (M <= 14U) ? ((s2Idx == 1U) ? (64U + c) : (((c & 1U) == 0U ? 32U : 103U) + c + (s2Idx & 1U))) :
                              ((c < 12U) ? (36U + c) : (96U + c));
                }

                int64_t thresh = sfaKernelLoopInfo.curActualSeqLenOri;
                if (sfaKernelConstInfo.sparseMode == 3) {
                    thresh = static_cast<int64_t>(sfaKernelLoopInfo.nextTokensPerBatch) + qIdx + 1;
                }
                uint64_t curActSeqLen =
                    (sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize > thresh) ?
                        thresh :
                        (sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize);
                uint64_t sInnerOffset = static_cast<uint64_t>(s2Idx) * sfaKernelConstInfo.s2BaseSize;
                uint64_t remS2 = (curActSeqLen > sInnerOffset) ? (curActSeqLen - sInnerOffset) : 0ULL;
                uint32_t actSInner =
                    (remS2 > sfaKernelConstInfo.s2BaseSize) ? sfaKernelConstInfo.s2BaseSize : static_cast<uint32_t>(remS2);

                RunInfo hInfo{};
                hInfo.loop = hLoop;
                hInfo.bIdx = 0U;
                hInfo.gS1Idx = qIdx * sfaKernelConstInfo.mBaseSize;
                hInfo.s2Idx = s2Idx;
                hInfo.isFirstSInnerLoop = (slot == 0U);
                hInfo.curActualSeqLenOri = sfaKernelLoopInfo.curActualSeqLenOri;
                hInfo.actS1Size = sfaKernelLoopInfo.actS1Size;
                hInfo.actMBaseSize = sfaKernelConstInfo.mBaseSize;
                hInfo.actualSingleProcessSInnerSize = actSInner;
                hInfo.actualSingleProcessSInnerSizeAlign =
                    SFAAlign(actSInner, static_cast<uint32_t>(SFAVectorService<SFAT>::BYTE_BLOCK));
                hInfo.tndBIdxOffsetForQ = 0ULL;
                hInfo.tensorAOffset = hInfo.gS1Idx * headDim;
                hInfo.tensorARopeOffset = hInfo.gS1Idx * sfaKernelConstInfo.headDimRope;
                hInfo.tensorBOffset = 0ULL;
                hInfo.tensorBRopeOffset = 0ULL;

                if (qIdx < M) {
                    if ASCEND_IS_AIV {
                        sfaKernelVectorService.MergeKvCoop(hInfo, dstCore, tmpBlockIdx & 1U);
                        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(sfaKernelConstInfo.syncV0C1);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag(sfaKernelConstInfo.syncV0C1);
                        uint32_t nBufferLoopTimes =
                            (hInfo.actMBaseSize + sfaKernelConstInfo.nBufferMBaseSize - 1U) / sfaKernelConstInfo.nBufferMBaseSize;
                        uint32_t nBufferTail =
                            hInfo.actMBaseSize - (nBufferLoopTimes - 1U) * sfaKernelConstInfo.nBufferMBaseSize;
                        for (uint32_t i = 0U; i < nBufferLoopTimes; i++) {
                            MSplitInfo sfaKernelSplitInfo;
                            sfaKernelSplitInfo.nBufferStartM = i * sfaKernelConstInfo.nBufferMBaseSize;
                            sfaKernelSplitInfo.nBufferDealM =
                                (i + 1U != nBufferLoopTimes) ? sfaKernelConstInfo.nBufferMBaseSize : nBufferTail;
                            matmulService.ComputeMm1Coop(hInfo, sfaKernelSplitInfo, kvSlot, mm1Slot);
                            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC1V1);
                        }
                    }
                } else {
                    if ASCEND_IS_AIC {
                        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC1V1);
                    }
                }
            }
            if ASCEND_IS_AIV {
#ifdef K112516_SFA_V2
                uint32_t tailWaits = (!useHelperOffload1024 && (M >= 25U || M == 16U)) ? 2U : numSlots;
#else
                uint32_t tailWaits = (!useHelperOffload1024 && M >= 25U) ? 2U : numSlots;
#endif
                for (uint32_t w = 0U; w < tailWaits; w++) {
                    CrossCoreWaitFlag(sfaKernelConstInfo.syncC1V1);
                }
                AscendC::SyncAll<true>();
            }
        } else if (useHelperOffload1024) {
            skipMask = (1U << 1);
            syncMask = (1U << 2);
        } else if (M >= 25U) {
            if (2U * aiCoreIdx + 1U < M) {
                skipMask = (1U << 4) | (1U << 5) | (1U << 7);
                syncMask = (1U << 5) | (1U << 8);
            } else {
                skipMask = 0U;
                syncMask = (1U << 5);
            }
        } else if (M <= 8U) {
            skipMask = (1U << 1) | (1U << 2) | (1U << 3);
            syncMask = (1U << 2);
        } else if (M <= 14U) {
            skipMask = (1U << 2) | (1U << 3);
            syncMask = (1U << 3);
#ifdef K112516_SFA_V2
        } else if (M == 16U) {
            skipMask = (1U << 2) | (1U << 3);
            syncMask = (1U << 3) | (1U << 4);
#elif defined(K11070_SFA_M16_COOP) && (K11070_SFA_M16_COOP == 24 || K11070_SFA_M16_COOP == 32)
        } else if (M == 16U) {
            skipMask = (K11070_SFA_M16_COOP == 32 || aiCoreIdx < 8U) ? ((1U << 2) | (1U << 3)) : (1U << 3);
            syncMask = (1U << 3);
#endif
        } else {
            skipMask = (1U << 3);
            syncMask = (1U << 4);
        }
    }
    for (uint32_t bN2LoopIdx = sfaKernelConstInfo.bN2Start; bN2LoopIdx <= sfaKernelConstInfo.bN2End; bN2LoopIdx++) {
        GetBN2Idx(bN2LoopIdx, sfaKernelLoopInfo.bIdx, sfaKernelLoopInfo.n2Idx);
        GetActualSeqLen(sfaKernelLoopInfo.bIdx);
        GetPreNextTokensLeftUp();
        if (sfaKernelLoopInfo.actS1Size == 0) {
            continue;
        }
        int gS1SplitNum = (sfaKernelLoopInfo.actS1Size * sfaKernelConstInfo.gSize + sfaKernelConstInfo.mBaseSize - 1) /
                          sfaKernelConstInfo.mBaseSize;
        gS1LoopEnd = (bN2LoopIdx == sfaKernelConstInfo.bN2End) ? sfaKernelConstInfo.gS1End : gS1SplitNum - 1;
        for (uint32_t gS1LoopIdx = sfaKernelConstInfo.gS1Start; gS1LoopIdx <= gS1LoopEnd; gS1LoopIdx++) {
            sfaKernelLoopInfo.gS1Idx = gS1LoopIdx * sfaKernelConstInfo.mBaseSize;
            GetSparseActualSeqLen(sfaKernelLoopInfo.bIdx, gS1LoopIdx,
                                  sfaKernelLoopInfo.n2Idx);
            UpdateInnerLoopCond();

            if (sfaKernelLoopInfo.curActSeqLenIsZero) {
                DealActSeqLenIsZero(sfaKernelLoopInfo.bIdx, gS1LoopIdx, sfaKernelLoopInfo.n2Idx);
            }
            int s2SplitNum = (sfaKernelLoopInfo.curActualSeqLen + sfaKernelConstInfo.s2BaseSize - 1) /
                             sfaKernelConstInfo.s2BaseSize;
            bool isEnd = (bN2LoopIdx == sfaKernelConstInfo.bN2End) && (gS1LoopIdx == sfaKernelConstInfo.gS1End);
            sfaKernelLoopInfo.s2LoopTimes = s2SplitNum;


            sfaKernelLoopInfo.tndIsS2SplitCore =
                ((sfaKernelConstInfo.s2Start == 0) && (sfaKernelLoopInfo.s2LoopTimes == s2SplitNum)) ? false : true;
            sfaKernelLoopInfo.tndCoreStartKVSplitPos = globalLoopStart ? sfaKernelConstInfo.coreStartKVSplitPos : 0;
            uint32_t extraLoop = isEnd ? 2 : 0;

            uint32_t curTopKIdx = 0;
            uint64_t curOffsetInSparseBlock = 0;
            for (int s2LoopIdx = sfaKernelConstInfo.s2Start; s2LoopIdx < (sfaKernelLoopInfo.s2LoopTimes + extraLoop);
                 s2LoopIdx++) {
                bool skipStage0 = ((skipMask >> gloop) & 1U) != 0U;
                if (((syncMask >> gloop) & 1U) != 0U) {
                    if ASCEND_IS_AIV {
                        AscendC::SyncAll<true>();
                    }
                }
                PreloadPipeline(gloop, sfaKernelConstInfo.s2Start, s2LoopIdx, extraInfo, curTopKIdx,
                                curOffsetInSparseBlock, skipStage0, skipStage0);
                ++gloop;
            }
            globalLoopStart = false;
            sfaKernelConstInfo.s2Start = 0;
        }
        sfaKernelConstInfo.gS1Start = 0;
    }
    if ASCEND_IS_AIV {
        if (useHelperOffload && M >= 25U && aiCoreIdx < 16U) {
            if (gloop <= 5U) {
                AscendC::SyncAll<true>();
            }
            if (gloop <= 8U) {
                AscendC::SyncAll<true>();
            }
        }
        if (useHelperOffload1024 && aiCoreIdx < M && gloop <= 2U) {
            AscendC::SyncAll<true>();
        }
#ifdef K112516_SFA_V2
        if (useHelperOffload && M == 16U && aiCoreIdx < 16U) {
            if (gloop <= 3U) {
                AscendC::SyncAll<true>();
            }
            if (gloop <= 4U) {
                AscendC::SyncAll<true>();
            }
        }
#endif
        CrossCoreWaitFlag(sfaKernelConstInfo.syncC2V1);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::PreloadPipeline(uint32_t loop, uint64_t s2Start,
                                                                      uint64_t s2LoopIdx,
                                                                      RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE],
                                                                      uint32_t& curTopKIdx,
                                                                      uint64_t& curOffsetInSparseBlock,
                                                                      bool skipMergeKv, bool skipMm1)
{
    RunInfo& extraInfo0 = extraInfo[loop % SFA_PRELOAD_TASK_CACHE_SIZE];
    RunInfo& extraInfo2 = extraInfo[(loop + 2) % SFA_PRELOAD_TASK_CACHE_SIZE];
    RunInfo& extraInfo1 = extraInfo[(loop + 1) % SFA_PRELOAD_TASK_CACHE_SIZE];

    CalcParams(loop, s2Start, s2LoopIdx, extraInfo0);
    CalcSinnerTopKBegin(extraInfo0, curTopKIdx, curOffsetInSparseBlock);
    if (skipMm1) {
        extraInfo0.useCoopMm1 = true;
        if (skipMergeKv && usedCoreNum == 24U && sfaKernelLoopInfo.actS1Size >= 25U) {
            extraInfo0.useCoopKv = true;
            if (extraInfo0.s2Idx == 3U) {
                extraInfo0.coopKvSlot = 4U * aiCoreIdx;
                extraInfo0.coopMm1Slot = 2U * aiCoreIdx + 1U;
            } else {
                extraInfo0.coopKvSlot = 64U + aiCoreIdx * 2U + extraInfo0.s2Idx;
                extraInfo0.coopMm1Slot = ((aiCoreIdx & 1U) == 0U ? 32U : 103U) + aiCoreIdx + extraInfo0.s2Idx;
            }
        } else {
            extraInfo0.useCoopKv = false;
#if defined(DRAFT_SFA_TOPK) && (DRAFT_SFA_TOPK == 1024)
            if (sfaKernelConstInfo.sparseBlockCount * sfaKernelConstInfo.sparseBlockSize ==
                sfaKernelConstInfo.s2BaseSize * 2U) {
                extraInfo0.coopMm1Slot = 32U + aiCoreIdx;
            } else
#endif
#ifdef K112516_SFA_V2
            if (sfaKernelLoopInfo.actS1Size == 16U) {
                extraInfo0.coopMm1Slot = (extraInfo0.s2Idx == 2U) ? (32U + aiCoreIdx) : (104U + aiCoreIdx);
            } else
#elif defined(K11070_SFA_M16_COOP) && (K11070_SFA_M16_COOP == 24 || K11070_SFA_M16_COOP == 32)
            if (sfaKernelLoopInfo.actS1Size == 16U) {
                extraInfo0.coopMm1Slot = (K11070_SFA_M16_COOP == 32)
                    ? ((extraInfo0.s2Idx == 2U) ? (32U + aiCoreIdx) : (104U + aiCoreIdx))
                    : ((extraInfo0.s2Idx == 2U) ? (64U + aiCoreIdx) : (32U + aiCoreIdx));
            } else
#endif
            extraInfo0.coopMm1Slot = (sfaKernelLoopInfo.actS1Size > 14U) ?
                ((aiCoreIdx < 12U) ? (36U + aiCoreIdx) : (96U + aiCoreIdx)) :
                ((extraInfo0.s2Idx == 1U) ? (64U + aiCoreIdx) :
                 (((aiCoreIdx & 1U) == 0U ? 32U : 103U) + aiCoreIdx + (extraInfo0.s2Idx & 1U)));
        }
    } else {
        extraInfo0.useCoopMm1 = false;
        extraInfo0.useCoopKv = false;
    }

    if (extraInfo0.isValid) {
        if ASCEND_IS_AIC {
            if (skipMm1) {
                CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(sfaKernelConstInfo.syncC1V1);
            } else {
                if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                    CrossCoreWaitFlag(sfaKernelConstInfo.syncV0C1);
                }
                ComputeMm1(extraInfo0);
            }
        } else {
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreWaitFlag(3);
                if (!skipMergeKv) {
                    sfaKernelVectorService.MergeKv(extraInfo0);
                }
                if (!skipMm1) {
                    CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(sfaKernelConstInfo.syncV0C1);
                }
            }
        }
    }
    if (extraInfo2.isValid) {
        if ASCEND_IS_AIV {
            sfaKernelVectorService.ProcessVec1L(extraInfo2);
        }
        if ASCEND_IS_AIC {
            ComputeMm2(extraInfo2);
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            }
        }
    }
    if (extraInfo1.isValid) {
        if ASCEND_IS_AIV {
            sfaKernelVectorService.ProcessVec2L(extraInfo1);
        }
        extraInfo1.isValid = false;
    }
}

template <typename SFAT>
__aicore__ inline uint64_t SparseFlashAttentionMla<SFAT>::GetBalanceActualSeqLengths(
    GlobalTensor<int32_t>& actualSeqLengths, uint32_t bIdx)
{
    if (sfaKernelConstInfo.actualLenDimsQ == 0) {
        return sfaKernelConstInfo.qSeqSize;
    }
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        if (bIdx > 0) {
            return actualSeqLengths.GetValue(bIdx) - actualSeqLengths.GetValue(bIdx - 1);
        } else if (bIdx == 0) {
            return actualSeqLengths.GetValue(0);
        } else {
            return 0;
        }
    } else {
        if (sfaKernelConstInfo.actualLenDimsQ == 0) {
            return sfaKernelConstInfo.qSeqSize;
        } else if (sfaKernelConstInfo.actualLenDimsQ == 1) {
            return actualSeqLengths.GetValue(0);
        } else {
            return actualSeqLengths.GetValue(bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::GetAxisStartIdx(uint32_t bN2EndPrev, uint32_t s1GEndPrev,
                                                                      uint32_t s2EndPrev)
{
    uint32_t bEndPrev = bN2EndPrev / kvHeadNum;
    uint32_t actualSeqQPrev = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bEndPrev);
    uint32_t s1GPrevBaseNum =
        (actualSeqQPrev * sfaKernelConstInfo.gSize + sfaKernelConstInfo.mBaseSize - 1) / sfaKernelConstInfo.mBaseSize;
    sfaKernelConstInfo.bN2Start = bN2EndPrev;
    sfaKernelConstInfo.gS1Start = s1GEndPrev;

    sfaKernelConstInfo.s2Start = 0;
    if (s1GEndPrev >= s1GPrevBaseNum - 1) {
        sfaKernelConstInfo.gS1Start = 0;
        sfaKernelConstInfo.bN2Start++;
    } else {
        sfaKernelConstInfo.gS1Start++;
    }
}

template <typename SFAT>
__aicore__ inline void SparseFlashAttentionMla<SFAT>::CalcSinnerTopKBegin(RunInfo& sfaKernelRunInfo,
                                                                          uint32_t& curTopKIdx,
                                                                          uint64_t& curOffsetInSparseBlock)

{
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        return;
    }

    uint64_t thresholdSparseCount =
        (sfaKernelRunInfo.threshold + sfaKernelConstInfo.sparseBlockSize - 1) / sfaKernelConstInfo.sparseBlockSize;
    uint64_t validCount = (sfaKernelConstInfo.sparseBlockCount > thresholdSparseCount) ?
                              thresholdSparseCount :
                              sfaKernelConstInfo.sparseBlockCount;

    int32_t sparseIndices = topKGm.GetValue(sfaKernelRunInfo.topKBaseOffset + curTopKIdx);
    if (sparseIndices == -1 || curTopKIdx == validCount) {
        sfaKernelRunInfo.actualSingleProcessSInnerSize = 0;
        sfaKernelRunInfo.actualSingleProcessSInnerSizeAlign = 0;
        sfaKernelLoopInfo.s2BasicSizeTail = 0;
        if (curTopKIdx == 0) {
            DealActSeqLenIsZero(sfaKernelRunInfo.bIdx, sfaKernelRunInfo.gS1Idx / sfaKernelConstInfo.gSize,
                                sfaKernelLoopInfo.n2Idx);
        }
        return;
    }

    uint32_t sparseLen = 0;
    uint64_t blockBegin = sparseIndices * sfaKernelConstInfo.sparseBlockSize;
    uint64_t blockEnd = (blockBegin + sfaKernelConstInfo.sparseBlockSize > sfaKernelRunInfo.threshold) ?
                            sfaKernelRunInfo.threshold :
                            blockBegin + sfaKernelConstInfo.sparseBlockSize;
    int32_t blockLen = blockEnd - blockBegin;
    sparseLen += (blockLen > static_cast<int32_t>(curOffsetInSparseBlock)) ? blockLen - curOffsetInSparseBlock : 0;

    bool firstVaildFlag = false;
    if (curTopKIdx > 0) {
        sfaKernelRunInfo.curTopKIdx = curTopKIdx;
        sfaKernelRunInfo.curOffsetInSparseBlock = curOffsetInSparseBlock;
    } else if (curTopKIdx == 0 && sparseLen > 0) {
        sfaKernelRunInfo.curTopKIdx = curTopKIdx;
        sfaKernelRunInfo.curOffsetInSparseBlock = 0;
        firstVaildFlag = true;
    }

    for (uint64_t topkIdx = curTopKIdx + 1; topkIdx < validCount; topkIdx++) {
        int32_t sparseIndices = topKGm.GetValue(sfaKernelRunInfo.topKBaseOffset + topkIdx);
        if (sparseIndices == -1) {
            curTopKIdx = topkIdx;
            curOffsetInSparseBlock = 0;
            break;
        }
        uint64_t blockBegin = sparseIndices * sfaKernelConstInfo.sparseBlockSize;
        if (blockBegin >= sfaKernelRunInfo.threshold) {
            continue;
        }
        if (firstVaildFlag == false && curTopKIdx == 0) {
            sfaKernelRunInfo.curTopKIdx = topkIdx;
            sfaKernelRunInfo.curOffsetInSparseBlock = 0;
            firstVaildFlag = true;
        }
        uint64_t blockEnd = (blockBegin + sfaKernelConstInfo.sparseBlockSize > sfaKernelRunInfo.threshold) ?
                                sfaKernelRunInfo.threshold :
                                blockBegin + sfaKernelConstInfo.sparseBlockSize;
        uint64_t blockLen = blockEnd - blockBegin;
        sparseLen += blockLen;
        if (sparseLen >= sfaKernelConstInfo.s2BaseSize) {
            curTopKIdx = topkIdx;
            curOffsetInSparseBlock = blockLen - (sparseLen - sfaKernelConstInfo.s2BaseSize);
            sparseLen = sfaKernelConstInfo.s2BaseSize;
            break;
        }

        if (topkIdx == validCount - 1) {
            curTopKIdx = validCount;
            curOffsetInSparseBlock = 0;
        }
    }

    sfaKernelRunInfo.actualSingleProcessSInnerSize = sparseLen;
    sfaKernelRunInfo.actualSingleProcessSInnerSizeAlign = SFAAlign(
        (uint32_t)sfaKernelRunInfo.actualSingleProcessSInnerSize, (uint32_t)SFAVectorService<SFAT>::BYTE_BLOCK);
    sfaKernelLoopInfo.s2BasicSizeTail = (sparseLen == sfaKernelConstInfo.s2BaseSize) ? 0 : sparseLen;
    if (curTopKIdx == 0 && sparseLen == 0) {
        DealActSeqLenIsZero(sfaKernelRunInfo.bIdx, sfaKernelRunInfo.gS1Idx / sfaKernelConstInfo.gSize,
                            sfaKernelLoopInfo.n2Idx);
    }
}

#endif
