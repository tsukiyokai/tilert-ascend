#ifndef TESTS_GLM52_WHOLE_LAYER_DIRECT_SFA_NATIVE_H
#define TESTS_GLM52_WHOLE_LAYER_DIRECT_SFA_NATIVE_H

#include "kernel_operator.h"
#include "attention_contract.h"

namespace whole_layer_attention::direct_sfa {

using namespace AscendC;

constexpr uint32_t kMaxPages = 96U;
constexpr uint32_t kMaxPhysPages = 512U;
constexpr uint32_t kHeadDim = 512U;
constexpr uint32_t kRopeDim = 64U;
constexpr uint32_t kTopKSlots = 2048U;
constexpr IsResetLoad3dConfig kLoad3dCfg = {true, true};

__aicore__ inline uint32_t AlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1U) / a * a;
}

__aicore__ inline uint64_t AlignUp64(uint64_t v, uint64_t a)
{
    return (v + a - 1ULL) / a * a;
}

__aicore__ inline bool RunDirectPageSfa(
    TPipe& pipe, const Config& config, GM_ADDR query_gm, GM_ADDR rope_gm,
    GM_ADDR kv_cache_gm, GM_ADDR rope_cache_gm, GM_ADDR pre_resolved_topk,
    GM_ADDR kv_lengths_gm, GM_ADDR page_table_gm, GM_ADDR workspace,
    GM_ADDR output_gm, uint64_t sfa_bytes)
{
    if constexpr (whole_layer_attention::kHeads != 4U) {
        return false;
    }
    if (pre_resolved_topk == nullptr || config.blocks != 24U ||
        config.rows < 1U || config.rows > 16U ||
        config.pages == 0U || config.table_pages == 0U) {
        return false;
    }

    GlobalTensor<int32_t> kvl_gm;
    kvl_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(kv_lengths_gm), 16);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(kvl_gm[0]);
    const int32_t kv_len = kvl_gm.GetValue(0);
    if (kv_len < 128 || kv_len > static_cast<int32_t>(kMaxPages * 128U)) {
        return false;
    }

    const uint32_t kv_len_u = static_cast<uint32_t>(kv_len);
    const uint32_t num_pages = (kv_len_u + 127U) >> 7U;
    if (num_pages == 0U || num_pages > kMaxPages || num_pages > config.table_pages) {
        return false;
    }
    const uint32_t s_pad = num_pages << 7U;
    const uint32_t rows = config.rows;
    const uint32_t m_total = rows * 4U;
    const uint32_t m_pad = AlignUp(m_total, 16U);
    const uint32_t n_cores = (num_pages < 24U) ? num_pages : 24U;

    const uint64_t off_s_all = 0ULL;
    const uint64_t off_p_all = AlignUp64(off_s_all + static_cast<uint64_t>(m_pad) * s_pad * 4ULL, 512ULL);
    const uint64_t off_o_part = AlignUp64(off_p_all + static_cast<uint64_t>(m_pad) * s_pad * 2ULL, 512ULL);
    const uint64_t off_inv_sum =
        AlignUp64(off_o_part + static_cast<uint64_t>(m_pad) * n_cores * kHeadDim * 4ULL, 512ULL);
    const uint64_t total_ws = off_inv_sum + 2048ULL;
    if (total_ws > sfa_bytes) {
        return false;
    }

    GlobalTensor<int32_t> pt_gm;
    pt_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(page_table_gm), config.table_pages);
    for (uint32_t c = 0U; c < num_pages; c += 16U) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(pt_gm[c]);
    }
    uint32_t pt[kMaxPages];
    bool id_pt = true;
    for (uint32_t p = 0U; p < num_pages; ++p) {
        const int32_t b = pt_gm.GetValue(p);
        if (b < 0 || static_cast<uint32_t>(b) >= config.pages || static_cast<uint32_t>(b) >= kMaxPhysPages) {
            return false;
        }
        pt[p] = static_cast<uint32_t>(b);
        if (pt[p] != p) {
            id_pt = false;
        }
    }

    auto* s_all_ptr = reinterpret_cast<__gm__ float*>(workspace + off_s_all);
    auto* p_all_ptr = reinterpret_cast<__gm__ bfloat16_t*>(workspace + off_p_all);
    auto* o_part_ptr = reinterpret_cast<__gm__ float*>(workspace + off_o_part);
    auto* inv_sum_ptr = reinterpret_cast<__gm__ float*>(workspace + off_inv_sum);

    const uint32_t mask_bytes = AlignUp(s_pad >> 3U, 64U);
    TBuf<TPosition::VECCALC> s_buf, p_buf, work_buf, topk_buf, mask_buf, tmp_buf, inv_local_buf;
    LocalTensor<float> s_ub_all, work_ub, tmp_ub, inv_local_ub;
    LocalTensor<bfloat16_t> p_ub_all;
    LocalTensor<uint64_t> topk_u64, mask_u64;
    LocalTensor<uint8_t> mask_ub;
    uint32_t soft_slot = 0U;
    uint32_t my_q = 0U;
    uint32_t my_hb = 0U;
    bool soft_active = false;

    if ASCEND_IS_AIV {
        pipe.Reset();
        const uint32_t vid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t need = rows * 2U;
        if ((vid & 1U) == 0U) {
            const uint32_t tile = vid >> 1U;
            if (tile < need) {
                soft_slot = tile;
                soft_active = true;
            }
        } else if (need > 24U) {
            const uint32_t tile = vid >> 1U;
            const uint32_t q3 = (tile * 171U) >> 9U;
            if (tile == q3 * 3U && (24U + q3) < need) {
                soft_slot = 24U + q3;
                soft_active = true;
            }
        }
        if (soft_active) {
            my_q = soft_slot >> 1U;
            my_hb = (soft_slot & 1U) << 1U;
            pipe.InitBuffer(s_buf, 2U * s_pad * 4U);
            pipe.InitBuffer(p_buf, 2U * s_pad * 2U);
            pipe.InitBuffer(work_buf, 4096U);
            pipe.InitBuffer(topk_buf, kTopKSlots * 4U);
            pipe.InitBuffer(mask_buf, mask_bytes);
            pipe.InitBuffer(tmp_buf, 256U);
            pipe.InitBuffer(inv_local_buf, 64U);

            s_ub_all = s_buf.Get<float>();
            p_ub_all = p_buf.Get<bfloat16_t>();
            work_ub = work_buf.Get<float>();
            topk_u64 = topk_buf.Get<uint64_t>();
            mask_ub = mask_buf.Get<uint8_t>();
            mask_u64 = mask_buf.Get<uint64_t>();
            tmp_ub = tmp_buf.Get<float>();
            inv_local_ub = inv_local_buf.Get<float>();

            GlobalTensor<int32_t> tk_gm;
            tk_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(pre_resolved_topk) + static_cast<uint64_t>(my_q) * kTopKSlots,
                kTopKSlots);
            DataCopy(topk_buf.Get<int32_t>(), tk_gm, kTopKSlots);

            const uint32_t mask_words = mask_bytes >> 3U;
            uint64_t bm[192];
            for (uint32_t w = 0U; w < mask_words; ++w) {
                bm[w] = 0ULL;
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            if (id_pt) {
                for (uint32_t j = 0U; j < (kTopKSlots >> 1U); ++j) {
                    const uint64_t pair = topk_u64.GetValue(j);
                    const int32_t s0 = static_cast<int32_t>(pair & 0xFFFFFFFFULL);
                    const int32_t s1 = static_cast<int32_t>(pair >> 32U);
                    if (s0 >= 0 && static_cast<uint32_t>(s0) < kv_len_u) {
                        const uint32_t u0 = static_cast<uint32_t>(s0);
                        bm[u0 >> 6U] |= (1ULL << (u0 & 63U));
                    }
                    if (s1 >= 0 && static_cast<uint32_t>(s1) < kv_len_u) {
                        const uint32_t u1 = static_cast<uint32_t>(s1);
                        bm[u1 >> 6U] |= (1ULL << (u1 & 63U));
                    }
                }
            } else {
                uint8_t phys_to_log[kMaxPhysPages];
                for (uint32_t i = 0U; i < kMaxPhysPages; ++i) {
                    phys_to_log[i] = 0xFFU;
                }
                for (uint32_t p = 0U; p < num_pages; ++p) {
                    phys_to_log[pt[p]] = static_cast<uint8_t>(p);
                }
                auto add_phys = [&](int32_t s) __aicore__ {
                    if (s < 0) {
                        return;
                    }
                    const uint32_t us = static_cast<uint32_t>(s);
                    const uint32_t pb = us >> 7U;
                    if (pb < kMaxPhysPages) {
                        const uint8_t lp = phys_to_log[pb];
                        if (lp != 0xFFU) {
                            const uint32_t ls = (static_cast<uint32_t>(lp) << 7U) | (us & 127U);
                            if (ls < kv_len_u) {
                                bm[ls >> 6U] |= (1ULL << (ls & 63U));
                            }
                        }
                    }
                };
                for (uint32_t j = 0U; j < (kTopKSlots >> 1U); ++j) {
                    const uint64_t pair = topk_u64.GetValue(j);
                    add_phys(static_cast<int32_t>(pair & 0xFFFFFFFFULL));
                    add_phys(static_cast<int32_t>(pair >> 32U));
                }
            }
            for (uint32_t w = 0U; w < mask_words; ++w) {
                mask_u64.SetValue(w, bm[w]);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    } else {
        pipe.Reset();
        const uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
        if (cid < n_cores) {
            constexpr uint32_t kTotalDim = kHeadDim + kRopeDim;
            const uint32_t a1_elems = m_pad * kTotalDim;
            const uint32_t b1_elems = 128U * kTotalDim;
            const uint32_t l0a_elems = m_pad * 128U;
            const uint32_t l0b_elems = 128U * 128U;
            const uint32_t l0c_elems = m_pad * 128U;
            TBuf<TPosition::A1> l1_buf;
            TBuf<TPosition::A2> l0a_buf;
            TBuf<TPosition::B2> l0b_buf;
            TBuf<TPosition::CO1> l0c_buf;
            pipe.InitBuffer(l1_buf, (a1_elems + 2U * b1_elems) * 2U);
            pipe.InitBuffer(l0a_buf, 2U * l0a_elems * 2U);
            pipe.InitBuffer(l0b_buf, 2U * l0b_elems * 2U);
            pipe.InitBuffer(l0c_buf, 2U * l0c_elems * 4U);

            auto l1_all = l1_buf.Get<bfloat16_t>();
            auto l0a_all = l0a_buf.Get<bfloat16_t>();
            auto l0b_all = l0b_buf.Get<bfloat16_t>();
            auto l0c_all = l0c_buf.Get<float>();
            LocalTensor<bfloat16_t> a1_q = l1_all[0];
            LocalTensor<bfloat16_t> b1[2] = {l1_all[a1_elems], l1_all[a1_elems + b1_elems]};
            LocalTensor<bfloat16_t> l0a[2] = {l0a_all[0], l0a_all[l0a_elems]};
            LocalTensor<bfloat16_t> l0b[2] = {l0b_all[0], l0b_all[l0b_elems]};
            LocalTensor<float> l0c[2] = {l0c_all[0], l0c_all[l0c_elems]};

            GlobalTensor<bfloat16_t> q_gt, qr_gt, kn_gt, kr_gt;
            GlobalTensor<float> s_gt;
            q_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query_gm), m_total * kHeadDim);
            qr_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rope_gm), m_total * kRopeDim);
            kn_gt.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(kv_cache_gm),
                static_cast<uint64_t>(config.pages) * 128ULL * kHeadDim);
            kr_gt.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(rope_cache_gm),
                static_cast<uint64_t>(config.pages) * 128ULL * kRopeDim);
            s_gt.SetGlobalBuffer(s_all_ptr, static_cast<uint64_t>(m_pad) * s_pad);

            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);

            Nd2NzParams cqa{};
            cqa.ndNum = 1;
            cqa.nValue = m_total;
            cqa.dValue = kHeadDim;
            cqa.srcDValue = kHeadDim;
            cqa.dstNzC0Stride = m_pad;
            cqa.dstNzNStride = 1;
            DataCopy(a1_q, q_gt, cqa);
            cqa.dValue = kRopeDim;
            cqa.srcDValue = kRopeDim;
            DataCopy(a1_q[m_pad * kHeadDim], qr_gt, cqa);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            auto issue_k = [&](uint32_t bslot, uint32_t p_idx) __aicore__ {
                const event_t bev = bslot ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE1_MTE2>(bev);
                Nd2NzParams cp{};
                cp.ndNum = 1;
                cp.nValue = 128;
                cp.dstNzC0Stride = 128;
                cp.dstNzNStride = 1;
                const uint64_t boff = static_cast<uint64_t>(pt[p_idx]) * 128ULL;
                cp.dValue = kHeadDim;
                cp.srcDValue = kHeadDim;
                DataCopy(b1[bslot], kn_gt[boff * kHeadDim], cp);
                cp.dValue = kRopeDim;
                cp.srcDValue = kRopeDim;
                DataCopy(b1[bslot][128U * kHeadDim], kr_gt[boff * kRopeDim], cp);
                SetFlag<HardEvent::MTE2_MTE1>(bev);
            };

            uint32_t ab_i = 0U;
            uint32_t c_i = 0U;
            uint32_t b_i = 0U;
            uint32_t cur_bslot = b_i++ & 1U;
            issue_k(cur_bslot, cid);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            for (uint32_t p_idx = cid; p_idx < num_pages; p_idx += 24U) {
                const uint32_t cs = c_i++ & 1U;
                const event_t cev = cs ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::FIX_M>(cev);

                uint32_t next_bslot = 0U;
                if (p_idx + 24U < num_pages) {
                    next_bslot = b_i++ & 1U;
                    issue_k(next_bslot, p_idx + 24U);
                }
                const event_t cur_bev = cur_bslot ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE2_MTE1>(cur_bev);

                for (uint32_t ks = 0U; ks < 5U; ++ks) {
                    const uint32_t k_cur = (ks < 4U) ? 128U : 64U;
                    const uint32_t a_off = ks * m_pad * 128U;
                    const uint32_t b_off = ks * 128U * 128U;
                    const uint32_t abs_i = ab_i++ & 1U;
                    const event_t abev = abs_i ? EVENT_ID5 : EVENT_ID4;
                    WaitFlag<HardEvent::M_MTE1>(abev);

                    LoadData3DParamsV2<bfloat16_t> la{};
                    la.padList[0] = 0; la.padList[1] = 0; la.padList[2] = 0; la.padList[3] = 255;
                    la.l1H = m_pad / 16U;
                    la.l1W = 16;
                    la.mExtension = m_pad;
                    la.kExtension = k_cur;
                    la.strideW = 1; la.strideH = 1;
                    la.filterW = 1; la.filterSizeW = 0;
                    la.filterH = 1; la.filterSizeH = 0;
                    la.dilationFilterW = 1; la.dilationFilterH = 1;
                    la.channelSize = k_cur;
                    LoadData<bfloat16_t, kLoad3dCfg>(l0a[abs_i], a1_q[a_off], la);

                    LoadData2DParams lb{};
                    lb.repeatTimes = (128U / 16U) * (k_cur / 16U);
                    lb.srcStride = 1;
                    LoadData(l0b[abs_i], b1[cur_bslot][b_off], lb);

                    if (ks == 4U) {
                        SetFlag<HardEvent::MTE1_MTE2>(cur_bev);
                    }
                    SetFlag<HardEvent::MTE1_M>(abev);
                    WaitFlag<HardEvent::MTE1_M>(abev);

                    MmadParams mm{};
                    mm.m = m_pad;
                    mm.n = 128;
                    mm.k = k_cur;
                    mm.cmatrixInitVal = (ks == 0U);
                    mm.cmatrixSource = false;
                    mm.unitFlag = (ks == 4U) ? 0b11 : 0b10;
                    Mmad(l0c[cs], l0a[abs_i], l0b[abs_i], mm);
                    if (m_pad < 32U) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(abev);
                }
                cur_bslot = next_bslot;

                FixpipeParamsV220 fx{};
                fx.srcStride = m_pad;
                fx.nSize = 128;
                fx.mSize = m_total;
                fx.dstStride = s_pad;
                fx.ndNum = 1;
                fx.unitFlag = 0b11;
                Fixpipe(s_gt[static_cast<uint64_t>(p_idx) * 128ULL], l0c[cs], fx);
                SetFlag<HardEvent::FIX_M>(cev);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            PipeBarrier<PIPE_ALL>();
#ifndef K112702_NO_DDR_INTRADIE
            DataSyncBarrier<MemDsbT::DDR>();
#endif
            pipe.Reset();
        }
    }

    SyncAll<false>();

    if ASCEND_IS_AIV {
        if (soft_active) {
            GlobalTensor<float> s_gt, inv_gt;
            GlobalTensor<bfloat16_t> p_gt;
            s_gt.SetGlobalBuffer(s_all_ptr, static_cast<uint64_t>(m_pad) * s_pad);
            p_gt.SetGlobalBuffer(p_all_ptr, static_cast<uint64_t>(m_pad) * s_pad);
            inv_gt.SetGlobalBuffer(inv_sum_ptr, 512);

            LocalTensor<float> s_ub[2] = {s_ub_all[0], s_ub_all[s_pad]};
            LocalTensor<bfloat16_t> p_ub[2] = {p_ub_all[0], p_ub_all[s_pad]};
            const uint32_t row0 = my_q * 4U + my_hb;
            const uint32_t row1 = row0 + 1U;
            DataCopy(s_ub[0], s_gt[static_cast<uint64_t>(row0) * s_pad], s_pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(s_ub[1], s_gt[static_cast<uint64_t>(row1) * s_pad], s_pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            for (uint32_t lh = 0U; lh < 2U; ++lh) {
                const uint32_t row = row0 + lh;
                const event_t ev = lh ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE2_V>(ev);

                Muls(s_ub[lh], s_ub[lh], config.scale, s_pad);
                PipeBarrier<PIPE_V>();
                for (uint32_t off = 0U; off < s_pad; off += 4096U) {
                    const uint32_t cnt = (s_pad - off > 4096U) ? 4096U : (s_pad - off);
                    Select(s_ub[lh][off], mask_ub[off >> 3U], s_ub[lh][off], -1.0e30F,
                           SELMODE::VSEL_TENSOR_SCALAR_MODE, cnt);
                }
                PipeBarrier<PIPE_V>();

                ReduceMax(tmp_ub, s_ub[lh], work_ub, s_pad, false);
                SetFlag<HardEvent::V_S>(ev);
                WaitFlag<HardEvent::V_S>(ev);
                const float max_v = tmp_ub.GetValue(0);

                Adds(s_ub[lh], s_ub[lh], -max_v, s_pad);
                PipeBarrier<PIPE_V>();
                Maxs(s_ub[lh], s_ub[lh], -104.0F, s_pad);
                PipeBarrier<PIPE_V>();
                Exp(s_ub[lh], s_ub[lh], s_pad);
                PipeBarrier<PIPE_V>();

                ReduceSum(tmp_ub, s_ub[lh], work_ub, s_pad);
                SetFlag<HardEvent::V_S>(ev);
                WaitFlag<HardEvent::V_S>(ev);
                const float sum_v = tmp_ub.GetValue(0);
                inv_local_ub.SetValue(lh, (sum_v > 0.0F) ? (1.0F / sum_v) : 0.0F);

                Cast(p_ub[lh], s_ub[lh], RoundMode::CAST_ROUND, s_pad);
                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                DataCopy(p_gt[static_cast<uint64_t>(row) * s_pad], p_ub[lh], s_pad);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(inv_gt[soft_slot * 16U], inv_local_ub, 8);
            PipeBarrier<PIPE_ALL>();
#ifndef K112702_NO_DDR_INTRADIE
            DataSyncBarrier<MemDsbT::DDR>();
#endif
        }
        pipe.Reset();
    }

    SyncAll<false>();

    if ASCEND_IS_AIC {
        const uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
        if (cid < n_cores) {
            const uint32_t pl1_elems = m_pad * 128U;
            const uint32_t vl1_elems = 128U * kHeadDim;
            const uint32_t vl0_elems = 128U * 128U;
            TBuf<TPosition::A1> l1_buf;
            TBuf<TPosition::A2> p_l0_buf;
            TBuf<TPosition::B2> v_l0_buf;
            TBuf<TPosition::CO1> o_l0_buf;
            pipe.InitBuffer(l1_buf, (2U * pl1_elems + 2U * vl1_elems) * 2U);
            pipe.InitBuffer(p_l0_buf, 2U * pl1_elems * 2U);
            pipe.InitBuffer(v_l0_buf, 2U * vl0_elems * 2U);
            pipe.InitBuffer(o_l0_buf, m_pad * kHeadDim * 4U);

            auto l1_all = l1_buf.Get<bfloat16_t>();
            auto pl0_all = p_l0_buf.Get<bfloat16_t>();
            auto vl0_all = v_l0_buf.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> p_l1[2] = {l1_all[0], l1_all[pl1_elems]};
            LocalTensor<bfloat16_t> v_l1[2] = {l1_all[2U * pl1_elems], l1_all[2U * pl1_elems + vl1_elems]};
            LocalTensor<bfloat16_t> p_l0[2] = {pl0_all[0], pl0_all[pl1_elems]};
            LocalTensor<bfloat16_t> v_l0[2] = {vl0_all[0], vl0_all[vl0_elems]};
            LocalTensor<float> o_l0 = o_l0_buf.Get<float>();

            GlobalTensor<bfloat16_t> p_gt, v_gt;
            GlobalTensor<float> op_gt;
            p_gt.SetGlobalBuffer(p_all_ptr, static_cast<uint64_t>(m_pad) * s_pad);
            v_gt.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(kv_cache_gm),
                static_cast<uint64_t>(config.pages) * 128ULL * kHeadDim);
            op_gt.SetGlobalBuffer(
                o_part_ptr + static_cast<uint64_t>(cid) * kHeadDim,
                static_cast<uint64_t>(m_pad) * n_cores * kHeadDim);

            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);

            auto issue_p = [&](uint32_t pslot, uint32_t p_idx) __aicore__ {
                const event_t pev = pslot ? EVENT_ID3 : EVENT_ID2;
                WaitFlag<HardEvent::MTE1_MTE2>(pev);
                Nd2NzParams cp{};
                cp.ndNum = 1;
                cp.nValue = m_total;
                cp.dValue = 128;
                cp.srcDValue = s_pad;
                cp.dstNzC0Stride = m_pad;
                cp.dstNzNStride = 1;
                DataCopy(p_l1[pslot], p_gt[static_cast<uint64_t>(p_idx) * 128ULL], cp);
                SetFlag<HardEvent::MTE2_MTE1>(pev);
            };
            auto issue_v = [&](uint32_t vslot, uint32_t p_idx) __aicore__ {
                const event_t vev = vslot ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE1_MTE2>(vev);
                Nd2NzParams cp{};
                cp.ndNum = 1;
                cp.nValue = 128;
                cp.dValue = kHeadDim;
                cp.srcDValue = kHeadDim;
                cp.dstNzC0Stride = 128;
                cp.dstNzNStride = 1;
                const uint64_t boff = static_cast<uint64_t>(pt[p_idx]) * 128ULL * kHeadDim;
                DataCopy(v_l1[vslot], v_gt[boff], cp);
                SetFlag<HardEvent::MTE2_MTE1>(vev);
            };

            uint32_t p_iter = 0U;
            uint32_t v_iter = 0U;
            uint32_t vl0_iter = 0U;
            uint32_t cur_pslot = p_iter++ & 1U;
            uint32_t cur_vslot = v_iter++ & 1U;
            issue_p(cur_pslot, cid);
            issue_v(cur_vslot, cid);

            for (uint32_t p_idx = cid; p_idx < num_pages; p_idx += 24U) {
                const uint32_t next_p_idx = p_idx + 24U;
                const bool has_next_p = (next_p_idx < num_pages);
                uint32_t next_pslot = 0U;
                uint32_t next_vslot = 0U;
                if (has_next_p) {
                    next_pslot = p_iter++ & 1U;
                    next_vslot = v_iter++ & 1U;
                    issue_p(next_pslot, next_p_idx);
                    issue_v(next_vslot, next_p_idx);
                }

                const event_t cur_pev = cur_pslot ? EVENT_ID3 : EVENT_ID2;
                const event_t pl0_ev = cur_pslot ? EVENT_ID7 : EVENT_ID6;
                WaitFlag<HardEvent::MTE2_MTE1>(cur_pev);
                WaitFlag<HardEvent::M_MTE1>(pl0_ev);
                {
                    LoadData3DParamsV2<bfloat16_t> la{};
                    la.padList[0] = 0; la.padList[1] = 0; la.padList[2] = 0; la.padList[3] = 255;
                    la.l1H = m_pad / 16U;
                    la.l1W = 16;
                    la.mExtension = m_pad;
                    la.kExtension = 128;
                    la.strideW = 1; la.strideH = 1;
                    la.filterW = 1; la.filterSizeW = 0;
                    la.filterH = 1; la.filterSizeH = 0;
                    la.dilationFilterW = 1; la.dilationFilterH = 1;
                    la.channelSize = 128;
                    LoadData<bfloat16_t, kLoad3dCfg>(p_l0[cur_pslot], p_l1[cur_pslot], la);
                }
                SetFlag<HardEvent::MTE1_MTE2>(cur_pev);
                SetFlag<HardEvent::MTE1_M>(pl0_ev);

                const event_t cur_vev = cur_vslot ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE2_MTE1>(cur_vev);
                for (uint32_t nq = 0U; nq < 4U; ++nq) {
                    const uint32_t vl0_s = vl0_iter++ & 1U;
                    const event_t vl0_ev = vl0_s ? EVENT_ID5 : EVENT_ID4;
                    WaitFlag<HardEvent::M_MTE1>(vl0_ev);
                    {
                        LoadData3DParamsV2<bfloat16_t> lb{};
                        lb.l1H = 8;
                        lb.l1W = 16;
                        lb.padList[0] = 0; lb.padList[1] = 0; lb.padList[2] = 0; lb.padList[3] = 255;
                        lb.mStartPt = 0;
                        lb.kStartPt = 0;
                        lb.mExtension = 128;
                        lb.kExtension = 128;
                        lb.strideW = 1; lb.strideH = 1;
                        lb.filterW = 1; lb.filterSizeW = false;
                        lb.filterH = 1; lb.filterSizeH = false;
                        lb.dilationFilterW = 1; lb.dilationFilterH = 1;
                        lb.enTranspose = 1;
                        lb.fMatrixCtrl = 0;
                        lb.channelSize = 128;
                        LoadData<bfloat16_t, kLoad3dCfg>(v_l0[vl0_s], v_l1[cur_vslot][nq * 16384U], lb);
                    }
                    if (nq == 3U) {
                        SetFlag<HardEvent::MTE1_MTE2>(cur_vev);
                    }
                    SetFlag<HardEvent::MTE1_M>(vl0_ev);

                    if (nq == 0U) {
                        WaitFlag<HardEvent::MTE1_M>(pl0_ev);
                    }
                    WaitFlag<HardEvent::MTE1_M>(vl0_ev);

                    MmadParams mm{};
                    mm.m = m_pad;
                    mm.n = 128;
                    mm.k = 128;
                    mm.cmatrixInitVal = (p_idx == cid);
                    mm.cmatrixSource = false;
                    Mmad(o_l0[nq * m_pad * 128U], p_l0[cur_pslot], v_l0[vl0_s], mm);
                    if (m_pad < 32U) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(vl0_ev);
                }
                SetFlag<HardEvent::M_MTE1>(pl0_ev);
                cur_pslot = next_pslot;
                cur_vslot = next_vslot;
            }

            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);

            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            for (uint32_t nq = 0U; nq < 4U; ++nq) {
                FixpipeParamsV220 fx{};
                fx.nSize = 128;
                fx.mSize = m_total;
                fx.srcStride = m_pad;
                fx.dstStride = n_cores * kHeadDim;
                fx.ndNum = 1;
                fx.quantPre = QuantMode_t::NoQuant;
                Fixpipe(op_gt[nq * 128U], o_l0[nq * m_pad * 128U], fx);
            }
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
#ifndef K112702_NO_DDR_INTRADIE
            DataSyncBarrier<MemDsbT::DDR>();
#endif
            pipe.Reset();
        }
    }

    SyncAll<false>();

    if ASCEND_IS_AIV {
        const uint32_t vid = static_cast<uint32_t>(GetBlockIdx());
        if (vid < m_total) {
            const uint32_t row_elems = n_cores * kHeadDim;
            const bool has_r1 = (vid + 48U < m_total);
            TBuf<TPosition::VECCALC> part_buf, out_bf_buf, inv_all_buf;
            pipe.InitBuffer(part_buf, (has_r1 ? 2U : 1U) * row_elems * 4U);
            pipe.InitBuffer(out_bf_buf, (has_r1 ? 2U : 1U) * kHeadDim * 2U);
            pipe.InitBuffer(inv_all_buf, 512U * 4U);

            auto part_all = part_buf.Get<float>();
            auto out_bf_all = out_bf_buf.Get<bfloat16_t>();
            auto inv_ub = inv_all_buf.Get<float>();

            GlobalTensor<float> op_gt, inv_gt;
            GlobalTensor<bfloat16_t> out_gt;
            op_gt.SetGlobalBuffer(o_part_ptr, static_cast<uint64_t>(m_pad) * row_elems);
            inv_gt.SetGlobalBuffer(inv_sum_ptr, 512);
            out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_gm), m_total * kHeadDim);

            DataCopy(inv_ub, inv_gt, 512);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            DataCopy(part_all[0], op_gt[static_cast<uint64_t>(vid) * row_elems], row_elems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (has_r1) {
                DataCopy(part_all[row_elems], op_gt[static_cast<uint64_t>(vid + 48U) * row_elems], row_elems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            auto reduce_one = [&](uint32_t slot, uint32_t row) __aicore__ {
                const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<float> part_ub = part_all[slot * row_elems];
                LocalTensor<bfloat16_t> out_bf_ub = out_bf_all[slot * kHeadDim];
                WaitFlag<HardEvent::MTE2_V>(ev);
                if (n_cores == 24U) {
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        Add(part_ub[k * kHeadDim], part_ub[k * kHeadDim], part_ub[(k + 8U) * kHeadDim], kHeadDim);
                    }
                    for (uint32_t k = 0U; k < 4U; ++k) {
                        Add(part_ub[(16U + k) * kHeadDim], part_ub[(16U + k) * kHeadDim],
                            part_ub[(20U + k) * kHeadDim], kHeadDim);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t k = 0U; k < 4U; ++k) {
                        Add(part_ub[k * kHeadDim], part_ub[k * kHeadDim], part_ub[(k + 4U) * kHeadDim], kHeadDim);
                    }
                    for (uint32_t k = 0U; k < 2U; ++k) {
                        Add(part_ub[(16U + k) * kHeadDim], part_ub[(16U + k) * kHeadDim],
                            part_ub[(18U + k) * kHeadDim], kHeadDim);
                    }
                    PipeBarrier<PIPE_V>();
                    Add(part_ub[0], part_ub[0], part_ub[2U * kHeadDim], kHeadDim);
                    Add(part_ub[kHeadDim], part_ub[kHeadDim], part_ub[3U * kHeadDim], kHeadDim);
                    Add(part_ub[16U * kHeadDim], part_ub[16U * kHeadDim], part_ub[17U * kHeadDim], kHeadDim);
                    PipeBarrier<PIPE_V>();
                    Add(part_ub[0], part_ub[0], part_ub[kHeadDim], kHeadDim);
                    PipeBarrier<PIPE_V>();
                    Add(part_ub[0], part_ub[0], part_ub[16U * kHeadDim], kHeadDim);
                } else {
                    for (uint32_t c = 1U; c < n_cores; ++c) {
                        Add(part_ub[0], part_ub[0], part_ub[c * kHeadDim], kHeadDim);
                        PipeBarrier<PIPE_V>();
                    }
                }
                PipeBarrier<PIPE_V>();
                Muls(part_ub[0], part_ub[0], inv_ub.GetValue((row >> 1U) * 16U + (row & 1U)), kHeadDim);
                PipeBarrier<PIPE_V>();
                Cast(out_bf_ub, part_ub[0], RoundMode::CAST_ROUND, kHeadDim);
                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                DataCopy(out_gt[static_cast<uint64_t>(row) * kHeadDim], out_bf_ub, kHeadDim);
            };

            reduce_one(0U, vid);
            if (has_r1) {
                reduce_one(1U, vid + 48U);
            }
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Reset();
    }
    return true;
}

}

#endif
