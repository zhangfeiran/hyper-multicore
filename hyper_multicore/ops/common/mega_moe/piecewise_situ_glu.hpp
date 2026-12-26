/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under CANN Open Software License Agreement Version 1.0.
 *
 * Self-contained BF16 SiTUGLU / SiTUGLUGrad activation worker for MegaMoE.
 * Supports both:
 *   1. Continuous SiTUGLU (params.beta > 0):
 *        beta * tanh(gate / beta) * sigmoid(gate) * (linearBeta > 0 ? linearBeta * tanh(up / linearBeta) : up)
 *   2. Exact VeOmni piecewise soft-limit mot_situ_glu (params.beta < 0, thG = -beta, thU = linearBeta):
 *        soft_limit(x, th) = x  if |x| <= th  else  clamp(x, -th, th) + th * tanh((x - clamp(x, -th, th)) / th)
 *        y = silu(bf16(soft_limit(gate, thG))) * bf16(soft_limit(up, thU))
 *      Uses a per-tile ReduceMax fast path to skip Tanh whenever all lanes satisfy |x| <= th.
 */
#ifndef HMC_PIECEWISE_SITU_GLU_HPP
#define HMC_PIECEWISE_SITU_GLU_HPP

#include <cstddef>
#include <cstdint>
#include "kernel_operator.h"
#include "lib/activation/sigmoid.h"
#include "lib/math/tanh.h"

namespace PiecewiseSituGluOps {

template <bool Backward>
class PiecewiseSituGluWorker {
 public:
  // Multiple of 64; 1536 covers HY106 intermediate_size=1408 in a single tile with < 110 KiB UB.
  static constexpr int32_t kTileElems = 1536;
  static constexpr int32_t kScratchBytes = kTileElems * sizeof(float) * 4;

  __aicore__ inline explicit PiecewiseSituGluWorker(AscendC::TPipe *pipe) : pipe_(pipe) {}

  __aicore__ inline void Init(GM_ADDR input, GM_ADDR gradient, GM_ADDR output,
                              int64_t rows, int64_t width, float beta, float linearBeta) {
    rows_ = rows;
    width_ = width;
    width2_ = 2 * width;
    piecewise_ = beta < 0.0f;
    beta_ = piecewise_ ? -beta : beta;
    invBeta_ = 1.0f / beta_;
    linearBeta_ = linearBeta;
    hasLinear_ = linearBeta_ > 0.0f;
    invLinearBeta_ = hasLinear_ ? (1.0f / linearBeta_) : 0.0f;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    if constexpr (Backward) {
      dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gradient));
      dxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    } else {
      yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    }

    constexpr uint32_t bf16Bytes = static_cast<uint32_t>(kTileElems * sizeof(bfloat16_t));
    constexpr uint32_t fp32Bytes = static_cast<uint32_t>(kTileElems * sizeof(float));
    pipe_->InitBuffer(qInG_, 2, bf16Bytes);
    pipe_->InitBuffer(qInU_, 2, bf16Bytes);
    pipe_->InitBuffer(bufG_, fp32Bytes);
    pipe_->InitBuffer(bufU_, fp32Bytes);
    pipe_->InitBuffer(bufT1_, fp32Bytes);
    pipe_->InitBuffer(bufT2_, fp32Bytes);
    pipe_->InitBuffer(bufT3_, fp32Bytes);
    pipe_->InitBuffer(bufScratch_, static_cast<uint32_t>(kScratchBytes));
    pipe_->InitBuffer(bufRed_, 512U);
    if constexpr (Backward) {
      pipe_->InitBuffer(qInDy_, 2, bf16Bytes);
      pipe_->InitBuffer(qOutG_, 2, bf16Bytes);
      pipe_->InitBuffer(qOutU_, 2, bf16Bytes);
      pipe_->InitBuffer(bufDy_, fp32Bytes);
      pipe_->InitBuffer(bufSig_, fp32Bytes);
      pipe_->InitBuffer(bufSlopeG_, fp32Bytes);
      pipe_->InitBuffer(bufSlopeU_, fp32Bytes);
    } else {
      pipe_->InitBuffer(qOutY_, 2, bf16Bytes);
    }
    evtVS_ = pipe_->AllocEventID<AscendC::HardEvent::V_S>();
    evtSV_ = pipe_->AllocEventID<AscendC::HardEvent::S_V>();
  }

  __aicore__ inline void Process() {
    for (int64_t r = 0; r < rows_; ++r) {
      const int64_t rowBase2 = r * width2_;
      const int64_t rowBase1 = r * width_;
      for (int64_t col = 0; col < width_; col += kTileElems) {
        const int32_t n = static_cast<int32_t>(
            (width_ - col < kTileElems) ? (width_ - col) : kTileElems);
        CopyIn(rowBase2, rowBase1, col, n);
        Compute(n);
        CopyOut(rowBase2, rowBase1, col, n);
      }
    }
    pipe_->ReleaseEventID<AscendC::HardEvent::V_S>(evtVS_);
    pipe_->ReleaseEventID<AscendC::HardEvent::S_V>(evtSV_);
  }

 private:
  __aicore__ inline void CopyIn(int64_t rowBase2, int64_t rowBase1, int64_t col, int32_t n) {
    auto gIn = qInG_.AllocTensor<bfloat16_t>();
    auto uIn = qInU_.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(gIn, xGm_[rowBase2 + col], n);
    AscendC::DataCopy(uIn, xGm_[rowBase2 + width_ + col], n);
    qInG_.EnQue(gIn);
    qInU_.EnQue(uIn);
    if constexpr (Backward) {
      auto dyIn = qInDy_.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(dyIn, dyGm_[rowBase1 + col], n);
      qInDy_.EnQue(dyIn);
    }
  }

  __aicore__ inline void CopyOut(int64_t rowBase2, int64_t rowBase1, int64_t col, int32_t n) {
    if constexpr (Backward) {
      auto dgOut = qOutG_.DeQue<bfloat16_t>();
      auto duOut = qOutU_.DeQue<bfloat16_t>();
      AscendC::DataCopy(dxGm_[rowBase2 + col], dgOut, n);
      AscendC::DataCopy(dxGm_[rowBase2 + width_ + col], duOut, n);
      qOutG_.FreeTensor(dgOut);
      qOutU_.FreeTensor(duOut);
    } else {
      auto yOut = qOutY_.DeQue<bfloat16_t>();
      AscendC::DataCopy(yGm_[rowBase1 + col], yOut, n);
      qOutY_.FreeTensor(yOut);
    }
  }

  __aicore__ inline void RoundBf16InPlace(AscendC::LocalTensor<float> &x,
                                          AscendC::LocalTensor<float> &tmp,
                                          int32_t n) {
    auto rnd = tmp.ReinterpretCast<bfloat16_t>();
    AscendC::Cast(rnd, x, AscendC::RoundMode::CAST_RINT, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(x, rnd, AscendC::RoundMode::CAST_NONE, n);
    AscendC::PipeBarrier<PIPE_V>();
  }

  __aicore__ inline bool NeedsSoftLimit(AscendC::LocalTensor<float> &x,
                                        AscendC::LocalTensor<float> &t1,
                                        AscendC::LocalTensor<float> &t2,
                                        AscendC::LocalTensor<float> &red,
                                        float th, int32_t n) {
    AscendC::Abs(t1, x, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceMax<float>(red, t1, t2, n, false);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(evtVS_);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(evtVS_);
    const float mx = red.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(evtSV_);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evtSV_);
    // !(mx <= th) evaluates true for both mx > th and NaN.
    return !(mx <= th);
  }

  // Computes x <- bf16(clamp(x, -th, th) + th * tanh((x - clamp(x, -th, th)) / th)).
  // If computeSlope is true, stores 1 - tanh^2(...) into slope (non-overlapping with t1/t2/t3/x).
  template <bool ComputeSlope>
  __aicore__ inline void ApplySoftLimit(AscendC::LocalTensor<float> &x,
                                        AscendC::LocalTensor<float> &slope,
                                        AscendC::LocalTensor<float> &t1,
                                        AscendC::LocalTensor<float> &t2,
                                        AscendC::LocalTensor<float> &t3,
                                        AscendC::LocalTensor<uint8_t> &scratch,
                                        float th, float invTh, int32_t n) {
    // t1 = clamp(x, -th, th)
    AscendC::Maxs(t1, x, -th, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(t1, t1, th, n);
    AscendC::PipeBarrier<PIPE_V>();
    // t2 = (x - t1) * invTh  (non-overlapping with Tanh dst t3)
    AscendC::Sub(t2, x, t1, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(t2, t2, invTh, n);
    AscendC::PipeBarrier<PIPE_V>();
    // t3 = tanh(t2)
    AscendC::Tanh(t3, t2, scratch, n);
    AscendC::PipeBarrier<PIPE_V>();
    // t1 = clamp + th * t3
    AscendC::Axpy(t1, t3, th, n);
    if constexpr (ComputeSlope) {
      AscendC::Mul(slope, t3, t3, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Muls(slope, slope, -1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(slope, slope, 1.0f, n);
    }
    AscendC::PipeBarrier<PIPE_V>();
    // Round clipped value to BF16 to match mot_situ.py:situ_glu_reference.
    auto rnd = t2.ReinterpretCast<bfloat16_t>();
    AscendC::Cast(rnd, t1, AscendC::RoundMode::CAST_RINT, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(x, rnd, AscendC::RoundMode::CAST_NONE, n);
    AscendC::PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void Compute(int32_t n) {
    auto g = bufG_.Get<float>();
    auto u = bufU_.Get<float>();
    auto t1 = bufT1_.Get<float>();
    auto t2 = bufT2_.Get<float>();
    auto t3 = bufT3_.Get<float>();
    auto scratch = bufScratch_.Get<uint8_t>();
    auto red = bufRed_.Get<float>();

    auto gIn = qInG_.DeQue<bfloat16_t>();
    auto uIn = qInU_.DeQue<bfloat16_t>();
    AscendC::Cast(g, gIn, AscendC::RoundMode::CAST_NONE, n);
    AscendC::Cast(u, uIn, AscendC::RoundMode::CAST_NONE, n);
    AscendC::PipeBarrier<PIPE_V>();
    qInG_.FreeTensor(gIn);
    qInU_.FreeTensor(uIn);

    if (piecewise_) {
      ComputePiecewise(g, u, t1, t2, t3, scratch, red, n);
    } else {
      ComputeContinuous(g, u, t1, t2, t3, scratch, n);
    }
  }

  __aicore__ inline void ComputePiecewise(AscendC::LocalTensor<float> &g,
                                          AscendC::LocalTensor<float> &u,
                                          AscendC::LocalTensor<float> &t1,
                                          AscendC::LocalTensor<float> &t2,
                                          AscendC::LocalTensor<float> &t3,
                                          AscendC::LocalTensor<uint8_t> &scratch,
                                          AscendC::LocalTensor<float> &red,
                                          int32_t n) {
    const bool slowG = NeedsSoftLimit(g, t1, t2, red, beta_, n);
    const bool slowU = hasLinear_ && NeedsSoftLimit(u, t1, t2, red, linearBeta_, n);

    if constexpr (!Backward) {
      if (slowG) {
        ApplySoftLimit<false>(g, t3, t1, t2, t3, scratch, beta_, invBeta_, n);
      }
      if (slowU) {
        ApplySoftLimit<false>(u, t3, t1, t2, t3, scratch, linearBeta_, invLinearBeta_, n);
      }
      // t2 = sigmoid(g)
      AscendC::Sigmoid(t2, g, scratch, n);
      AscendC::PipeBarrier<PIPE_V>();
      // t1 = bf16(g * t2)
      AscendC::Mul(t1, g, t2, n);
      AscendC::PipeBarrier<PIPE_V>();
      RoundBf16InPlace(t1, t3, n);
      // t1 = t1 * u
      AscendC::Mul(t1, t1, u, n);
      AscendC::PipeBarrier<PIPE_V>();
      auto yOut = qOutY_.AllocTensor<bfloat16_t>();
      AscendC::Cast(yOut, t1, AscendC::RoundMode::CAST_RINT, n);
      qOutY_.EnQue(yOut);
    } else {
      auto slopeG = bufSlopeG_.Get<float>();
      auto slopeU = bufSlopeU_.Get<float>();
      auto sig = bufSig_.Get<float>();
      auto dy = bufDy_.Get<float>();

      if (slowG) {
        ApplySoftLimit<true>(g, slopeG, t1, t2, t3, scratch, beta_, invBeta_, n);
      }
      if (slowU) {
        ApplySoftLimit<true>(u, slopeU, t1, t2, t3, scratch, linearBeta_, invLinearBeta_, n);
      }

      auto dyIn = qInDy_.DeQue<bfloat16_t>();
      AscendC::Cast(dy, dyIn, AscendC::RoundMode::CAST_NONE, n);
      AscendC::Sigmoid(sig, g, scratch, n);
      AscendC::PipeBarrier<PIPE_V>();
      qInDy_.FreeTensor(dyIn);

      // t1 = silu = bf16(g * sig)
      AscendC::Mul(t1, g, sig, n);
      AscendC::PipeBarrier<PIPE_V>();
      RoundBf16InPlace(t1, t3, n);

      // d_uc = bf16(dy * silu)
      AscendC::Mul(t2, dy, t1, n);
      AscendC::PipeBarrier<PIPE_V>();
      if (slowU) {
        RoundBf16InPlace(t2, t3, n);
        AscendC::Mul(t2, t2, slopeU, n);
        AscendC::PipeBarrier<PIPE_V>();
      }
      auto duOut = qOutU_.AllocTensor<bfloat16_t>();
      AscendC::Cast(duOut, t2, AscendC::RoundMode::CAST_RINT, n);
      qOutU_.EnQue(duOut);

      // d_silu = bf16(dy * u) -> dy
      AscendC::Mul(t2, dy, u, n);
      AscendC::PipeBarrier<PIPE_V>();
      RoundBf16InPlace(t2, t3, n);

      // t1 = sig * (1 + g * (1 - sig))
      AscendC::Muls(t1, sig, -1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(t1, t1, 1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(t1, g, t1, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(t1, t1, 1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(t1, sig, t1, n);
      AscendC::PipeBarrier<PIPE_V>();

      // d_gc = d_silu * t1
      AscendC::Mul(t1, t2, t1, n);
      AscendC::PipeBarrier<PIPE_V>();
      if (slowG) {
        RoundBf16InPlace(t1, t3, n);
        AscendC::Mul(t1, t1, slopeG, n);
        AscendC::PipeBarrier<PIPE_V>();
      }
      auto dgOut = qOutG_.AllocTensor<bfloat16_t>();
      AscendC::Cast(dgOut, t1, AscendC::RoundMode::CAST_RINT, n);
      qOutG_.EnQue(dgOut);
    }
  }

  __aicore__ inline void ComputeContinuous(AscendC::LocalTensor<float> &g,
                                           AscendC::LocalTensor<float> &u,
                                           AscendC::LocalTensor<float> &t1,
                                           AscendC::LocalTensor<float> &t2,
                                           AscendC::LocalTensor<float> &t3,
                                           AscendC::LocalTensor<uint8_t> &scratch,
                                           int32_t n) {
    // t1 = tanh(g / beta)
    AscendC::Muls(t3, g, invBeta_, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Tanh(t1, t3, scratch, n);
    AscendC::PipeBarrier<PIPE_V>();

    if constexpr (!Backward) {
      // t1 = beta * t1
      AscendC::Muls(t1, t1, beta_, n);
      // t2 = sigmoid(g)
      AscendC::Sigmoid(t2, g, scratch, n);
      AscendC::PipeBarrier<PIPE_V>();
      // t1 = beta * tanh(g/beta) * sigmoid(g)
      AscendC::Mul(t1, t1, t2, n);
      AscendC::PipeBarrier<PIPE_V>();
      if (hasLinear_) {
        AscendC::Muls(t3, u, invLinearBeta_, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Tanh(t2, t3, scratch, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(t2, t2, linearBeta_, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(t1, t1, t2, n);
      } else {
        AscendC::Mul(t1, t1, u, n);
      }
      AscendC::PipeBarrier<PIPE_V>();
      auto yOut = qOutY_.AllocTensor<bfloat16_t>();
      AscendC::Cast(yOut, t1, AscendC::RoundMode::CAST_RINT, n);
      qOutY_.EnQue(yOut);
    } else {
      auto sig = bufSig_.Get<float>();
      auto dy = bufDy_.Get<float>();
      auto slopeG = bufSlopeG_.Get<float>();
      auto slopeU = bufSlopeU_.Get<float>();

      auto dyIn = qInDy_.DeQue<bfloat16_t>();
      AscendC::Cast(dy, dyIn, AscendC::RoundMode::CAST_NONE, n);
      AscendC::Sigmoid(sig, g, scratch, n);
      AscendC::PipeBarrier<PIPE_V>();
      qInDy_.FreeTensor(dyIn);

      // a = beta * t1 * sig -> t2
      AscendC::Muls(t2, t1, beta_, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(t2, t2, sig, n);
      // da/dg = sig * ((1 - t1^2) + beta * t1 * (1 - sig)) -> slopeG
      AscendC::Mul(slopeG, t1, t1, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Muls(slopeG, slopeG, -1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(slopeG, slopeG, 1.0f, n);
      AscendC::Muls(t3, sig, -1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(t3, t3, 1.0f, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Muls(t3, t3, beta_, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(t3, t3, t1, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(slopeG, slopeG, t3, n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(slopeG, slopeG, sig, n);
      AscendC::PipeBarrier<PIPE_V>();

      // du = dy * a * dup'/du; dg = dy * up' * da/dg
      if (hasLinear_) {
        // t3 = up / linearBeta, slopeU = tanh(t3)
        AscendC::Muls(t3, u, invLinearBeta_, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Tanh(slopeU, t3, scratch, n);
        AscendC::PipeBarrier<PIPE_V>();
        // u' = linearBeta * slopeU -> t1
        AscendC::Muls(t1, slopeU, linearBeta_, n);
        // dup'/du = 1 - slopeU^2 -> slopeU
        AscendC::Mul(slopeU, slopeU, slopeU, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(slopeU, slopeU, -1.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(slopeU, slopeU, 1.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        // dg = dy * t1 * slopeG
        AscendC::Mul(t3, dy, t1, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(t3, t3, slopeG, n);
        // du = dy * t2 * slopeU
        AscendC::Mul(t2, dy, t2, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(t2, t2, slopeU, n);
      } else {
        AscendC::Mul(t3, dy, u, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(t3, t3, slopeG, n);
        AscendC::Mul(t2, dy, t2, n);
      }
      AscendC::PipeBarrier<PIPE_V>();
      auto dgOut = qOutG_.AllocTensor<bfloat16_t>();
      auto duOut = qOutU_.AllocTensor<bfloat16_t>();
      AscendC::Cast(dgOut, t3, AscendC::RoundMode::CAST_RINT, n);
      AscendC::Cast(duOut, t2, AscendC::RoundMode::CAST_RINT, n);
      qOutG_.EnQue(dgOut);
      qOutU_.EnQue(duOut);
    }
  }

  AscendC::TPipe *pipe_ = nullptr;
  int64_t rows_ = 0;
  int64_t width_ = 0;
  int64_t width2_ = 0;
  bool piecewise_ = false;
  bool hasLinear_ = false;
  float beta_ = 1.0f;
  float invBeta_ = 1.0f;
  float linearBeta_ = 0.0f;
  float invLinearBeta_ = 0.0f;
  AscendC::TEventID evtVS_ = 0;
  AscendC::TEventID evtSV_ = 0;

  AscendC::GlobalTensor<bfloat16_t> xGm_;
  AscendC::GlobalTensor<bfloat16_t> yGm_;
  AscendC::GlobalTensor<bfloat16_t> dyGm_;
  AscendC::GlobalTensor<bfloat16_t> dxGm_;

  AscendC::TQue<AscendC::QuePosition::VECIN, 2> qInG_;
  AscendC::TQue<AscendC::QuePosition::VECIN, 2> qInU_;
  AscendC::TQue<AscendC::QuePosition::VECIN, 2> qInDy_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qOutY_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qOutG_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qOutU_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufG_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufU_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufDy_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufSig_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufT1_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufT2_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufT3_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufSlopeG_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufSlopeU_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufScratch_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufRed_;
};

template <bool Backward>
__aicore__ inline void RunPiecewiseSiTUGlu(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, int64_t rows, int64_t width,
                                           float beta, float linearBeta) {
  if (rows <= 0 || width <= 0) {
    return;
  }
  AscendC::TPipe pipe;
  PiecewiseSituGluWorker<Backward> kernel(&pipe);
  kernel.Init(input, gradient, output, rows, width, beta, linearBeta);
  kernel.Process();
  AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace PiecewiseSituGluOps
#endif  // HMC_PIECEWISE_SITU_GLU_HPP
