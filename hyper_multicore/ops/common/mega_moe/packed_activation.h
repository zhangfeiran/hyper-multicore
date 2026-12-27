/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under CANN Open Software License Agreement Version 1.0.
 */
// Build-local adapter from the externally supplied packed operator.
#pragma once
namespace PackedActivation {
using namespace AscendC;
template <bool Back, int W, int R, bool FastFp32 = false>
class PackedSiTUOp {
 public:
  static constexpr int N = R * W;
  static constexpr int W2 = 2 * W;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR dy, GM_ADDR out, int64_t rows) {
    xG.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    if constexpr (Back) {
      dG.SetGlobalBuffer((__gm__ bfloat16_t*)dy);
      dxG.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    } else {
      yG.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    }
    // Each HMC worker owns exactly the interval passed by the scheduler.
    rStart = 0;
    rEnd = rows;
    nTiles = (rEnd > rStart) ? ((rEnd - rStart + R - 1) / R) : 0;

    pipe.InitBuffer(qIn, 2, N * 2 * 2);
    pipe.InitBuffer(bufGf, N * 4);
    pipe.InitBuffer(bufUf, N * 4);
    pipe.InitBuffer(bufT1, N * 4);
    pipe.InitBuffer(bufT2, N * 4);
    pipe.InitBuffer(bufRed, 512 * 4);
    if constexpr (Back) {
      pipe.InitBuffer(qD, 2, N * 2);
      pipe.InitBuffer(qOut, 2, N * 2 * 2);
      pipe.InitBuffer(bufSig, N * 4);
      pipe.InitBuffer(bufDy, N * 4);
    } else {
      pipe.InitBuffer(qOut, 2, N * 2);
    }
  }

  __aicore__ inline void CopyIn(int64_t tIdx) {
    int64_t r = rStart + tIdx * R;
    int curR = (r + R <= rEnd) ? R : static_cast<int>(rEnd - r);
    auto xIn = qIn.AllocTensor<bfloat16_t>();
    DataCopy(xIn, xG[r * W2], curR * W2);
    qIn.EnQue(xIn);
    if constexpr (Back) {
      auto dIn = qD.AllocTensor<bfloat16_t>();
      DataCopy(dIn, dG[r * W], curR * W);
      qD.EnQue(dIn);
    }
  }

  __aicore__ inline void ApplyLimitValue(LocalTensor<float>& x, LocalTensor<float>& t1,
                                         LocalTensor<float>& t2, LocalTensor<bfloat16_t>& rnd,
                                         float th, float inv_th, int n) {
    Maxs(t1, x, -th, n);
    PipeBarrier<PIPE_V>();
    Mins(t1, t1, th, n);
    PipeBarrier<PIPE_V>();
    Sub(t2, x, t1, n);
    PipeBarrier<PIPE_V>();
    Muls(t2, t2, inv_th, n);
    PipeBarrier<PIPE_V>();
    Tanh(t2, t2, n);
    PipeBarrier<PIPE_V>();
    Axpy(t1, t2, th, n);
    PipeBarrier<PIPE_V>();
    if constexpr (FastFp32) {
      DataCopy(x, t1, n);
      PipeBarrier<PIPE_V>();
    } else {
      Cast(rnd, t1, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(x, rnd, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void ComputeLimitSlope(LocalTensor<float>& raw, LocalTensor<float>& outSlope,
                                           LocalTensor<float>& tmp, float th, float inv_th, int n) {
    Maxs(tmp, raw, -th, n);
    PipeBarrier<PIPE_V>();
    Mins(tmp, tmp, th, n);
    PipeBarrier<PIPE_V>();
    Sub(outSlope, raw, tmp, n);
    PipeBarrier<PIPE_V>();
    Muls(outSlope, outSlope, inv_th, n);
    PipeBarrier<PIPE_V>();
    Tanh(outSlope, outSlope, n);
    PipeBarrier<PIPE_V>();
    Mul(outSlope, outSlope, outSlope, n);
    PipeBarrier<PIPE_V>();
    Muls(outSlope, outSlope, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Adds(outSlope, outSlope, 1.0f, n);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void ComputeAndEnque(int64_t tIdx) {
    int64_t r = rStart + tIdx * R;
    int curR = (r + R <= rEnd) ? R : static_cast<int>(rEnd - r);
    int curN = curR * W;

    auto gf = bufGf.Get<float>();
    auto uf = bufUf.Get<float>();
    auto t1 = bufT1.Get<float>();
    auto t2 = bufT2.Get<float>();
    auto red = bufRed.Get<float>();

    auto xIn = qIn.DeQue<bfloat16_t>();
    for (int i = 0; i < curR; ++i) {
      Cast(gf[i * W], xIn[i * W2], RoundMode::CAST_NONE, W);
      Cast(uf[i * W], xIn[i * W2 + W], RoundMode::CAST_NONE, W);
    }
    PipeBarrier<PIPE_V>();

    Abs(t1, gf, curN);
    Abs(t2, uf, curN);
    PipeBarrier<PIPE_V>();
    int curB = curR * (W / 64);
    WholeReduceMax(red, t1, 64, curB, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(red[128], t2, 64, curB, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    auto mGU8 = red[256].ReinterpretCast<uint8_t>();
    auto mUU8 = red[264].ReinterpretCast<uint8_t>();
    Compares(mGU8, red, 4.0f, CMPMODE::LE, 128);
    Compares(mUU8, red[128], 25.0f, CMPMODE::LE, 128);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    LocalTensor<bfloat16_t> dInPre;
    if constexpr (Back && FastFp32) {
      dInPre = qD.DeQue<bfloat16_t>();
      Cast(bufDy.Get<float>(), dInPre, RoundMode::CAST_NONE, curN);
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    auto mGU64 = red[256].ReinterpretCast<uint64_t>();
    auto mUU64 = red[264].ReinterpretCast<uint64_t>();
    uint64_t vLo = (curB >= 64) ? ~0ULL : ((1ULL << curB) - 1ULL);
    uint64_t vHi = (curB > 64) ? ((1ULL << (curB - 64)) - 1ULL) : 0ULL;
    uint64_t maskG0 = (~mGU64.GetValue(0)) & vLo;
    uint64_t maskG1 = (~mGU64.GetValue(1)) & vHi;
    uint64_t maskU0 = (~mUU64.GetValue(0)) & vLo;
    uint64_t maskU1 = (~mUU64.GetValue(1)) & vHi;
    bool anySlowG = ((maskG0 | maskG1) != 0ULL);
    bool anySlowU = ((maskU0 | maskU1) != 0ULL);

    if constexpr (!Back) {
      qIn.FreeTensor(xIn);
      auto yOut = qOut.AllocTensor<bfloat16_t>();
      if (anySlowG) {
        int totSlow = __builtin_popcountll(maskG0) + __builtin_popcountll(maskG1);
        if (totSlow > 32) {
          ApplyLimitValue(gf, t1, t2, yOut, 4.0f, 0.25f, curN);
        } else {
          uint8_t blk[32];
          int k = 0;
          uint64_t m = maskG0;
          while (m) {
            int b = __builtin_ctzll(m);
            m &= (m - 1ULL);
            blk[k] = (uint8_t)b;
            Copy(t1[k * 64], gf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            ++k;
          }
          m = maskG1;
          while (m) {
            int b = 64 + __builtin_ctzll(m);
            m &= (m - 1ULL);
            blk[k] = (uint8_t)b;
            Copy(t1[k * 64], gf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            ++k;
          }
          PipeBarrier<PIPE_V>();
          auto t1Hi = t1[2048];
          ApplyLimitValue(t1, t1Hi, t2, yOut, 4.0f, 0.25f, k * 64);
          for (int j = 0; j < k; ++j) {
            Copy(gf[static_cast<int>(blk[j]) * 64], t1[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
          }
          PipeBarrier<PIPE_V>();
        }
      }
      if (anySlowU) {
        int totSlow = __builtin_popcountll(maskU0) + __builtin_popcountll(maskU1);
        if (totSlow > 32) {
          ApplyLimitValue(uf, t1, t2, yOut, 25.0f, 0.04f, curN);
        } else {
          uint8_t blk[32];
          int k = 0;
          uint64_t m = maskU0;
          while (m) {
            int b = __builtin_ctzll(m);
            m &= (m - 1ULL);
            blk[k] = (uint8_t)b;
            Copy(t1[k * 64], uf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            ++k;
          }
          m = maskU1;
          while (m) {
            int b = 64 + __builtin_ctzll(m);
            m &= (m - 1ULL);
            blk[k] = (uint8_t)b;
            Copy(t1[k * 64], uf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            ++k;
          }
          PipeBarrier<PIPE_V>();
          auto t1Hi = t1[2048];
          ApplyLimitValue(t1, t1Hi, t2, yOut, 25.0f, 0.04f, k * 64);
          for (int j = 0; j < k; ++j) {
            Copy(uf[static_cast<int>(blk[j]) * 64], t1[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
          }
          PipeBarrier<PIPE_V>();
        }
      }
      Sigmoid(t2, gf, curN);
      PipeBarrier<PIPE_V>();
      Mul(t1, gf, t2, curN);
      PipeBarrier<PIPE_V>();
      if constexpr (!FastFp32) {
        Cast(yOut, t1, RoundMode::CAST_RINT, curN);
        PipeBarrier<PIPE_V>();
        Cast(t1, yOut, RoundMode::CAST_NONE, curN);
        PipeBarrier<PIPE_V>();
      }
      Mul(t1, t1, uf, curN);
      PipeBarrier<PIPE_V>();
      Cast(yOut, t1, RoundMode::CAST_RINT, curN);
      qOut.EnQue(yOut);
    } else {
      auto sig = bufSig.Get<float>();
      auto dyf = bufDy.Get<float>();
      auto dxOut = qOut.AllocTensor<bfloat16_t>();

      if (!anySlowG && !anySlowU) {
        // Fast path: 0 Tanh calls
        qIn.FreeTensor(xIn);
        if constexpr (FastFp32) {
          Sigmoid(sig, gf, curN);
          PipeBarrier<PIPE_V>();
          qD.FreeTensor(dInPre);

          Mul(t1, gf, sig, curN);
          PipeBarrier<PIPE_V>();
          Mul(t2, dyf, t1, curN);
          Mul(dyf, dyf, uf, curN);
          Mul(gf, sig, t1, curN);
          PipeBarrier<PIPE_V>();
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2 + W], t2[i * W], RoundMode::CAST_RINT, W);
          }
          Sub(t1, t1, gf, curN);
          PipeBarrier<PIPE_V>();
          Add(t1, t1, sig, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, dyf, t1, curN);
          PipeBarrier<PIPE_V>();
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
          }
        } else {
          auto dIn = qD.DeQue<bfloat16_t>();
          Cast(dyf, dIn, RoundMode::CAST_NONE, curN);
          Sigmoid(sig, gf, curN);
          PipeBarrier<PIPE_V>();
          qD.FreeTensor(dIn);

          Mul(t1, gf, sig, curN);
          PipeBarrier<PIPE_V>();
          Cast(dxOut, t1, RoundMode::CAST_RINT, curN);
          PipeBarrier<PIPE_V>();
          Cast(t2, dxOut, RoundMode::CAST_NONE, curN);
          PipeBarrier<PIPE_V>();

          Mul(t1, dyf, t2, curN);
          PipeBarrier<PIPE_V>();
          Mul(t2, dyf, uf, curN);
          PipeBarrier<PIPE_V>();
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2 + W], t1[i * W], RoundMode::CAST_RINT, W);
          }
          PipeBarrier<PIPE_V>();
          auto rndT1 = t1.ReinterpretCast<bfloat16_t>();
          Cast(rndT1, t2, RoundMode::CAST_RINT, curN);
          PipeBarrier<PIPE_V>();
          Cast(dyf, rndT1, RoundMode::CAST_NONE, curN);
          PipeBarrier<PIPE_V>();

          Muls(t1, sig, -1.0f, curN);
          PipeBarrier<PIPE_V>();
          Adds(t1, t1, 1.0f, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, gf, t1, curN);
          PipeBarrier<PIPE_V>();
          Adds(t1, t1, 1.0f, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, sig, t1, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, dyf, t1, curN);
          PipeBarrier<PIPE_V>();
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
          }
        }
      } else if (anySlowG && !anySlowU) {
        // Common training path (|g|>4, |u|<=25): compact 64-elem Tanh + slopeG only on blocks > 4.0!
        qIn.FreeTensor(xIn);
        auto slopeG = dxOut.ReinterpretCast<float>();
        auto rndT2 = t2.ReinterpretCast<bfloat16_t>();
        int totSlow = __builtin_popcountll(maskG0) + __builtin_popcountll(maskG1);
        uint8_t blk[24];
        bool fullSlow = (totSlow > 24);
        if (fullSlow) {
          Maxs(t1, gf, -4.0f, curN);
          PipeBarrier<PIPE_V>();
          Mins(t1, t1, 4.0f, curN);
          PipeBarrier<PIPE_V>();
          Sub(t2, gf, t1, curN);
          PipeBarrier<PIPE_V>();
          Muls(t2, t2, 0.25f, curN);
          PipeBarrier<PIPE_V>();
          Tanh(t2, t2, curN);
          PipeBarrier<PIPE_V>();
          Axpy(t1, t2, 4.0f, curN);
          Mul(slopeG, t2, t2, curN);
          PipeBarrier<PIPE_V>();
          if constexpr (FastFp32) {
            DataCopy(gf, t1, curN);
            Muls(slopeG, slopeG, -1.0f, curN);
            PipeBarrier<PIPE_V>();
            Adds(slopeG, slopeG, 1.0f, curN);
            PipeBarrier<PIPE_V>();
          } else {
            Cast(rndT2, t1, RoundMode::CAST_RINT, curN);
            Muls(slopeG, slopeG, -1.0f, curN);
            PipeBarrier<PIPE_V>();
            Cast(gf, rndT2, RoundMode::CAST_NONE, curN);
            Adds(slopeG, slopeG, 1.0f, curN);
            PipeBarrier<PIPE_V>();
          }
        } else {
          int k = 0;
          uint64_t m = maskG0;
          while (m) {
            int b = __builtin_ctzll(m);
            m &= (m - 1ULL);
            blk[k] = (uint8_t)b;
            Copy(t1[2048 + k * 64], gf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            ++k;
          }
          m = maskG1;
          while (m) {
            int b = 64 + __builtin_ctzll(m);
            m &= (m - 1ULL);
            blk[k] = (uint8_t)b;
            Copy(t1[2048 + k * 64], gf[b * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            ++k;
          }
          PipeBarrier<PIPE_V>();
          int k64 = k * 64;
          Maxs(t1, t1[2048], -4.0f, k64);
          PipeBarrier<PIPE_V>();
          Mins(t1, t1, 4.0f, k64);
          PipeBarrier<PIPE_V>();
          Sub(t2, t1[2048], t1, k64);
          PipeBarrier<PIPE_V>();
          Muls(t2, t2, 0.25f, k64);
          PipeBarrier<PIPE_V>();
          Tanh(t2, t2, k64);
          PipeBarrier<PIPE_V>();
          Axpy(t1, t2, 4.0f, k64);
          Mul(slopeG, t2, t2, k64);
          PipeBarrier<PIPE_V>();
          if constexpr (FastFp32) {
            Muls(slopeG, slopeG, -1.0f, k64);
            PipeBarrier<PIPE_V>();
            Adds(slopeG, slopeG, 1.0f, k64);
            for (int j = 0; j < k; ++j) {
              Copy(gf[static_cast<int>(blk[j]) * 64], t1[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
          } else {
            Cast(rndT2, t1, RoundMode::CAST_RINT, k64);
            Muls(slopeG, slopeG, -1.0f, k64);
            PipeBarrier<PIPE_V>();
            Cast(t1, rndT2, RoundMode::CAST_NONE, k64);
            Adds(slopeG, slopeG, 1.0f, k64);
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < k; ++j) {
              Copy(gf[static_cast<int>(blk[j]) * 64], t1[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
          }
        }

        if constexpr (FastFp32) {
          Sigmoid(sig, gf, curN);
          PipeBarrier<PIPE_V>();
          qD.FreeTensor(dInPre);

          Mul(t1, gf, sig, curN);
          PipeBarrier<PIPE_V>();
          Mul(t2, dyf, t1, curN);   // t2 = du
          Mul(dyf, dyf, uf, curN);  // dyf = dy * u
          Mul(gf, sig, t1, curN);   // gf = sig * silu_g
          PipeBarrier<PIPE_V>();
          Sub(t1, t1, gf, curN);
          PipeBarrier<PIPE_V>();
          Add(t1, t1, sig, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, dyf, t1, curN);
          PipeBarrier<PIPE_V>();

          if (fullSlow) {
            Mul(t1, t1, slopeG, curN);
            PipeBarrier<PIPE_V>();
          } else {
            int k64 = totSlow * 64;
            for (int j = 0; j < totSlow; ++j) {
              Copy(uf[j * 64], t1[static_cast<int>(blk[j]) * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            Mul(uf, uf, slopeG, k64);
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < totSlow; ++j) {
              Copy(t1[static_cast<int>(blk[j]) * 64], uf[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
          }
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
            Cast(dxOut[i * W2 + W], t2[i * W], RoundMode::CAST_RINT, W);
          }
        } else {
          auto dIn = qD.DeQue<bfloat16_t>();
          Cast(dyf, dIn, RoundMode::CAST_NONE, curN);
          Sigmoid(sig, gf, curN);
          PipeBarrier<PIPE_V>();
          qD.FreeTensor(dIn);

          Mul(t1, gf, sig, curN);
          PipeBarrier<PIPE_V>();
          Cast(rndT2, t1, RoundMode::CAST_RINT, curN);
          PipeBarrier<PIPE_V>();
          Cast(t1, rndT2, RoundMode::CAST_NONE, curN);
          PipeBarrier<PIPE_V>();

          Mul(t2, dyf, t1, curN);   // t2 = du (kept until final store)
          PipeBarrier<PIPE_V>();
          Mul(t1, dyf, uf, curN);   // t1 = dy * u
          PipeBarrier<PIPE_V>();
          auto rndU = uf.ReinterpretCast<bfloat16_t>();
          Cast(rndU, t1, RoundMode::CAST_RINT, curN);
          PipeBarrier<PIPE_V>();
          Cast(dyf, rndU, RoundMode::CAST_NONE, curN);
          PipeBarrier<PIPE_V>();

          Muls(t1, sig, -1.0f, curN);
          PipeBarrier<PIPE_V>();
          Adds(t1, t1, 1.0f, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, gf, t1, curN);
          PipeBarrier<PIPE_V>();
          Adds(t1, t1, 1.0f, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, sig, t1, curN);
          PipeBarrier<PIPE_V>();
          Mul(t1, dyf, t1, curN);
          PipeBarrier<PIPE_V>();

          if (fullSlow) {
            Cast(rndU, t1, RoundMode::CAST_RINT, curN);
            PipeBarrier<PIPE_V>();
            Cast(t1, rndU, RoundMode::CAST_NONE, curN);
            PipeBarrier<PIPE_V>();
            Mul(t1, t1, slopeG, curN);
            PipeBarrier<PIPE_V>();
          } else {
            int k64 = totSlow * 64;
            for (int j = 0; j < totSlow; ++j) {
              Copy(uf[j * 64], t1[static_cast<int>(blk[j]) * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            Cast(rndU[4096], uf, RoundMode::CAST_RINT, k64);
            PipeBarrier<PIPE_V>();
            Cast(uf, rndU[4096], RoundMode::CAST_NONE, k64);
            PipeBarrier<PIPE_V>();
            Mul(uf, uf, slopeG, k64);
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < totSlow; ++j) {
              Copy(t1[static_cast<int>(blk[j]) * 64], uf[j * 64], 64, 1, CopyRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
          }

          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
            Cast(dxOut[i * W2 + W], t2[i * W], RoundMode::CAST_RINT, W);
          }
        }
      } else {
        // Rare path: anySlowU is true (|u| > 25)
        auto rnd = dxOut;
        if (anySlowG) {
          ApplyLimitValue(gf, t1, t2, rnd, 4.0f, 0.25f, curN);
        }
        ApplyLimitValue(uf, t1, t2, rnd, 25.0f, 0.04f, curN);

        if constexpr (FastFp32) {
          Sigmoid(sig, gf, curN);
          PipeBarrier<PIPE_V>();
          qD.FreeTensor(dInPre);
        } else {
          auto dIn = qD.DeQue<bfloat16_t>();
          Cast(dyf, dIn, RoundMode::CAST_NONE, curN);
          Sigmoid(sig, gf, curN);
          PipeBarrier<PIPE_V>();
          qD.FreeTensor(dIn);
        }

        Mul(t1, gf, sig, curN);
        PipeBarrier<PIPE_V>();
        Cast(rnd, t1, RoundMode::CAST_RINT, curN);
        PipeBarrier<PIPE_V>();
        Cast(t2, rnd, RoundMode::CAST_NONE, curN);
        PipeBarrier<PIPE_V>();

        Mul(t1, dyf, t2, curN);
        PipeBarrier<PIPE_V>();

        Mul(t2, dyf, uf, curN);
        PipeBarrier<PIPE_V>();
        auto rndU = uf.ReinterpretCast<bfloat16_t>();
        Cast(rndU, t2, RoundMode::CAST_RINT, curN);
        PipeBarrier<PIPE_V>();
        Cast(dyf, rndU, RoundMode::CAST_NONE, curN);
        PipeBarrier<PIPE_V>();

        Cast(rndU, t1, RoundMode::CAST_RINT, curN);
        PipeBarrier<PIPE_V>();
        Cast(t1, rndU, RoundMode::CAST_NONE, curN);
        PipeBarrier<PIPE_V>();

        auto tmpF = dxOut.ReinterpretCast<float>();
        for (int i = 0; i < curR; ++i) {
          Cast(uf[i * W], xIn[i * W2 + W], RoundMode::CAST_NONE, W);
        }
        PipeBarrier<PIPE_V>();
        ComputeLimitSlope(uf, t2, tmpF, 25.0f, 0.04f, curN);
        Mul(t1, t1, t2, curN);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < curR; ++i) {
          Cast(dxOut[i * W2 + W], t1[i * W], RoundMode::CAST_RINT, W);
        }
        PipeBarrier<PIPE_V>();

        Muls(t1, sig, -1.0f, curN);
        PipeBarrier<PIPE_V>();
        Adds(t1, t1, 1.0f, curN);
        PipeBarrier<PIPE_V>();
        Mul(t1, gf, t1, curN);
        PipeBarrier<PIPE_V>();
        Adds(t1, t1, 1.0f, curN);
        PipeBarrier<PIPE_V>();
        Mul(t1, sig, t1, curN);
        PipeBarrier<PIPE_V>();
        Mul(t1, dyf, t1, curN);
        PipeBarrier<PIPE_V>();

        if (!anySlowG) {
          qIn.FreeTensor(xIn);
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
          }
        } else {
          Cast(rndU, t1, RoundMode::CAST_RINT, curN);
          PipeBarrier<PIPE_V>();
          Cast(t1, rndU, RoundMode::CAST_NONE, curN);
          PipeBarrier<PIPE_V>();
          for (int i = 0; i < curR; ++i) {
            Cast(uf[i * W], xIn[i * W2], RoundMode::CAST_NONE, W);
          }
          PipeBarrier<PIPE_V>();
          qIn.FreeTensor(xIn);
          ComputeLimitSlope(uf, t2, dyf, 4.0f, 0.25f, curN);
          Mul(t1, t1, t2, curN);
          PipeBarrier<PIPE_V>();
          for (int i = 0; i < curR; ++i) {
            Cast(dxOut[i * W2], t1[i * W], RoundMode::CAST_RINT, W);
          }
        }
      }
      qOut.EnQue(dxOut);
    }
  }

  __aicore__ inline void CopyOut(int64_t tIdx) {
    int64_t r = rStart + tIdx * R;
    int curR = (r + R <= rEnd) ? R : static_cast<int>(rEnd - r);
    auto outT = qOut.DeQue<bfloat16_t>();
    if constexpr (Back) {
      DataCopy(dxG[r * W2], outT, curR * W2);
    } else {
      DataCopy(yG[r * W], outT, curR * W);
    }
    qOut.FreeTensor(outT);
  }

  __aicore__ inline void Process() {
    if (nTiles <= 0) return;
    CopyIn(0);
    for (int64_t t = 0; t < nTiles; ++t) {
      if (t + 1 < nTiles) CopyIn(t + 1);
      ComputeAndEnque(t);
      CopyOut(t);
    }
  }

 private:
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> qIn, qD;
  TQue<QuePosition::VECOUT, 2> qOut;
  TBuf<QuePosition::VECCALC> bufGf, bufUf, bufT1, bufT2, bufRed, bufSig, bufDy;
  GlobalTensor<bfloat16_t> xG, dG, yG, dxG;
  int64_t rStart, rEnd, nTiles;
};
}  // namespace PackedActivation
