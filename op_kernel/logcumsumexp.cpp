#include "kernel_operator.h"
#include <algorithm>
#include <cstdint>
#include <type_traits>

using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;  // 2 means enable double buffer mode.

template <typename T> class KernelLogcumsumexp {
public:
  __aicore__ inline KernelLogcumsumexp() {}
  __aicore__ inline void Init(GM_ADDR input, GM_ADDR out,
                              int32_t dim, int32_t size, int32_t input_ndarray[],
                              int32_t input_dimensional, int32_t tileDataMaxNum) {
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

    this->input_dimensional = input_dimensional;
    this->tileDataMaxNum = tileDataMaxNum;

    for (int i = 0; i < input_dimensional; i++) {
      this->input_ndarray[i] = input_ndarray[i];
    }

    this->size = size;

    this->dim = dim;
    if (this->dim < 0)
      this->dim += this->input_dimensional;

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(input), size + 32);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_OUT *>(out), size + 32);

    int32_t cycles = 1;
    int32_t interval = 1;
    int32_t loopCount = 1;

    for (int32_t i = 0; i < this->dim; i++) {
      loopCount *= this->input_ndarray[i];
    }

    cycles = this->input_ndarray[this->dim];

    for (int32_t i = this->dim + 1; i < this->input_dimensional; i++) {
      interval *= this->input_ndarray[i];
    }

    const uint32_t BLOCK_SIZE = 32;
    uint32_t alignNum = BLOCK_SIZE/sizeof(T);

    this->cycles = cycles;
    this->interval = interval;
    this->intervalPad = ((interval + alignNum - 1) / alignNum) * alignNum;;
    this->loopCount = loopCount;

    this->circulate = interval > 0 ? interval / tileDataMaxNum : 0;
    if (tileDataMaxNum != 0) {
      this->lastHoleData = interval % tileDataMaxNum;
    } else {
      // Handle the case where tileDataMaxNum is 0, for example:
      this->lastHoleData = 0; // or any other appropriate action
    }
    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataMaxNum * sizeof(DTYPE_INPUT));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, tileDataMaxNum * sizeof(DTYPE_OUT));
    if constexpr (std::is_same_v<T, bfloat16_t>){
      pipe.InitBuffer(tmpX, tileDataMaxNum * sizeof(float));
      pipe.InitBuffer(tmpY, tileDataMaxNum * sizeof(float));
      pipe.InitBuffer(QueueTemp, tileDataMaxNum * sizeof(float));
    }else{
      pipe.InitBuffer(QueueTemp, tileDataMaxNum * sizeof(DTYPE_INPUT));
    }
  }

  __aicore__ inline void Process() {
    using K = std::conditional_t<std::is_same_v<T, bfloat16_t>, float, T>;

    LocalTensor<K> temp1 = QueueTemp.Get<K>();

    int32_t maxLength = tileDataMaxNum/intervalPad;
    if (maxLength < 1)
      maxLength = 1;
    if (interval<=tileDataMaxNum)
    for (int32_t z = 0; z < loopCount; z++) {

      for (int32_t i = 0; i < cycles; i += maxLength) {
        int32_t length = cycles-i>maxLength?maxLength:cycles-i;
        CopyIn(z, i, length);
        Compute(z, i, length, temp1);
        CopyOut(z, i, length);
      }
    }
    else
    for (int32_t z = 0; z < loopCount; z++) {

      for (int32_t jBlock = 0; jBlock < interval; jBlock += tileDataMaxNum){
        int32_t blockLength = interval-jBlock >tileDataMaxNum?tileDataMaxNum:interval-jBlock;
        for (int32_t i = 0; i < cycles; i += 1) {
          CopyInBlock(z, i, jBlock, blockLength);
          ComputeBlock(z, i, jBlock, blockLength, temp1);
          CopyOutBlock(z, i, jBlock, blockLength);
        }
      }
    }

  }

private:
  __aicore__ inline void CopyInBlock(int32_t z, int32_t i, int32_t jBlock, int32_t blockLength) {
    LocalTensor<DTYPE_INPUT> xLocal = inQueueX.AllocTensor<DTYPE_INPUT>();
    if constexpr (true){
      AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
      AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(blockLength*sizeof(DTYPE_INPUT)), 0, 0, 0};
      DataCopyPad(xLocal, xGm[z * cycles * interval + i * interval + jBlock], copyParams, padParams);
    }else{
      DataCopy(
        xLocal,
        xGm[z * cycles * interval + i * interval + jBlock],
        blockLength);
    }
    inQueueX.EnQue(xLocal);
  }

  __aicore__ inline void CopyOutBlock(int32_t z, int32_t i, int32_t jBlock, int32_t blockLength) {
    LocalTensor<DTYPE_OUT> yLocal = outQueueY.DeQue<DTYPE_OUT>();
    if constexpr(true){
      AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(blockLength*sizeof(DTYPE_OUT)), 0, 0, 0};
      DataCopyPad(yGm[z * cycles * interval + i * interval + jBlock], yLocal, copyParams);
    }else{
      DataCopy(
        yGm[z * cycles * interval + i * interval + jBlock],
        yLocal, 
        blockLength);
    }
    outQueueY.FreeTensor(yLocal);
  }

  __aicore__ inline void ComputeBlock(int32_t z, int32_t i, int32_t jBlock, int32_t blockLength,
                                 LocalTensor<std::conditional_t<std::is_same_v<T, bfloat16_t>, float, T>> temp1) {
    LocalTensor<DTYPE_INPUT> xLocal = inQueueX.DeQue<DTYPE_INPUT>();
    LocalTensor<DTYPE_OUT> yLocal = outQueueY.AllocTensor<DTYPE_OUT>();
    if (i == 0) {
      Duplicate(temp1, static_cast<std::conditional_t<std::is_same_v<T, bfloat16_t>, float, T>>(0), blockLength);
    }

    if constexpr (std::is_same_v<T, bfloat16_t>){
      LocalTensor<float> xTemp = tmpX.Get<float>();
      LocalTensor<float> yTemp = tmpY.Get<float>();
      Cast(xTemp, xLocal, RoundMode::CAST_NONE, blockLength);
      Cast(yTemp, temp1, RoundMode::CAST_NONE, blockLength);

      Exp(xTemp, xTemp, blockLength);
      // y_i <- temp1 + x_i
      Add(yTemp, temp1, xTemp, blockLength);
      // temp1 <- y
      DataCopy(temp1, yTemp, blockLength);
      Log(yTemp, yTemp, blockLength);

      Cast(yLocal, yTemp, RoundMode::CAST_RINT, blockLength);
      tmpX.FreeTensor(xTemp);
      tmpY.FreeTensor(yTemp);
    }else{

      Exp(xLocal, xLocal, blockLength);
      // y_i <- temp1 + x_i
      Add(yLocal, temp1, xLocal, blockLength);
      // temp1 <- y
      DataCopy(temp1, yLocal, blockLength);
      Log(yLocal, yLocal, blockLength);
    }

    outQueueY.EnQue<DTYPE_OUT>(yLocal);
    inQueueX.FreeTensor(xLocal);
  }

  __aicore__ inline void CopyIn(int32_t z, int32_t i, int32_t length) {
    LocalTensor<DTYPE_INPUT> xLocal = inQueueX.AllocTensor<DTYPE_INPUT>();
    if constexpr (true){
      AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
      AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(length), static_cast<uint32_t>(this->interval*sizeof(DTYPE_INPUT)), 0, 0, 0};
      DataCopyPad(xLocal, xGm[z * cycles * interval + i * interval], copyParams, padParams);
    }else{
      DataCopy(
        xLocal,
        xGm[z * cycles * interval + i * interval],
        length*this->interval);
    }
    inQueueX.EnQue(xLocal);
  }

  __aicore__ inline void CopyOut(int32_t z, int32_t i, int32_t length) {
    LocalTensor<DTYPE_OUT> yLocal = outQueueY.DeQue<DTYPE_OUT>();
    if constexpr(true){
      AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(length), static_cast<uint32_t>(this->interval*sizeof(DTYPE_OUT)), 0, 0, 0};
      DataCopyPad(yGm[z * cycles * interval + i * interval], yLocal, copyParams);
    }else{
      DataCopy(
        yGm[z * cycles * interval + i * interval],
        yLocal, 
        length*this->interval);
    }
    outQueueY.FreeTensor(yLocal);
  }

  __aicore__ inline void Compute(int32_t z, int32_t i, int32_t length,
                                 LocalTensor<std::conditional_t<std::is_same_v<T, bfloat16_t>, float, T>> temp1) {
    LocalTensor<DTYPE_INPUT> xLocal = inQueueX.DeQue<DTYPE_INPUT>();
    LocalTensor<DTYPE_OUT> yLocal = outQueueY.AllocTensor<DTYPE_OUT>();
    if (i == 0) {
      Duplicate(temp1, static_cast<std::conditional_t<std::is_same_v<T, bfloat16_t>, float, T>>(0), this->intervalPad);
    }

    if constexpr (std::is_same_v<T, bfloat16_t>){
      LocalTensor<float> xTemp = tmpX.Get<float>();
      LocalTensor<float> yTemp = tmpY.Get<float>();
      Cast(xTemp, xLocal, RoundMode::CAST_NONE, length*this->intervalPad);
      Cast(yTemp, temp1, RoundMode::CAST_NONE, this->intervalPad);

      Exp(xTemp, xTemp, length*this->intervalPad);
      // y_i <- temp1 + x_i
      Add(yTemp, temp1, xTemp, this->intervalPad);
      for(int32_t k=0;k<length-1;k++){
        // y_{k+1} <- y_k + x_{k+1}
        Add(yTemp[this->intervalPad*(k+1)], yTemp[this->intervalPad*k], xTemp[this->intervalPad*(k+1)], this->intervalPad);
        Log(yTemp[this->intervalPad*k], yTemp[this->intervalPad*k], this->intervalPad);
      }
      // temp1 <- y
      DataCopy(temp1, yTemp[this->intervalPad*(length-1)], this->intervalPad);
      Log(yTemp[this->intervalPad*(length-1)], yTemp[this->intervalPad*(length-1)], this->intervalPad);

      Cast(yLocal, yTemp, RoundMode::CAST_RINT, length*this->intervalPad);
      tmpX.FreeTensor(xTemp);
      tmpY.FreeTensor(yTemp);
    }else{

      Exp(xLocal, xLocal, length*this->intervalPad);
      // y_i <- temp1 + x_i
      Add(yLocal, temp1, xLocal, this->intervalPad);
      for(int32_t k=0;k<length-1;k++){
        // y_{k+1} <- y_k + x_{k+1}
        Add(yLocal[this->intervalPad*(k+1)], yLocal[this->intervalPad*k], xLocal[this->intervalPad*(k+1)], this->intervalPad);
        Log(yLocal[this->intervalPad*k], yLocal[this->intervalPad*k], this->intervalPad);
      }
      // temp1 <- y
      DataCopy(temp1, yLocal[this->intervalPad*(length-1)], this->intervalPad);
      Log(yLocal[this->intervalPad*(length-1)], yLocal[this->intervalPad*(length-1)], this->intervalPad);
    }

    outQueueY.EnQue<DTYPE_OUT>(yLocal);
    inQueueX.FreeTensor(xLocal);
  }

private:
  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
  TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
  TBuf<QuePosition::VECCALC> QueueTemp;
  TBuf<QuePosition::VECCALC> tmpX;
  TBuf<QuePosition::VECCALC> tmpY;

  GlobalTensor<DTYPE_INPUT> xGm;
  GlobalTensor<DTYPE_OUT> yGm;

  int32_t input_ndarray[10];
  int32_t input_dimensional;
  int32_t dim;
  int32_t size;

  int32_t cycles;
  int32_t interval;
  int32_t intervalPad;
  int32_t loopCount;

  int32_t tileDataMaxNum;

  int32_t circulate;
  int32_t lastHoleData;
};

extern "C" __global__ __aicore__ void logcumsumexp(GM_ADDR input,
                                                   GM_ADDR out,
                                                   GM_ADDR workspace,
                                                   GM_ADDR tiling) {
  GET_TILING_DATA(tiling_data, tiling);
  // TODO: user kernel impl
  KernelLogcumsumexp<DTYPE_INPUT> op;
  op.Init(input, out, tiling_data.dim, tiling_data.size, tiling_data.input_ndarray,
          tiling_data.input_dimensional, tiling_data.tileDataMaxNum);
  op.Process();
}
