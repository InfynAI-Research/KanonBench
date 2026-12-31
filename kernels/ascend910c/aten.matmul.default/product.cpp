#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
using namespace matmul;


template<bool TransA, bool TransB>
__aicore__ inline void product(GM_ADDR left, GM_ADDR right, GM_ADDR output, uint32_t batches, uint32_t pitch, uint32_t rows, uint32_t depth, uint32_t cols, uint32_t panelWidth) {
    using Left = MatmulType<TPosition::GM, CubeFormat::ND, float, TransA>;
    using Right = MatmulType<TPosition::GM, CubeFormat::ND, float, TransB>;
    using Result = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    TPipe pipe;
    TCubeTiling tile{};
    tile.M = rows; tile.N = cols; tile.Ka = depth; tile.Kb = depth;
    tile.singleCoreM = 64; tile.singleCoreN = panelWidth; tile.singleCoreK = depth;
    tile.baseM = 64; tile.baseN = panelWidth;
    constexpr uint32_t l0BufferElements = 32 * 1024 / sizeof(float);
    const uint32_t maxK = l0BufferElements / panelWidth;
    uint32_t blockK = 32;
    while (blockK < depth && blockK * 2 <= maxK) {
        blockK *= 2;
    }
    tile.baseK = blockK;
    tile.stepM = 1; tile.stepN = 1; tile.stepKa = 1; tile.stepKb = 1;
    tile.depthA1 = 2; tile.depthB1 = 2; tile.usedCoreNum = 1;
    tile.dbL0A = 2; tile.dbL0B = 2; tile.dbL0C = 1;
    AscendC::Matmul<Left, Right, Result> gemm;
    gemm.Init(&tile, &pipe);
    gemm.SetHF32(false);
    GlobalTensor<float> src, weights, dst;
    src.SetGlobalBuffer((__gm__ float*)left);
    weights.SetGlobalBuffer((__gm__ float*)right);
    dst.SetGlobalBuffer((__gm__ float*)output);
    uint32_t colTiles = 1 + (cols - 1) / panelWidth;
    uint32_t perBatch = ((rows + 63) / 64) * colTiles;
    for (uint32_t task = GetBlockIdx(); task < batches * perBatch; task += GetBlockNum()) {
        uint32_t batch = task / perBatch;
        uint32_t row = (task % perBatch / colTiles) * 64;
        uint32_t col = (task % colTiles) * panelWidth;
        gemm.SetOrgShape(rows, cols, depth);
        uint32_t validCols = cols - col < panelWidth ? cols - col : panelWidth;
        gemm.SetSingleShape(rows - row < 64 ? rows - row : 64, validCols, depth);
        gemm.SetTensorA(src[batch * pitch + (TransA ? row : row * depth)], TransA);
        gemm.SetTensorB(weights[batch * depth * cols + (TransB ? col * depth : col)], TransB);
        gemm.IterateAll(dst[(batch * rows + row) * cols + col]);
        gemm.End();
    }
}

extern "C" __global__ __aicore__ void panel_gemm(GM_ADDR left, GM_ADDR right, GM_ADDR output, uint32_t batch, uint32_t pitch, uint32_t rows, uint32_t depth, uint32_t cols, uint32_t transA, uint32_t transB, uint32_t panelWidth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (transA) product<true,false>(left,right,output,batch,pitch,rows,depth,cols,panelWidth);
    else if (transB) product<false,true>(left,right,output,batch,pitch,rows,depth,cols,panelWidth);
    else product<false,false>(left,right,output,batch,pitch,rows,depth,cols,panelWidth);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_product(void* stream, uint8_t* left, uint8_t* right, uint8_t* output, uint32_t batch, uint32_t pitch, uint32_t rows, uint32_t depth, uint32_t cols, uint32_t transA, uint32_t transB) {
    constexpr uint32_t coreCount = 24;
    constexpr uint32_t narrowWidth = 64;
    constexpr uint32_t wideWidth = 2 * narrowWidth;
    const uint32_t rowPanels = batch * (1 + (rows - 1) / 64);
    const uint32_t narrowTasks = rowPanels * (1 + (cols - 1) / narrowWidth);
    const uint32_t wideTasks = rowPanels * (1 + (cols - 1) / wideWidth);
    const bool mergeColumns = !transB && wideTasks >= coreCount && wideTasks < narrowTasks;
    const uint32_t panelWidth = mergeColumns ? wideWidth : narrowWidth;
    const uint32_t tasks = mergeColumns ? wideTasks : narrowTasks;
    panel_gemm<<<tasks < coreCount ? tasks : coreCount, nullptr, stream>>>(left,right,output,batch,pitch,rows,depth,cols,transA,transB,panelWidth);
}
#endif
