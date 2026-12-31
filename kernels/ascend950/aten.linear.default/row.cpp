#include "kernel_operator.h"
using namespace AscendC;
namespace {
using BF = bfloat16_t;
template<uint32_t Tile, uint32_t Panel, uint32_t Step>
class RowProduct {
static_assert(2 * Tile * Step * sizeof(BF) <= 65536);
static_assert(65536 + 2 * Tile * Panel * sizeof(BF) <= 524288);

    TQue<QuePosition::A1,1> inputL1;
    TQue<QuePosition::B1,2> weightL1;
    TQue<QuePosition::A2,1> inputL0;
    TQue<QuePosition::B2,2> weightL0;
    TQue<QuePosition::CO1,1> outputL0;
    GlobalTensor<BF> x, w, dst;
    uint32_t width;
    __aicore__ inline void fetch(uint32_t column, uint32_t k, uint32_t n) {
        auto panel = weightL1.AllocTensor<BF>();
        const uint32_t depth = width - k < Panel ? width - k : Panel;
        Nd2NzParams layout(1,n,depth,0,width,Tile,1,0);
        DataCopy(panel,w[uint64_t(column)*width+k],layout);
        weightL1.EnQue(panel);
    }
public:
    __aicore__ inline void run(TPipe &pipe, GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t columns,
                                uint32_t k, uint32_t quota, uint32_t extra) {
        const uint32_t id = GetBlockIdx();
        const uint32_t first = (id * quota + (id < extra ? id : extra))*16;
        const uint32_t count = (quota + (id < extra))*16;
        width = k;
        x.SetGlobalBuffer((__gm__ BF*)a);
        w.SetGlobalBuffer((__gm__ BF*)b);
        dst.SetGlobalBuffer((__gm__ BF*)y);
        if (uint64_t(columns)*width > (128ULL << 19))
            w.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        else w.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        // One compact input vector in L0A for the complete K traversal.
        pipe.InitBuffer(inputL1,1,width*2);
        pipe.InitBuffer(inputL0,1,width*2);
        pipe.InitBuffer(weightL1,2,Tile*Panel*2);
        pipe.InitBuffer(weightL0,2,Tile*Step*2);
        const uint32_t batch = count < 4096 ? count : 4096;
        pipe.InitBuffer(outputL0,1,batch*16*4);
        auto in = inputL1.AllocTensor<BF>();
        DataCopy(in,x,width);
        inputL1.EnQue(in);
        fetch(first,0,count<Tile?count:Tile);
        auto staged = inputL1.DeQue<BF>();
        auto act = inputL0.AllocTensor<BF>();
        LoadData2DParamsV2 layout(0,0,1,width / 256,1,1,false,0);
        LoadData(act,staged,layout);
        inputL1.FreeTensor(staged);
        inputL0.EnQue(act);
        auto left = inputL0.DeQue<BF>();
        for (uint32_t base=0; base<count; base+=batch) {
            const uint32_t size = count-base < batch ? count-base : batch;
            const uint32_t start = first+base;
            const uint32_t init = size < Tile ? size : Tile;
            auto partial=outputL0.AllocTensor<float>();
            if (base) fetch(start,0,init);
            for (uint32_t offset=0;offset<width;offset+=Panel) {
                const uint32_t depth=width-offset < Panel ? width-offset : Panel;
                for (uint32_t col=0;col<size;col+=Tile) {
                    const uint32_t next=col+Tile;
                    if (next<size) fetch(start+next,offset,size-next<Tile?size-next:Tile);
                    else if (offset+Panel<width) fetch(start,offset+Panel,init);
                    const uint32_t n=size-col<Tile?size-col:Tile;
                    auto panel=weightL1.DeQue<BF>();
                    for (uint32_t pos=0;pos<depth;pos+=Step) {
                        const uint32_t step=depth-pos<Step?depth-pos:Step;
                        auto frag=weightL0.AllocTensor<BF>();
                        LoadData2DParamsV2 block(0,pos/16,n/16,step/16,Tile/16,n/16,false,0);
                        LoadData(frag,panel,block);
                        weightL0.EnQue(frag);
                        auto right=weightL0.DeQue<BF>();
                        MmadParams mm;
                        mm.m=1;
                        mm.n=n;
                        mm.k=step;
                        mm.cmatrixInitVal=(offset==0 && pos==0);
                        Mmad(partial[col*16],left[offset+pos],right,mm);
                        weightL0.FreeTensor(right);
                    }
                    weightL1.FreeTensor(panel);
                }
            }
            outputL0.EnQue(partial);
            auto ready=outputL0.DeQue<float>();
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> out(size,1,16,columns);
            out.quantPre=QuantMode_t::F322BF16;
            Fixpipe(dst[start],ready,out);
            outputL0.FreeTensor(ready);
        }
        inputL0.FreeTensor(left);
    }
};
}
extern "C" __global__ __aicore__ void single_row(GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t n,
                                                 uint32_t k, uint32_t quota, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TPipe pipe;
    // For short output stripes, avoid large, partially filled N panels.
    if (quota + (extra != 0) <= 16) {
        RowProduct<16,4096,1024> kernel;
        kernel.run(pipe,a,b,y,n,k,quota,extra);
    } else {
        RowProduct<64,1024,256> kernel;
        kernel.run(pipe,a,b,y,n,k,quota,extra);
    }
}
