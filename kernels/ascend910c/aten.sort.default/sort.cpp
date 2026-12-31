#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline int smaller(int left, int right) { return left < right ? left : right; }
__aicore__ inline bool before(int64_t left, int64_t right, int desc) { return desc ? left > right : left < right; }
struct PartitionPairs {
    GlobalTensor<int64_t> keys, ids;
    int desc;
    __aicore__ inline bool lessAt(int left,int right) {return before(keys.GetValue(left),keys.GetValue(right),desc);}
    __aicore__ inline void exchange(int left,int right) {
        int64_t key=keys.GetValue(left),id=ids.GetValue(left);
        keys.SetValue(left,keys.GetValue(right));ids.SetValue(left,ids.GetValue(right));keys.SetValue(right,key);ids.SetValue(right,id);
    }
    __aicore__ inline void sift(int base,int size,int root,int64_t key,int64_t id) {
        int hole=root;
        while(2*hole+1<size){int child=2*hole+1; if(child+1<size && !lessAt(base+child+1,base+child)) ++child; keys.SetValue(base+hole,keys.GetValue(base+child));ids.SetValue(base+hole,ids.GetValue(base+child));hole=child;}
        while(hole>root){int parent=(hole-1)/2;if(!before(keys.GetValue(base+parent),key,desc))break;keys.SetValue(base+hole,keys.GetValue(base+parent));ids.SetValue(base+hole,ids.GetValue(base+parent));hole=parent;}
        keys.SetValue(base+hole,key);ids.SetValue(base+hole,id);
    }
    __aicore__ inline void heap(int base,int end) {
        int size=end-base;for(int root=size/2-1;root>=0;--root)sift(base,size,root,keys.GetValue(base+root),ids.GetValue(base+root));
        for(int last=end-1;last>base;--last){int64_t key=keys.GetValue(last),id=ids.GetValue(last);keys.SetValue(last,keys.GetValue(base));ids.SetValue(last,ids.GetValue(base));sift(base,last-base,0,key,id);}
    }
    template<bool cacheStops=false>
    __aicore__ inline int split(int start,int end) {
        int first=start+1,middle=start+(end-start)/2,last=end-1;
        int pivot=lessAt(first,middle)?(lessAt(middle,last)?middle:(lessAt(first,last)?last:first)):(lessAt(first,last)?first:(lessAt(middle,last)?last:middle));
        exchange(start,pivot);int64_t key=keys.GetValue(start);int left=first,right=last;
        if constexpr(cacheStops){
            while(true){
                int64_t leftKey=keys.GetValue(left);
                while(before(leftKey,key,desc))leftKey=keys.GetValue(++left);
                int64_t rightKey=keys.GetValue(right);
                while(before(key,rightKey,desc))rightKey=keys.GetValue(--right);
                if(left>=right)return left;
                int64_t leftId=ids.GetValue(left),rightId=ids.GetValue(right);
                keys.SetValue(left,rightKey);ids.SetValue(left,rightId);
                keys.SetValue(right,leftKey);ids.SetValue(right,leftId);
                ++left;--right;
            }
        }else{
            while(true){while(before(keys.GetValue(left),key,desc))++left;while(before(key,keys.GetValue(right),desc))--right;if(left>=right)return left;exchange(left++,right--);}
        }
    }
};
constexpr int frontierCap=16;
constexpr int leafCapacity=16;
extern "C" __global__ __aicore__ void initializePairs(GM_ADDR src,GM_ADDR vals,GM_ADDR inds,int count){
    GlobalTensor<int64_t> input,keys,ids;
    input.SetGlobalBuffer((__gm__ int64_t*)src);keys.SetGlobalBuffer((__gm__ int64_t*)vals);ids.SetGlobalBuffer((__gm__ int64_t*)inds);
    constexpr int perLine=64/sizeof(int64_t);
    int lines=(count+perLine-1)/perLine,blocks=GetBlockNum(),block=GetBlockIdx();
    int share=lines/blocks,extra=lines%blocks;
    int firstLine=block*share+smaller(block,extra);
    int end=smaller(count,(firstLine+share+(block<extra))*perLine);
    constexpr int batch=512;
    TPipe pipe;TBuf<TPosition::VECCALC> buffer;pipe.InitBuffer(buffer,2*batch*sizeof(int64_t));
    auto local=buffer.Get<int64_t>();
    for(int start=firstLine*perLine;start<end;start+=batch){
        int length=smaller(batch,end-start);
        DataCopyExtParams copy{1,(uint32_t)(length*sizeof(int64_t)),0,0,0};
        DataCopyPad(local,input[start],copy,DataCopyPadExtParams<int64_t>{false,0,0,0});
        for(int offset=0;offset<length;++offset)local.SetValue(batch+offset,start+offset);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(keys[start],local,copy);DataCopyPad(ids[start],local[batch],copy);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}
constexpr int fanout=4;
constexpr int rootBlocks=48;
struct RootLists {
    GlobalTensor<int64_t> input;
    GlobalTensor<int32_t> meta,left,right;
    int span,blocks,block,begin,end,pivot;
    int64_t key;
    __aicore__ inline void init(GM_ADDR src,GM_ADDR tasks,int count,int desc){
        input.SetGlobalBuffer((__gm__ int64_t*)src);
        blocks=GetBlockNum();block=GetBlockIdx();span=((count+16*blocks-1)/(16*blocks))*16;
        begin=block*span;end=smaller(begin+span,count);
        auto base=(__gm__ int32_t*)tasks+80;meta.SetGlobalBuffer(base);
        left.SetGlobalBuffer(base+16*blocks);right.SetGlobalBuffer(base+16*blocks+blocks*span);
        int middle=count/2,last=count-1;int64_t firstKey=input.GetValue(1),middleKey=input.GetValue(middle),lastKey=input.GetValue(last);
        pivot=before(firstKey,middleKey,desc)?(before(middleKey,lastKey,desc)?middle:(before(firstKey,lastKey,desc)?last:1)):(before(firstKey,lastKey,desc)?1:(before(middleKey,lastKey,desc)?last:middle));
        key=input.GetValue(pivot);
    }
    __aicore__ inline int source(int pos){return pos==0?pivot:(pos==pivot?0:pos);}
    __aicore__ inline int locate(GlobalTensor<int32_t>& list,int* prefix,int rank){
        int low=0,high=blocks;while(low+1<high){int mid=(low+high)/2;if(prefix[mid]<=rank)low=mid;else high=mid;}
        return list.GetValue(low*span+rank-prefix[low]);
    }
    __aicore__ inline int locateDescending(GlobalTensor<int32_t>& list,int* prefix,int rank,int& owner){
        if(owner<0){
            int low=0,high=blocks;
            while(low+1<high){
                int mid=(low+high)/2;
                if(prefix[mid]<=rank)low=mid;else high=mid;
            }
            owner=low;
        }else{
            while(owner>0 && prefix[owner]>rank)--owner;
        }
        return list.GetValue(owner*span+(rank-prefix[owner]));
    }
};
extern "C" __global__ __aicore__ void rootStops(GM_ADDR src,GM_ADDR tasks,int count,int desc){
    RootLists lists;lists.init(src,tasks,count,desc);int nl=0,nr=0;
    for(int pos=lists.begin;pos<lists.end;++pos){
        if(pos==0)continue;int64_t value=lists.input.GetValue(lists.source(pos));
        if(!before(value,lists.key,desc))lists.left.SetValue(lists.begin+nl++,pos);
        if(!before(lists.key,value,desc))lists.right.SetValue(lists.begin+nr++,pos);
    }
    lists.meta.SetValue(16*lists.block,nl);lists.meta.SetValue(16*lists.block+1,nr);
    DataCacheCleanAndInvalid<int32_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(lists.meta);
}
extern "C" __global__ __aicore__ void rootPairs(GM_ADDR src,GM_ADDR vals,GM_ADDR inds,GM_ADDR tasks,int count,int desc){
    RootLists lists;lists.init(src,tasks,count,desc);int lp[rootBlocks+1],rp[rootBlocks+1];lp[0]=rp[0]=0;
    for(int idx=0;idx<lists.blocks;++idx){lp[idx+1]=lp[idx]+lists.meta.GetValue(16*idx);rp[idx+1]=rp[idx]+lists.meta.GetValue(16*idx+1);}
    int totalLeft=lp[lists.blocks],totalRight=rp[lists.blocks],low=0,high=smaller(totalLeft,totalRight);
    while(low<high){int mid=(low+high)/2;if(lists.locate(lists.left,lp,mid)<lists.locate(lists.right,rp,totalRight-1-mid))low=mid+1;else high=mid;}
    int swaps=low;
    if(lists.block==0){int cut=swaps<totalLeft?lists.locate(lists.left,lp,swaps):count;
        if(swaps)cut=smaller(cut,lists.locate(lists.right,rp,totalRight-swaps));
        GlobalTensor<int32_t> table;table.SetGlobalBuffer((__gm__ int32_t*)tasks);table.SetValue(0,cut);}
    GlobalTensor<int64_t> keys,ids;keys.SetGlobalBuffer((__gm__ int64_t*)vals);ids.SetGlobalBuffer((__gm__ int64_t*)inds);
    int lr=lp[lists.block],rr=totalRight-1-rp[lists.block];
    int rightOwner=-1,leftOwner=-1;
    for(int pos=lists.begin;pos<lists.end;++pos){int from=lists.source(pos);int64_t value=lists.input.GetValue(from);int other=pos;
        if(pos && !before(value,lists.key,desc)){if(lr<swaps)other=lists.locateDescending(lists.right,rp,totalRight-1-lr,rightOwner);++lr;}
        if(pos && !before(lists.key,value,desc)){if(rr<swaps)other=lists.locateDescending(lists.left,lp,rr,leftOwner);--rr;}
        if(other!=pos){from=lists.source(other);value=lists.input.GetValue(from);}
        keys.SetValue(pos,value);ids.SetValue(pos,from);
    }
    DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(keys);
}
struct ChildLists {
    RootLists lists;
    GlobalTensor<int32_t> table;
    int first,last,cut,offset;
    __aicore__ inline void init(GM_ADDR vals,GM_ADDR tasks,int count,int desc){
        table.SetGlobalBuffer((__gm__ int32_t*)tasks);
        cut=table.GetValue(0);
        first=cut>=count-cut?0:cut;
        last=first?count:cut;
        offset=first&7;
        lists.init(vals+first*sizeof(int64_t),tasks,last-first,desc);
    }
};
extern "C" __global__ __aicore__ void childStops(GM_ADDR vals,GM_ADDR tasks,int count,int desc){
    ChildLists child;child.init(vals,tasks,count,desc);
    RootLists &lists=child.lists;
    int nl=0,nr=0;
    for(int pos=lists.begin;pos<lists.end;++pos){
        if(pos==0)continue;
        int64_t value=lists.input.GetValue(lists.source(pos));
        if(!before(value,lists.key,desc))lists.left.SetValue(lists.begin+nl++,pos);
        if(!before(lists.key,value,desc))lists.right.SetValue(lists.begin+nr++,pos);
    }
    lists.meta.SetValue(16*lists.block,nl);lists.meta.SetValue(16*lists.block+1,nr);
    DataCacheCleanAndInvalid<int32_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(lists.meta);
}
extern "C" __global__ __aicore__ void childPairs(GM_ADDR vals,GM_ADDR inds,GM_ADDR scratch,GM_ADDR tasks,int count,int desc){
    ChildLists child;child.init(vals,tasks,count,desc);
    RootLists &lists=child.lists;
    int lp[rootBlocks+1],rp[rootBlocks+1];lp[0]=rp[0]=0;
    for(int idx=0;idx<lists.blocks;++idx){
        lp[idx+1]=lp[idx]+lists.meta.GetValue(16*idx);
        rp[idx+1]=rp[idx]+lists.meta.GetValue(16*idx+1);
    }
    int totalLeft=lp[lists.blocks],totalRight=rp[lists.blocks],low=0,high=smaller(totalLeft,totalRight);
    while(low<high){
        int mid=(low+high)/2;
        if(lists.locate(lists.left,lp,mid)<lists.locate(lists.right,rp,totalRight-1-mid))low=mid+1;else high=mid;
    }
    int swaps=low;
    if(lists.block==0){
        int split=swaps<totalLeft?lists.locate(lists.left,lp,swaps):child.last-child.first;
        if(swaps)split=smaller(split,lists.locate(lists.right,rp,totalRight-swaps));
        child.table.SetValue(16,child.first+split);
    }
    int pitch=((count+7)&~7)+8*frontierCap;
    GlobalTensor<int64_t> keys,ids,input,preparedIds;
    keys.SetGlobalBuffer((__gm__ int64_t*)scratch);ids.SetGlobalBuffer((__gm__ int64_t*)scratch+pitch);
    input.SetGlobalBuffer((__gm__ int64_t*)vals);preparedIds.SetGlobalBuffer((__gm__ int64_t*)inds);
    int begin=lists.begin,end=lists.end;
    int lr=lp[lists.block],rr=totalRight-1-rp[lists.block];
    if(child.offset){
        if(begin>0 && begin<child.last-child.first){
            int aligned=begin-child.offset;
            for(int pos=aligned;pos<begin;++pos){
                int64_t value=lists.input.GetValue(lists.source(pos));
                if(!before(value,lists.key,desc))--lr;
                if(!before(lists.key,value,desc))++rr;
            }
            begin=aligned;
        }
        if(end<child.last-child.first)end-=child.offset;
    }
    int rightOwner=-1,leftOwner=-1;
    for(int pos=begin;pos<end;++pos){
        int from=lists.source(pos),other=pos;int64_t value=lists.input.GetValue(from);
        if(pos && !before(value,lists.key,desc)){if(lr<swaps)other=lists.locateDescending(lists.right,rp,totalRight-1-lr,rightOwner);++lr;}
        if(pos && !before(lists.key,value,desc)){if(rr<swaps)other=lists.locateDescending(lists.left,lp,rr,leftOwner);--rr;}
        if(other!=pos){from=lists.source(other);value=lists.input.GetValue(from);}
        keys.SetValue(child.first+pos,value);ids.SetValue(child.first+pos,preparedIds.GetValue(child.first+from));
    }
    int siblingFirst=child.first?0:child.cut,siblingLast=child.first?child.cut:count;
    int alignedFirst=(siblingFirst+7)&~7,alignedLast=siblingLast&~7;
    int lines=alignedLast>alignedFirst?(alignedLast-alignedFirst)/8:0;
    int copyBegin=alignedFirst+8*(int64_t(lines)*lists.block/lists.blocks);
    int copyEnd=alignedFirst+8*(int64_t(lines)*(lists.block+1)/lists.blocks);
    for(int pos=copyBegin;pos<copyEnd;++pos){
        keys.SetValue(pos,input.GetValue(pos));ids.SetValue(pos,preparedIds.GetValue(pos));
    }
    if(child.first && lists.block==0){
        for(int pos=alignedLast;pos<siblingLast;++pos){
            keys.SetValue(pos,input.GetValue(pos));ids.SetValue(pos,preparedIds.GetValue(pos));
        }
    }
    if(!child.first && lists.begin<child.last && lists.end==child.last){
        for(int pos=siblingFirst;pos<smaller(alignedFirst,siblingLast);++pos){
            keys.SetValue(pos,input.GetValue(pos));ids.SetValue(pos,preparedIds.GetValue(pos));
        }
        for(int pos=alignedLast>alignedFirst?alignedLast:alignedFirst;pos<siblingLast;++pos){
            keys.SetValue(pos,input.GetValue(pos));ids.SetValue(pos,preparedIds.GetValue(pos));
        }
    }
    DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(keys);
}
__aicore__ inline int grow(PartitionPairs &pairs,int first,int last,int depth,int *bounds,int *budget,int prior=0,int childCut=0){
    bounds[0]=first;bounds[1]=last;budget[0]=depth;int used=1;
    if(prior){bounds[1]=prior;bounds[2]=last;budget[0]=budget[1]=depth-1;used=2;}
    if(childCut){
        bool splitLeft=prior>=last-prior;
        bounds[1]=splitLeft?childCut:prior;bounds[2]=splitLeft?prior:childCut;bounds[3]=last;
        budget[0]=splitLeft?depth-2:depth-1;budget[1]=depth-2;budget[2]=splitLeft?depth-1:depth-2;used=3;
    }
    while(used<fanout){
        int largest=leafCapacity,slot=-1;
        for(int pos=0;pos<used;++pos){int length=bounds[pos+1]-bounds[pos];if(budget[pos]>0 && length>largest){largest=length;slot=pos;}}
        if(slot<0)break;
        int cut=pairs.split(bounds[slot],bounds[slot+1]);
        for(int pos=used;pos>slot;--pos){bounds[pos+1]=bounds[pos];if(pos<used)budget[pos+1]=budget[pos];}
        bounds[slot+1]=cut;--budget[slot];budget[slot+1]=budget[slot];++used;
    }
    return used;
}
extern "C" __global__ __aicore__ void tieFrontier(GM_ADDR vals,GM_ADDR inds,GM_ADDR tasks,int count,int desc){
    PartitionPairs pairs;pairs.keys.SetGlobalBuffer((__gm__ int64_t*)vals);pairs.ids.SetGlobalBuffer((__gm__ int64_t*)inds);pairs.desc=desc;
    int depth=0;for(int len=count;len>1;len>>=1)depth+=2;
    GlobalTensor<int32_t> root;root.SetGlobalBuffer((__gm__ int32_t*)tasks);
    int childCut=count>2*leafCapacity?root.GetValue(16):0;
    int bounds[fanout+1],budget[fanout];int used=grow(pairs,0,count,depth,bounds,budget,count>leafCapacity?root.GetValue(0):0,childCut);
    GlobalTensor<int32_t> table;table.SetGlobalBuffer((__gm__ int32_t*)tasks+4*frontierCap);
    int group=0,groupStart=0;
    for(int pos=0;pos<fanout;++pos){
        table.SetValue(4*pos+3,pos<used?group:-1);
        if(pos>=used)continue;
        table.SetValue(4*pos,bounds[pos]);table.SetValue(4*pos+1,bounds[pos+1]);table.SetValue(4*pos+2,budget[pos]);
        if(bounds[pos+1]-groupStart>=8){++group;groupStart=bounds[pos+1];}
    }
    DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(pairs.keys);
}
__aicore__ inline int sliceStart(int first,int slot){return (first & ~7)+8*slot;}
__aicore__ inline int slicePitch(int count){return ((count+7)&~7)+8*frontierCap;}
extern "C" __global__ __aicore__ void growSeeds(GM_ADDR scratch,GM_ADDR tasks,int count,int desc){
    GlobalTensor<int32_t> table;table.SetGlobalBuffer((__gm__ int32_t*)tasks);
    int seed=GetBlockIdx(),record=4*(frontierCap+seed),group=table.GetValue(record+3);
    int first=group>=0?table.GetValue(record):0;
    int start=sliceStart(first,seed),pitch=slicePitch(count);
    auto staged=(__gm__ int64_t*)scratch+2LL*pitch+start;
    PartitionPairs pairs;pairs.keys.SetGlobalBuffer(staged);pairs.ids.SetGlobalBuffer(staged+pitch);pairs.desc=desc;
    int bounds[fanout+1],budget[fanout],used=0;
    if(group>=0)used=grow(pairs,0,table.GetValue(record+1)-first,table.GetValue(record+2),bounds,budget);
    for(int pos=0;pos<fanout;++pos){int base=4*(fanout*seed+pos);
        table.SetValue(base,pos<used?first+bounds[pos]:0);table.SetValue(base+1,pos<used?first+bounds[pos+1]:0);
        table.SetValue(base+2,pos<used?budget[pos]:0);table.SetValue(base+3,pos<used?0:-1);
    }
    DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(pairs.keys);
}
extern "C" __global__ __aicore__ void moveRanges(GM_ADDR vals,GM_ADDR inds,GM_ADDR scratch,GM_ADDR tasks,int count,int mode){
    bool gather=mode==1,stage=mode==2;
    int pitch=slicePitch(count);
    auto staged=(__gm__ int64_t*)scratch+2LL*pitch;
    GlobalTensor<int64_t> keys,ids,packedKeys,packedIds;
    keys.SetGlobalBuffer((__gm__ int64_t*)vals);ids.SetGlobalBuffer((__gm__ int64_t*)inds);
    auto packed=stage?staged:(__gm__ int64_t*)scratch;
    packedKeys.SetGlobalBuffer(packed);packedIds.SetGlobalBuffer(packed+pitch);
    GlobalTensor<int32_t> table;table.SetGlobalBuffer((__gm__ int32_t*)tasks+(stage?4*frontierCap:0));
    int block=GetBlockIdx(),blocks=GetBlockNum(),lines=(count+7)/8;
    int share=lines/blocks,extra=lines%blocks;
    int begin=8*(share*block+smaller(block,extra)),end=smaller(count,begin+8*(share+(block<extra)));
    constexpr int batch=1024;TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf,2*batch*sizeof(int64_t));auto local=buf.Get<int64_t>();
    for(int slot=gather?0:block;slot<(gather?frontierCap:block+1);++slot){
        if(table.GetValue(4*slot+3)<0)continue;
        int first=table.GetValue(4*slot),last=table.GetValue(4*slot+1),offset=sliceStart(first,slot)-first;
        int sourceOffset=0;
        if(!gather && !stage){
            int seed=slot/fanout,seedFirst=table.GetValue(4*(frontierCap+seed));
            sourceOffset=sliceStart(seedFirst,seed)-seedFirst;
            keys.SetGlobalBuffer(staged);ids.SetGlobalBuffer(staged+pitch);
        }
        int stop=gather?smaller(end,last):last;
        for(int pos=gather && begin>first?begin:first;pos<stop;pos+=batch){
            DataCopyExtParams copy{1,(uint32_t)(smaller(stop-pos,batch)*sizeof(int64_t)),0,0,0};
            DataCopyPadExtParams<int64_t> pad{false,0,0,0};
            if(gather){DataCopyPad(local,packedKeys[pos+offset],copy,pad);DataCopyPad(local[batch],packedIds[pos+offset],copy,pad);}
            else{DataCopyPad(local,keys[pos+sourceOffset],copy,pad);DataCopyPad(local[batch],ids[pos+sourceOffset],copy,pad);}
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            if(gather){DataCopyPad(keys[pos],local,copy);DataCopyPad(ids[pos],local[batch],copy);}
            else{DataCopyPad(packedKeys[pos+offset],local,copy);DataCopyPad(packedIds[pos+offset],local[batch],copy);}
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
__aicore__ inline void finishRange(PartitionPairs &pairs,int first,int last,int depth){
    int starts[64],ends[64],depths[64],pending=1;starts[0]=first;ends[0]=last;depths[0]=depth;
    while(pending){--pending;int start=starts[pending],end=ends[pending],remaining=depths[pending];
        while(end-start>leafCapacity){if(!remaining){pairs.heap(start,end);break;}--remaining;int cut=pairs.split<true>(start,end);
            starts[pending]=cut;ends[pending]=end;depths[pending]=remaining;++pending;end=cut;
        }
        if(end-start>leafCapacity)continue;
        for(int pos=start+1;pos<end;++pos){
            int64_t key=pairs.keys.GetValue(pos),prior=pairs.keys.GetValue(pos-1);
            if(!before(key,prior,pairs.desc))continue;
            int64_t id=pairs.ids.GetValue(pos);
            int hole=pos;
            do{
                pairs.keys.SetValue(hole,prior);
                pairs.ids.SetValue(hole,pairs.ids.GetValue(hole-1));
                if(--hole==start)break;
                prior=pairs.keys.GetValue(hole-1);
            }while(before(key,prior,pairs.desc));
            pairs.keys.SetValue(hole,key);pairs.ids.SetValue(hole,id);
        }
    }
}
extern "C" __global__ __aicore__ void privateSubtrees(GM_ADDR scratch,GM_ADDR tasks,int count,int desc){
    GlobalTensor<int32_t> table;table.SetGlobalBuffer((__gm__ int32_t*)tasks);
    int slot=GetBlockIdx();if(table.GetValue(4*slot+3)<0)return;
    int first=table.GetValue(4*slot),length=table.GetValue(4*slot+1)-first,start=sliceStart(first,slot);
    PartitionPairs pairs;pairs.desc=desc;pairs.keys.SetGlobalBuffer((__gm__ int64_t*)scratch+start);pairs.ids.SetGlobalBuffer((__gm__ int64_t*)scratch+slicePitch(count)+start);
    finishRange(pairs,0,length,table.GetValue(4*slot+2));
    DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(pairs.keys);
}

extern "C" void launch_initialize(void* stream,uint8_t* src,uint8_t* prepared,uint8_t* preparedIds,unsigned count){
    unsigned blocks=(count+7)/8;if(blocks>48)blocks=48;
    if(blocks)initializePairs<<<blocks,nullptr,stream>>>(src,prepared,preparedIds,count);
}
extern "C" void launch_parallel_root(void* stream,uint8_t* src,uint8_t* prepared,uint8_t* preparedIds,uint8_t* tasks,unsigned count,unsigned desc){
    unsigned blocks=(count+15)/16;if(blocks>rootBlocks)blocks=rootBlocks;
    rootStops<<<blocks,nullptr,stream>>>(src,tasks,count,desc);
    rootPairs<<<blocks,nullptr,stream>>>(src,prepared,preparedIds,tasks,count,desc);
}
extern "C" __global__ __aicore__ void logicalKeys(GM_ADDR src,GM_ADDR dst,unsigned count){
    GlobalTensor<uint64_t> input,output;
    input.SetGlobalBuffer((__gm__ uint64_t*)src);
    output.SetGlobalBuffer((__gm__ uint64_t*)dst);
    for(unsigned first=GetBlockIdx()*64u;first<count;first+=GetBlockNum()*64u){
        unsigned end=first+64u;
        if(end>count)end=count;
        for(unsigned i=first;i<end;i++)output.SetValue(i,0ULL-input.GetValue(i));
    }
    DataCacheCleanAndInvalid<uint64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(output);
}
extern "C" void launch_prepare(void* stream,uint8_t* src,uint8_t* prepared,uint8_t* preparedIds,uint8_t* tasks,uint8_t* scratch,unsigned count,unsigned desc){
    if(!count)return;
    if(desc&2u){
        unsigned blocks=(count+63u)/64u;
        if(blocks>rootBlocks)blocks=rootBlocks;
        logicalKeys<<<blocks,nullptr,stream>>>(src,scratch,count);
        src=scratch;
        desc&=1u;
    }
    if(count>leafCapacity)launch_parallel_root(stream,src,prepared,preparedIds,tasks,count,desc);
    else launch_initialize(stream,src,prepared,preparedIds,count);
    if(count>2*leafCapacity){
        unsigned childBlocks=(count+15u)/16u;
        if(childBlocks>rootBlocks)childBlocks=rootBlocks;
        unsigned pitch=((count+7)&~7u)+8*frontierCap;
        uint8_t* childIds=scratch+pitch*sizeof(int64_t);
        childStops<<<childBlocks,nullptr,stream>>>(prepared,tasks,count,desc);
        childPairs<<<childBlocks,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,desc);
        tieFrontier<<<1,nullptr,stream>>>(scratch,childIds,tasks,count,desc);
        moveRanges<<<fanout,nullptr,stream>>>(scratch,childIds,scratch,tasks,count,2);
    }else{
        tieFrontier<<<1,nullptr,stream>>>(prepared,preparedIds,tasks,count,desc);
        moveRanges<<<fanout,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,2);
    }
    growSeeds<<<fanout,nullptr,stream>>>(scratch,tasks,count,desc);
    moveRanges<<<frontierCap,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,0);
    privateSubtrees<<<frontierCap,nullptr,stream>>>(scratch,tasks,count,desc);
    unsigned blocks=(count+7)/8;if(blocks>48)blocks=48;
    moveRanges<<<blocks,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,1);
}
