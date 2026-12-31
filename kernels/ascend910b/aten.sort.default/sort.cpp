#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline int smaller(int left, int right) { return left < right ? left : right; }
__aicore__ inline bool before(int64_t left, int64_t right, int desc) { return desc ? left > right : left < right; }
template<int direction>
struct OrderedPairs {
    GlobalTensor<int64_t> keys, ids;
    int desc;
    __aicore__ inline bool precedes(int64_t left,int64_t right) {
        if constexpr(direction < 0) return before(left,right,desc);
        else return direction ? left > right : left < right;
    }
    __aicore__ inline bool lessAt(int left,int right) {return precedes(keys.GetValue(left),keys.GetValue(right));}
    __aicore__ inline void exchange(int left,int right) {
        int64_t key=keys.GetValue(left),id=ids.GetValue(left);
        keys.SetValue(left,keys.GetValue(right));ids.SetValue(left,ids.GetValue(right));keys.SetValue(right,key);ids.SetValue(right,id);
    }
    __aicore__ inline void sift(int base,int size,int root,int64_t key,int64_t id) {
        int hole=root;
        while(2*hole+1<size){int child=2*hole+1; if(child+1<size && !lessAt(base+child+1,base+child)) ++child; keys.SetValue(base+hole,keys.GetValue(base+child));ids.SetValue(base+hole,ids.GetValue(base+child));hole=child;}
        while(hole>root){int parent=(hole-1)/2;if(!precedes(keys.GetValue(base+parent),key))break;keys.SetValue(base+hole,keys.GetValue(base+parent));ids.SetValue(base+hole,ids.GetValue(base+parent));hole=parent;}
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
                while(precedes(leftKey,key))leftKey=keys.GetValue(++left);
                int64_t rightKey=keys.GetValue(right);
                while(precedes(key,rightKey))rightKey=keys.GetValue(--right);
                if(left>=right)return left;
                int64_t leftId=ids.GetValue(left),rightId=ids.GetValue(right);
                keys.SetValue(left,rightKey);ids.SetValue(left,rightId);
                keys.SetValue(right,leftKey);ids.SetValue(right,leftId);
                ++left;--right;
            }
        }else{
            while(true){while(precedes(keys.GetValue(left),key))++left;while(precedes(key,keys.GetValue(right)))--right;if(left>=right)return left;exchange(left++,right--);}
        }
    }
};
using PartitionPairs = OrderedPairs<-1>;
constexpr int frontierCap=16;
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
constexpr int seedBlocks=rootBlocks/fanout;
constexpr int cooperativeThreshold=16*rootBlocks*4;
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
};
struct CounterpartCursor {
    int segment,lower,bias;
    __aicore__ inline int read(GlobalTensor<int32_t>& list,int* prefix,int rank,int blocks,int span){
        if(rank<lower){
            if(segment<0){
                int low=0,high=blocks;
                while(low+1<high){
                    int mid=(low+high)/2;
                    if(prefix[mid]<=rank)low=mid;else high=mid;
                }
                segment=low;
                lower=prefix[segment];
            }else{
                do{lower=prefix[--segment];}while(rank<lower);
            }
            bias=segment*span-lower;
        }
        return list.GetValue(bias+rank);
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
    CounterpartCursor leftCursor{-1,totalLeft,0},rightCursor{-1,totalRight,0};
    for(int pos=lists.begin;pos<lists.end;++pos){int from=lists.source(pos);int64_t value=lists.input.GetValue(from);int other=pos;
        if(pos && !before(value,lists.key,desc)){if(lr<swaps)other=rightCursor.read(lists.right,rp,totalRight-1-lr,lists.blocks,lists.span);++lr;}
        if(pos && !before(lists.key,value,desc)){if(rr<swaps)other=leftCursor.read(lists.left,lp,rr,lists.blocks,lists.span);--rr;}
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
    CounterpartCursor leftCursor{-1,totalLeft,0},rightCursor{-1,totalRight,0};
    for(int pos=begin;pos<end;++pos){
        int from=lists.source(pos),other=pos;int64_t value=lists.input.GetValue(from);
        if(pos && !before(value,lists.key,desc)){if(lr<swaps)other=rightCursor.read(lists.right,rp,totalRight-1-lr,lists.blocks,lists.span);++lr;}
        if(pos && !before(lists.key,value,desc)){if(rr<swaps)other=leftCursor.read(lists.left,lp,rr,lists.blocks,lists.span);--rr;}
        if(other!=pos){from=lists.source(other);value=lists.input.GetValue(from);}
        keys.SetValue(child.first+pos,value);ids.SetValue(child.first+pos,preparedIds.GetValue(child.first+from));
    }
    int siblingFirst=child.first?0:child.cut,siblingLast=child.first?child.cut:count;
    int alignedFirst=(siblingFirst+7)&~7,alignedLast=siblingLast&~7;
    int lines=alignedLast>alignedFirst?(alignedLast-alignedFirst)/8:0;
    int copyBegin=alignedFirst+8*(lines*lists.block/lists.blocks);
    int copyEnd=alignedFirst+8*(lines*(lists.block+1)/lists.blocks);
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
__aicore__ inline int grow(PartitionPairs &pairs,int first,int last,int depth,int *bounds,int *budget,int prior=0,int childCut=0,int frontierCut=0){
    bounds[0]=first;bounds[1]=last;budget[0]=depth;int used=1;
    if(prior){bounds[1]=prior;bounds[2]=last;budget[0]=budget[1]=depth-1;used=2;}
    if(childCut){
        bool splitLeft=prior>=last-prior;
        bounds[1]=splitLeft?childCut:prior;bounds[2]=splitLeft?prior:childCut;bounds[3]=last;
        budget[0]=splitLeft?depth-2:depth-1;budget[1]=depth-2;budget[2]=splitLeft?depth-1:depth-2;used=3;
    }
    while(used<fanout){
        int largest=16,slot=-1;
        for(int pos=0;pos<used;++pos){int length=bounds[pos+1]-bounds[pos];if(budget[pos]>0 && length>largest){largest=length;slot=pos;}}
        if(slot<0)break;
        int cut=frontierCut?frontierCut:pairs.split(bounds[slot],bounds[slot+1]);
        for(int pos=used;pos>slot;--pos){bounds[pos+1]=bounds[pos];if(pos<used)budget[pos+1]=budget[pos];}
        bounds[slot+1]=cut;--budget[slot];budget[slot+1]=budget[slot];++used;
    }
    return used;
}
__aicore__ inline void publishFrontier(GM_ADDR vals,GM_ADDR inds,GM_ADDR tasks,int count,int desc,int frontierCut){
    PartitionPairs pairs;pairs.keys.SetGlobalBuffer((__gm__ int64_t*)vals);pairs.ids.SetGlobalBuffer((__gm__ int64_t*)inds);pairs.desc=desc;
    int depth=0;for(int len=count;len>1;len>>=1)depth+=2;
    GlobalTensor<int32_t> root;root.SetGlobalBuffer((__gm__ int32_t*)tasks);
    int childCut=count>=cooperativeThreshold?root.GetValue(16):0;
    int bounds[fanout+1],budget[fanout];int used=grow(pairs,0,count,depth,bounds,budget,count>16?root.GetValue(0):0,childCut,frontierCut);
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
extern "C" __global__ __aicore__ void scalarSeeds(GM_ADDR scratch,GM_ADDR tasks,int count,int desc){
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
struct SeedSplit {
    RootLists lists;
    PartitionPairs staged,snapshot;
    GlobalTensor<int32_t> table;
    int seed,lane,first,length,slot,used,base;
    __aicore__ inline void init(GM_ADDR scratch,GM_ADDR tasks,GM_ADDR left,GM_ADDR right,int count,int desc,int round,bool scan){
        seed=GetBlockIdx()/seedBlocks;lane=GetBlockIdx()%seedBlocks;
        base=seed*16;
        table.SetGlobalBuffer((__gm__ int32_t*)tasks);
        lists.meta.SetGlobalBuffer((__gm__ int32_t*)tasks+80+base*seedBlocks);
        int record=4*(frontierCap+seed);
        int origin=table.GetValue(record+3)<0?0:table.GetValue(record);
        if(scan){
            used=0;slot=-1;first=origin;length=0;
            for(int pos=0;pos<=round;++pos){
                int entry=round?base+4*pos:record;
                if(table.GetValue(entry+3)<0)break;
                ++used;
                int start=table.GetValue(entry),size=table.GetValue(entry+1)-start;
                if(size>16 && size>length && table.GetValue(entry+2)>0){
                    slot=pos;first=start;length=size;
                }
            }
            if(!lane){
                lists.meta.SetValue(2,first);lists.meta.SetValue(3,length);
                lists.meta.SetValue(4,slot);lists.meta.SetValue(5,used);
            }
        }else{
            first=lists.meta.GetValue(2);length=lists.meta.GetValue(3);
            slot=lists.meta.GetValue(4);used=lists.meta.GetValue(5);
        }
        int start=sliceStart(origin,seed)+(first-origin),pitch=slicePitch(count);
        auto temp=(__gm__ int64_t*)scratch+start;
        snapshot.keys.SetGlobalBuffer(temp);snapshot.ids.SetGlobalBuffer(temp+pitch);
        staged.keys.SetGlobalBuffer(temp+2LL*pitch);staged.ids.SetGlobalBuffer(temp+3LL*pitch);staged.desc=desc;
        int offset=start&7;
        int span=((length+offset+16*seedBlocks-1)/(16*seedBlocks))*16;
        lists.span=span;lists.blocks=seedBlocks;lists.block=lane;
        lists.begin=lane?lane*span-offset:0;
        lists.end=smaller(length,(lane+1)*span-offset);
        int listBase=(first&~15)+seed*(16*seedBlocks+16);
        lists.left.SetGlobalBuffer((__gm__ int32_t*)left+listBase);
        lists.right.SetGlobalBuffer((__gm__ int32_t*)right+listBase);
    }
    __aicore__ inline void publish(int round,int cut){
        int record=4*(frontierCap+seed);
        if(!round){
            for(int field=0;field<3;++field)table.SetValue(base+field,used?table.GetValue(record+field):0);
            for(int pos=0;pos<fanout;++pos)table.SetValue(base+4*pos+3,pos<used?0:-1);
        }
        if(slot<0)return;
        int entry=base+4*slot;
        for(int dest=base+4*used;dest>entry;dest-=4){
            for(int field=0;field<4;++field)table.SetValue(dest+field,table.GetValue(dest-4+field));
        }
        int depth=table.GetValue(entry+2)-1;
        table.SetValue(entry+1,first+cut);table.SetValue(entry+4,first+cut);
        table.SetValue(entry+2,depth);table.SetValue(entry+6,depth);
    }
};
constexpr int parallelRange=seedBlocks*32;
__aicore__ inline void scanStops(SeedSplit &work,int desc){
    auto &lists=work.lists;
    if(work.length>=parallelRange){
        auto &input=work.staged;
        int middle=work.length/2,last=work.length-1;
        int64_t firstKey=input.keys.GetValue(1),middleKey=input.keys.GetValue(middle),lastKey=input.keys.GetValue(last);
        lists.pivot=before(firstKey,middleKey,desc)?(before(middleKey,lastKey,desc)?middle:(before(firstKey,lastKey,desc)?last:1)):(before(firstKey,lastKey,desc)?1:(before(middleKey,lastKey,desc)?last:middle));
        int64_t key=input.keys.GetValue(lists.pivot);
        int nl=0,nr=0,base=lists.span*work.lane;
        for(int pos=lists.begin;pos<lists.end;++pos){
            int from=lists.source(pos);
            int64_t value=input.keys.GetValue(from);
            work.snapshot.keys.SetValue(pos,value);work.snapshot.ids.SetValue(pos,input.ids.GetValue(from));
            if(pos && !before(value,key,desc))lists.left.SetValue(base+nl++,pos);
            if(pos && !before(key,value,desc))lists.right.SetValue(base+nr++,pos);
        }
        lists.meta.SetValue(16*work.lane,nl);lists.meta.SetValue(16*work.lane+1,nr);
        if(!work.lane)lists.meta.SetValue(6,lists.pivot);
    }
    DataCacheCleanAndInvalid<int32_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(lists.meta);
}
extern "C" __global__ __aicore__ void seedStops(GM_ADDR scratch,GM_ADDR tasks,GM_ADDR left,GM_ADDR right,int count,int desc,int round){
    SeedSplit work;work.init(scratch,tasks,left,right,count,desc,round,true);
    scanStops(work,desc);
}
__aicore__ inline void writePair(SeedSplit &work,int pos,int from){
    work.staged.keys.SetValue(pos,work.snapshot.keys.GetValue(from));
    work.staged.ids.SetValue(pos,work.snapshot.ids.GetValue(from));
}
template<int lanes>
__aicore__ inline int stopSegment(const int* prefix,int rank){
    int low=0,high=lanes;
    while(low+1<high){
        int mid=(low+high)/2;
        if(prefix[mid]<=rank)low=mid;else high=mid;
    }
    return low;
}
template<int lanes>
__aicore__ inline int permuteStops(SeedSplit &work){
    auto &lists=work.lists;
    int cut=0;
    if(work.length>=parallelRange){
        int lp[lanes+1],rp[lanes+1];lp[0]=rp[0]=0;
        for(int idx=0;idx<lanes;++idx){
            lp[idx+1]=lp[idx]+lists.meta.GetValue(16*idx);
            rp[idx+1]=rp[idx]+lists.meta.GetValue(16*idx+1);
        }
        int totalLeft=lp[lanes],totalRight=rp[lanes],low=0,high=smaller(totalLeft,totalRight);
        while(low<high){
            int mid=(low+high)/2;
            if(lists.locate(lists.left,lp,mid)<lists.locate(lists.right,rp,totalRight-1-mid))low=mid+1;else high=mid;
        }
        int swaps=low,lane=work.lane;
        if(!lane){
            cut=swaps<totalLeft?lists.locate(lists.left,lp,swaps):work.length;
            if(swaps)cut=smaller(cut,lists.locate(lists.right,rp,totalRight-swaps));
            writePair(work,0,0);
        }
        int pivot=lists.meta.GetValue(6);
        if(pivot>=lists.begin && pivot<lists.end)writePair(work,pivot,pivot);
        int base=lane*lists.span;
        int leftCount=smaller(swaps,lp[lane+1])-lp[lane];
        if(leftCount>0){
            int rank=totalRight-1-lp[lane],dest=base;
            int segment=stopSegment<lanes>(rp,rank);
            while(leftCount>0){
                int offset=rank-rp[segment];
                int count=smaller(leftCount,offset+1);
                int src=segment*lists.span+offset;
                for(int idx=0;idx<count;++idx){
                    writePair(work,lists.left.GetValue(dest+idx),lists.right.GetValue(src-idx));
                }
                dest+=count;rank-=count;leftCount-=count;
                --segment;
            }
        }
        int rightSize=rp[lane+1]-rp[lane];
        int rank=totalRight-rp[lane+1];
        int rightCount=smaller(rightSize,swaps-rank);
        if(rightCount>0){
            int segment=stopSegment<lanes>(lp,rank),dest=base+rightSize-1;
            while(rightCount>0){
                int count=smaller(rightCount,lp[segment+1]-rank);
                int src=segment*lists.span+rank-lp[segment];
                for(int idx=0;idx<count;++idx){
                    writePair(work,lists.right.GetValue(dest-idx),lists.left.GetValue(src+idx));
                }
                dest-=count;rank+=count;rightCount-=count;
                ++segment;
            }
        }
    }
    return cut;
}
extern "C" __global__ __aicore__ void growSeeds(GM_ADDR scratch,GM_ADDR tasks,GM_ADDR left,GM_ADDR right,int count,int desc,int round){
    SeedSplit work;work.init(scratch,tasks,left,right,count,desc,round,false);
    int cut=permuteStops<seedBlocks>(work);
    if(work.length<parallelRange){
        if(work.lane)return;
        if(work.slot>=0)cut=work.staged.split(0,work.length);
    }
    if(!work.lane)work.publish(round,cut);
    DataCacheCleanAndInvalid<int32_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(work.lists.meta);
}
__aicore__ inline void frontierWork(SeedSplit &work,GM_ADDR vals,GM_ADDR inds,GM_ADDR tasks,GM_ADDR keysCopy,GM_ADDR idsCopy,int count){
    work.table.SetGlobalBuffer((__gm__ int32_t*)tasks);
    int root=work.table.GetValue(0),child=work.table.GetValue(16);
    int lower=smaller(root,child),upper=root+child-lower;
    work.first=0;work.length=lower;
    if(upper-lower>work.length){work.first=lower;work.length=upper-lower;}
    if(count-upper>work.length){work.first=upper;work.length=count-upper;}
    work.lane=GetBlockIdx();
    auto &lists=work.lists;
    lists.blocks=rootBlocks;lists.block=work.lane;
    int offset=work.first&7;
    int stride=16*rootBlocks;
    lists.span=((work.length+offset+stride-1)/stride)*16;
    lists.begin=work.lane?work.lane*lists.span-offset:0;
    lists.end=smaller(work.length,(work.lane+1)*lists.span-offset);
    auto base=(__gm__ int32_t*)tasks+80;
    lists.meta.SetGlobalBuffer(base);
    lists.left.SetGlobalBuffer(base+stride);
    lists.right.SetGlobalBuffer(base+stride+rootBlocks*lists.span);
    work.staged.keys.SetGlobalBuffer((__gm__ int64_t*)vals+work.first);
    work.staged.ids.SetGlobalBuffer((__gm__ int64_t*)inds+work.first);
    work.snapshot.keys.SetGlobalBuffer((__gm__ int64_t*)keysCopy+work.first);
    work.snapshot.ids.SetGlobalBuffer((__gm__ int64_t*)idsCopy+work.first);
}
extern "C" __global__ __aicore__ void frontierStops(GM_ADDR vals,GM_ADDR inds,GM_ADDR tasks,GM_ADDR keysCopy,GM_ADDR idsCopy,int count,int desc){
    SeedSplit work;frontierWork(work,vals,inds,tasks,keysCopy,idsCopy,count);
    scanStops(work,desc);
}
extern "C" __global__ __aicore__ void tieFrontier(GM_ADDR vals,GM_ADDR inds,GM_ADDR tasks,GM_ADDR keysCopy,GM_ADDR idsCopy,int count,int desc){
    int cut=0;
    if(count>=cooperativeThreshold){
        SeedSplit work;frontierWork(work,vals,inds,tasks,keysCopy,idsCopy,count);
        int localCut=permuteStops<rootBlocks>(work);
        if(work.lane){
            DataCacheCleanAndInvalid<int32_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(work.lists.meta);
            return;
        }
        if(localCut)cut=work.first+localCut;
    }
    publishFrontier(vals,inds,tasks,count,desc,cut);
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
template<bool descending>
__aicore__ inline void finishRange(GlobalTensor<int64_t> &keys,GlobalTensor<int64_t> &ids,int first,int last,int depth){
    OrderedPairs<descending> pairs;
    pairs.keys=keys;pairs.ids=ids;
    int starts[64],ends[64],depths[64],pending=1;starts[0]=first;ends[0]=last;depths[0]=depth;
    while(pending){--pending;int start=starts[pending],end=ends[pending],remaining=depths[pending];
        while(end-start>16){if(!remaining){pairs.heap(start,end);break;}--remaining;int cut=pairs.template split<true>(start,end);
            starts[pending]=cut;ends[pending]=end;depths[pending]=remaining;++pending;end=cut;
        }
        if(end-start>16)continue;
        int pos=start+1;
        for(;pos+1<end;pos+=2){
            int64_t left=pairs.keys.GetValue(pos),right=pairs.keys.GetValue(pos+1);
            int64_t prior=pairs.keys.GetValue(pos-1);
            bool reverse=pairs.precedes(right,left);
            if(!reverse && !pairs.precedes(left,prior))continue;
            int64_t leftId=pairs.ids.GetValue(pos),rightId=pairs.ids.GetValue(pos+1);
            int64_t early=reverse?right:left,late=reverse?left:right;
            int hole=pos;
            while(pairs.precedes(late,prior)){
                pairs.keys.SetValue(hole+1,prior);
                pairs.ids.SetValue(hole+1,pairs.ids.GetValue(hole-1));
                if(--hole==start)break;
                prior=pairs.keys.GetValue(hole-1);
            }
            pairs.keys.SetValue(hole+1,late);
            pairs.ids.SetValue(hole+1,reverse?leftId:rightId);
            while(hole>start && pairs.precedes(early,prior)){
                pairs.keys.SetValue(hole,prior);
                pairs.ids.SetValue(hole,pairs.ids.GetValue(hole-1));
                if(--hole==start)break;
                prior=pairs.keys.GetValue(hole-1);
            }
            pairs.keys.SetValue(hole,early);
            pairs.ids.SetValue(hole,reverse?rightId:leftId);
        }
        if(pos<end){
            int64_t key=pairs.keys.GetValue(pos),prior=pairs.keys.GetValue(pos-1);
            if(!pairs.precedes(key,prior))continue;
            int64_t id=pairs.ids.GetValue(pos);
            int hole=pos;
            do{
                pairs.keys.SetValue(hole,prior);
                pairs.ids.SetValue(hole,pairs.ids.GetValue(hole-1));
                if(--hole==start)break;
                prior=pairs.keys.GetValue(hole-1);
            }while(pairs.precedes(key,prior));
            pairs.keys.SetValue(hole,key);pairs.ids.SetValue(hole,id);
        }
    }
}
extern "C" __global__ __aicore__ void privateSubtrees(GM_ADDR scratch,GM_ADDR tasks,int count,int desc){
    GlobalTensor<int32_t> table;table.SetGlobalBuffer((__gm__ int32_t*)tasks);
    int slot=GetBlockIdx();if(table.GetValue(4*slot+3)<0)return;
    int first=table.GetValue(4*slot),length=table.GetValue(4*slot+1)-first,start=sliceStart(first,slot);
    GlobalTensor<int64_t> keys,ids;
    keys.SetGlobalBuffer((__gm__ int64_t*)scratch+start);ids.SetGlobalBuffer((__gm__ int64_t*)scratch+slicePitch(count)+start);
    int depth=table.GetValue(4*slot+2);
    if(desc)finishRange<true>(keys,ids,0,length,depth);
    else finishRange<false>(keys,ids,0,length,depth);
    DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(keys);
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
extern "C" void launch_prepare(void* stream,uint8_t* src,uint8_t* prepared,uint8_t* preparedIds,uint8_t* tasks,uint8_t* scratch,unsigned count,unsigned desc){
    if(count>16)launch_parallel_root(stream,src,prepared,preparedIds,tasks,count,desc);
    else launch_initialize(stream,src,prepared,preparedIds,count);
    if(count>=cooperativeThreshold){
        unsigned pitch=((count+7)&~7u)+8*frontierCap;
        uint8_t* childIds=scratch+pitch*sizeof(int64_t);
        childStops<<<rootBlocks,nullptr,stream>>>(prepared,tasks,count,desc);
        childPairs<<<rootBlocks,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,desc);
        frontierStops<<<rootBlocks,nullptr,stream>>>(scratch,childIds,tasks,prepared,preparedIds,count,desc);
        tieFrontier<<<rootBlocks,nullptr,stream>>>(scratch,childIds,tasks,prepared,preparedIds,count,desc);
        moveRanges<<<fanout,nullptr,stream>>>(scratch,childIds,scratch,tasks,count,2);
    }else{
        tieFrontier<<<1,nullptr,stream>>>(prepared,preparedIds,tasks,prepared,preparedIds,count,desc);
        moveRanges<<<fanout,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,2);
    }
    if(count>=cooperativeThreshold){
        for(int round=0;round<fanout-1;++round){
            seedStops<<<rootBlocks,nullptr,stream>>>(scratch,tasks,prepared,preparedIds,count,desc,round);
            growSeeds<<<rootBlocks,nullptr,stream>>>(scratch,tasks,prepared,preparedIds,count,desc,round);
        }
    }else scalarSeeds<<<fanout,nullptr,stream>>>(scratch,tasks,count,desc);
    moveRanges<<<frontierCap,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,0);
    privateSubtrees<<<frontierCap,nullptr,stream>>>(scratch,tasks,count,desc);
    unsigned blocks=(count+7)/8;if(blocks>48)blocks=48;
    moveRanges<<<blocks,nullptr,stream>>>(prepared,preparedIds,scratch,tasks,count,1);
}
