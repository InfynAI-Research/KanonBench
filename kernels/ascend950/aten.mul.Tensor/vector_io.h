#pragma once
#include "kernel_operator.h"

using namespace AscendC;

template <typename Elem>
__aicore__ inline GlobalTensor<Elem> globalView(GM_ADDR address) {
    GlobalTensor<Elem> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ Elem*>(address));
    return tensor;
}

template <typename Elem>
__aicore__ inline void loadTile(LocalTensor<Elem> local, GlobalTensor<Elem> global, uint32_t count) {
    uint32_t bytes = count * sizeof(Elem);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyPad(local, global, DataCopyExtParams{1, bytes, 0, 0, 0}, DataCopyPadExtParams<Elem>{});
    }
}

template <typename Elem>
__aicore__ inline void storeTile(GlobalTensor<Elem> global, LocalTensor<Elem> local, uint32_t count) {
    uint32_t bytes = count * sizeof(Elem);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyPad(global, local, DataCopyExtParams{1, bytes, 0, 0, 0});
    }
}

template <HardEvent Event>
__aicore__ inline void synchronizeTile() {
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}
