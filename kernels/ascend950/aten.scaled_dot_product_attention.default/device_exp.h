#pragma once
#include "kernel_operator.h"

namespace AttentionMath {
__aicore__ inline float exponential(AscendC::LocalTensor<float> buffer, float argument) {
    using namespace AscendC;
    Duplicate(buffer, argument, 8);
    PipeBarrier<PIPE_V>();
    Exp(buffer, buffer, 8);
    auto event = GetTPipePtr()->FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(event);
    WaitFlag<HardEvent::V_S>(event);
    return buffer.GetValue(0);
}
}
