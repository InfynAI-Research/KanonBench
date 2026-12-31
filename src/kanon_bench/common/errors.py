'''Domain errors shared across KanonBench layers.'''

__all__ = ('KanonBenchError', 'ContractError', 'ControlError', 'EvalError', 'KopError',
           'LlmError', 'QuotaExhaustedError')


class KanonBenchError(ValueError):
    '''Base error for KanonBench operations.'''


class ContractError(KanonBenchError):
    '''A record or configuration violates its contract.'''


class ControlError(KanonBenchError):
    '''A control-plane operation failed.'''


class EvalError(KanonBenchError):
    '''An evaluation failed.'''


class KopError(KanonBenchError):
    '''A kernel optimization operation failed.'''


class LlmError(KanonBenchError):
    '''A language-model operation failed.'''


class QuotaExhaustedError(LlmError):
    '''The provider reports exhausted API quota.'''
