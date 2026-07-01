"""src package for the DB-BHCN reproduction + CAHI addition.

Submodules:
    dataset    -- Walmart CSV loading, label encoding, DataLoaders
    model      -- DB-BHCN DistilBERT branching architecture
    loss       -- local NLL loss + hierarchical parent-child loss
    evaluate   -- accuracy / coverage / violation / AU(PRC) metrics
    inference  -- standard inference + CAHI abstention + threshold sweep
"""

__all__ = ['dataset', 'model', 'loss', 'evaluate', 'inference']
