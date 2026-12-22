| Q | type | system | retrieved articles | event recall | article precision | key facts | wrong claims | path shown |
|---|---|---|---|---:|---:|---:|---|---|
| 1 | direct relationship | GraphRAG | A10 A11 A13 A16 A18 | 1.00 | 1.00 | 5/5 | - | no |
| 2 | event / multiple entities | GraphRAG | A06 A07 A15 A17 | 1.00 | 1.00 | 9/9 | - | no |
| 3 | multi-hop | GraphRAG | A01 A02 A03 A06 A07 | 1.00 | 1.00 | 6/6 | - | yes |
| 1 | direct relationship | vector RAG | A01 A06 | 0.00 | 0.00 | 0/5 | - | no |
| 2 | event / multiple entities | vector RAG | A06 A19 | 0.33 | 0.50 | 3/9 | PRIME support called a decision | no |
| 3 | multi-hop | vector RAG | A06 A17 | 0.50 | 0.50 | 3/6 | - | no |
| 1 | direct relationship | vector RAG (diverse) | A01 A06 A11 A13 A18 | 0.60 | 0.60 | 3/5 | - | no |
| 2 | event / multiple entities | vector RAG (diverse) | A06 A07 A09 A14 A19 | 0.33 | 0.40 | 3/9 | - | no |
| 3 | multi-hop | vector RAG (diverse) | A01 A06 A08 A15 A17 | 1.00 | 0.40 | 6/6 | says acquisition came after the approval | no |
