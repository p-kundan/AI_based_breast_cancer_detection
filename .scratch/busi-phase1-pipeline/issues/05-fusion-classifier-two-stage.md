# 05: Fusion classifier — two-stage CNN embedding + radiomics head

**What to build:** In the Phase 1 notebook, a fusion classifier that combines learned and handcrafted features for the benign/malignant classification task (per ADR-0002, `normal` is excluded — its label space can't support radiomics features). Training runs in two stages so the CNN is never backpropagated through twice: stage one extracts the trained classifier's (Ticket 02) frozen penultimate-layer embeddings and the precomputed radiomics feature vectors (Ticket 04) for every benign/malignant image; stage two trains a small MLP/logistic-regression head on the concatenation of those two vectors.

**Blocked by:** 02, 04

**Status:** ready-for-agent

- [ ] Stage one extracts frozen penultimate-layer embeddings from the Ticket 02 classifier for all benign/malignant images, with no gradient flowing back into the CNN
- [ ] Stage one also gathers the Ticket 04 precomputed radiomics feature vectors for the same images
- [ ] Stage two trains a small MLP/logistic-regression head on the concatenated embedding+radiomics vector
- [ ] The fusion classifier's label space is benign/malignant only, matching what radiomics features can be computed for
- [ ] A fixed seed governs the fusion head's initialization and training
- [ ] A shape/interface smoke test feeds tiny synthetic concatenated-feature tensors through the fusion head and asserts correct output shapes and that one forward/training step runs without error
