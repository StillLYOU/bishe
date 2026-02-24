"""
Halo Node Sampling Strategy
Reduce halo nodes by only exchanging the most important ones
"""

import torch
import torch.distributed as dist


def sample_important_halo_nodes(boundary, node_features, in_degree, sample_ratio=0.5, strategy='degree'):
    """
    Sample important halo nodes to reduce communication.

    Args:
        boundary: List of boundary node indices for each partition
        node_features: Node features
        in_degree: In-degree of nodes
        sample_ratio: Fraction of nodes to keep (0.5 = keep 50%)
        strategy: 'degree', 'random', or 'feature_norm'

    Returns:
        sampled_boundary: Reduced boundary nodes
        importance_scores: Scores for each node (for analysis)
    """
    rank = dist.get_rank()
    size = dist.get_world_size()

    sampled_boundary = []
    importance_scores = {}

    for i in range(size):
        if i == rank or boundary[i] is None:
            sampled_boundary.append(None)
            continue

        b = boundary[i]
        n_nodes = len(b)
        k = max(1, int(n_nodes * sample_ratio))

        if strategy == 'degree':
            # Sample based on node degree (high degree = more important)
            degrees = in_degree[b]
            _, top_indices = torch.topk(degrees, k)
            sampled_boundary.append(b[top_indices])
            importance_scores[i] = degrees[top_indices].mean().item()

        elif strategy == 'random':
            # Random sampling
            perm = torch.randperm(n_nodes)[:k]
            sampled_boundary.append(b[perm])
            importance_scores[i] = 1.0

        elif strategy == 'feature_norm':
            # Sample based on feature magnitude
            feat_norms = torch.norm(node_features[b], dim=1)
            _, top_indices = torch.topk(feat_norms, k)
            sampled_boundary.append(b[top_indices])
            importance_scores[i] = feat_norms[top_indices].mean().item()

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    # Print statistics
    if rank == 0:
        original_total = sum(len(b) for b in boundary if b is not None)
        sampled_total = sum(len(b) for b in sampled_boundary if b is not None)
        reduction = (1 - sampled_total / original_total) * 100
        print(f"[Sampling] Reduced halo nodes: {original_total} -> {sampled_total} ({reduction:.1f}% reduction)")

    return sampled_boundary, importance_scores


def adaptive_sampling_with_error_feedback(boundary, node_features, in_degree,
                                          initial_ratio=0.5, min_ratio=0.3, max_ratio=0.8):
    """
    Adaptive sampling that adjusts ratio based on training progress.
    Start aggressive, then increase if accuracy drops.

    This would need to be integrated with training loop to track accuracy.
    """
    # Start with aggressive sampling
    current_ratio = initial_ratio

    # This is a placeholder - in practice, you'd adjust based on validation accuracy
    sampled_boundary, scores = sample_important_halo_nodes(
        boundary, node_features, in_degree,
        sample_ratio=current_ratio,
        strategy='degree'
    )

    return sampled_boundary, current_ratio


# ============================================================================
# Strategy 2: Neighbor Aggregation Approximation
# ============================================================================

def approximate_neighbor_aggregation(boundary, node_features, sample_ratio=0.3):
    """
    Instead of exchanging all halo nodes, approximate their contribution.

    Idea: For each partition, only send a summary (mean/max) of halo features
    instead of individual features.

    Trade-off:
    - Pros: Constant communication size regardless of halo nodes
    - Cons: Loss of fine-grained information
    """
    rank = dist.get_rank()
    size = dist.get_world_size()

    # Instead of sending individual features, send aggregated statistics
    aggregated_boundary = []

    for i in range(size):
        if i == rank or boundary[i] is None:
            aggregated_boundary.append(None)
            continue

        b = boundary[i]
        feat = node_features[b]

        # Aggregate: mean + std (or mean + max)
        mean_feat = feat.mean(dim=0, keepdim=True)
        std_feat = feat.std(dim=0, keepdim=True)

        # This reduces communication from N*D to 2*D
        aggregated = torch.cat([mean_feat, std_feat], dim=0)
        aggregated_boundary.append(aggregated)

    if rank == 0:
        original_size = sum(len(b) * node_features.shape[1] for b in boundary if b is not None)
        new_size = sum(2 * node_features.shape[1] for b in boundary if b is not None)
        reduction = (1 - new_size / original_size) * 100
        print(f"[Aggregation] Reduced comm size: {reduction:.1f}%")

    return aggregated_boundary


# ============================================================================
# Strategy 3: Hierarchical Communication
# ============================================================================

def hierarchical_halo_exchange(boundary, node_features, levels=2):
    """
    Exchange halo nodes in a hierarchical manner:
    - Level 1: Only exchange 1-hop neighbors (most important)
    - Level 2: Exchange 2-hop neighbors (less frequent)

    This reduces the number of nodes exchanged per epoch.
    """
    rank = dist.get_rank()

    # Classify halo nodes by distance
    # (This requires graph topology information)

    # For now, simple approximation: split by degree
    high_priority = []
    low_priority = []

    for i, b in enumerate(boundary):
        if b is None or i == rank:
            high_priority.append(None)
            low_priority.append(None)
            continue

        # High degree nodes are high priority
        # (In practice, you'd use actual hop distance)
        n = len(b)
        split = n // 2
        high_priority.append(b[:split])
        low_priority.append(b[split:])

    return high_priority, low_priority


# ============================================================================
# Strategy 4: Feature Quantization + Pruning
# ============================================================================

def quantize_and_prune_features(features, threshold=0.1):
    """
    Reduce communication by:
    1. Quantizing features (FP32 -> INT8)
    2. Pruning small values (set to zero)

    This reduces both the number of values and their size.
    """
    # Prune small values
    mask = torch.abs(features) > threshold
    pruned = features * mask

    # Count sparsity
    sparsity = (1 - mask.float().mean()) * 100

    # Quantize (simplified - real implementation would be more careful)
    feat_min = pruned.min()
    feat_max = pruned.max()
    scale = (feat_max - feat_min) / 255.0
    quantized = ((pruned - feat_min) / scale).to(torch.int8)

    return quantized, scale, feat_min, sparsity


# ============================================================================
# Integration Example
# ============================================================================

def integrate_sampling_into_buffer(buffer_instance, sample_ratio=0.5):
    """
    How to integrate sampling into the existing buffer.

    Modify helper/feature_buffer.py:
    """

    example_code = """
    # In Buffer.__init__(), add:
    self._sample_ratio = 0.5
    self._use_sampling = True
    self._sampled_boundary = None

    # In Buffer.init_buffer(), after getting boundary:
    if self._use_sampling:
        self._sampled_boundary, _ = sample_important_halo_nodes(
            boundary, node_dict['feat'], node_dict['in_degree'],
            sample_ratio=self._sample_ratio, strategy='degree'
        )
        # Use sampled_boundary instead of boundary for communication
        self._boundary = self._sampled_boundary
    else:
        self._boundary = boundary
    """

    return example_code


# ============================================================================
# Comparison of Strategies
# ============================================================================

"""
Strategy Comparison:

1. Importance Sampling (Recommended)
   - Halo reduction: 30-70% (adjustable)
   - Accuracy impact: Low to Medium (depends on ratio)
   - Implementation: Easy
   - Best for: Graphs with skewed degree distribution

2. Neighbor Aggregation
   - Halo reduction: 90%+ (constant size)
   - Accuracy impact: Medium to High
   - Implementation: Medium (requires model changes)
   - Best for: Very large halo sets

3. Hierarchical Communication
   - Halo reduction: 50% per level
   - Accuracy impact: Low
   - Implementation: Hard (needs topology info)
   - Best for: Deep GNNs with multi-hop neighbors

4. Quantization + Pruning
   - Halo reduction: 50-75% (size, not count)
   - Accuracy impact: Low
   - Implementation: Medium
   - Best for: High-dimensional features

Recommendation:
Start with Strategy 1 (Importance Sampling) with sample_ratio=0.5
- Easy to implement
- Adjustable trade-off
- Works well with existing caching
"""
