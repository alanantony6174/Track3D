import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

def iou_3d(bboxes1, bboxes2):
    """
    Axis-aligned 3D IoU between two sets of bounding boxes.
    Args:
        bboxes1: (N, 6) [x, y, z, l, w, h]
        bboxes2: (M, 6) [x, y, z, l, w, h]
    Returns:
        iou_matrix: (N, M)
    """
    N = len(bboxes1)
    M = len(bboxes2)
    iou_matrix = np.zeros((N, M), dtype=np.float32)
    
    if N == 0 or M == 0:
        return iou_matrix
    
    # Precompute half-extents and volumes for bboxes1
    for i in range(N):
        x1, y1, z1, l1, w1, h1 = bboxes1[i]
        
        x1_min, x1_max = x1 - l1/2, x1 + l1/2
        y1_min, y1_max = y1 - w1/2, y1 + w1/2
        z1_min, z1_max = z1 - h1/2, z1 + h1/2
        vol1 = l1 * w1 * h1
        
        for j in range(M):
            x2, y2, z2, l2, w2, h2 = bboxes2[j]
            
            x2_min, x2_max = x2 - l2/2, x2 + l2/2
            y2_min, y2_max = y2 - w2/2, y2 + w2/2
            z2_min, z2_max = z2 - h2/2, z2 + h2/2
            
            # Overlap in each axis
            x_overlap = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
            y_overlap = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
            z_overlap = max(0.0, min(z1_max, z2_max) - max(z1_min, z2_min))
            
            intersection = x_overlap * y_overlap * z_overlap
            
            if intersection == 0:
                continue
            
            vol2 = l2 * w2 * h2
            union = vol1 + vol2 - intersection
            
            if union > 0:
                iou_matrix[i, j] = intersection / union
                
    return iou_matrix

def euclidean_distance_3d(bboxes1, bboxes2):
    """
    Args:
        bboxes1: (N, 6) [x, y, z, l, w, h]
        bboxes2: (M, 6) [x, y, z, l, w, h]
    """
    centers1 = bboxes1[:, 0:3]
    centers2 = bboxes2[:, 0:3]
    
    # Compute dists: (N, M)
    dists = cdist(centers1, centers2)
    return dists

def embedding_distance(tracks, detections, metric="cosine"):
    """
    Compute distance between tracks and detections based on ReID embeddings.
    Args:
        tracks: list of track objects with smooth_feat attribute
        detections: list of detection objects with curr_feat attribute
        metric: distance metric (default: cosine)
    Returns:
        cost_matrix: (N, M) distance matrix
    """
    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    if cost_matrix.size == 0:
        return cost_matrix
    det_features = np.asarray([d.curr_feat for d in detections], dtype=np.float32)
    track_features = np.asarray([t.smooth_feat for t in tracks], dtype=np.float32)
    cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))
    return cost_matrix

def linear_assignment_3d(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches, unmatched_a, unmatched_b = [], [], []
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] > thresh:
            unmatched_a.append(r)
            unmatched_b.append(c)
        else:
            matches.append((r, c))
            
    # Add unmatched rows
    for r in range(cost_matrix.shape[0]):
        if r not in row_ind:
            unmatched_a.append(r)
            
    # Add unmatched cols
    for c in range(cost_matrix.shape[1]):
        if c not in col_ind:
            unmatched_b.append(c)
            
    return np.array(matches), np.array(unmatched_a), np.array(unmatched_b)
