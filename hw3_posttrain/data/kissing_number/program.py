
import numpy as np


def construct_centers(d: int = 11) -> np.ndarray:
    """
    Attempt 5: Use 8x8 Hadamard matrix to get more vectors
    """
    if d < 1:
        raise ValueError("Dimension must be at least 1")

    centers = []
    # Add ±2 e_i for i in 0..d-1 (22 vectors, norm² = 4)
    for i in range(d):
        v = np.zeros(d, dtype=int)
        v[i] = 2
        centers.append(v.copy())
        centers.append((-v).copy())
    
    # Use an 8x8 Walsh-Hadamard matrix on coordinates {0,1,2,3,4,5,6,7}
    # For norm² = 8, we need to scale down by 1/√2, but we need integers
    # So use half: coordinates will be {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    # Actually, let's use the first 8 dimensions
    
    # 8x8 Hadamard matrix (Walsh-Hadamard)
    def hadamard_matrix(n):
        """Generate Hadamard matrix of size n (must be power of 2)"""
        if n == 1:
            return np.array([[1]])
        else:
            H_half = hadamard_matrix(n // 2)
            return np.block([[H_half, H_half], [H_half, -H_half]])
    
    H8 = hadamard_matrix(8)
    
    # Each row of H8 has norm² = 8, we need norm² = 4
    # So we can't use them directly
    # Instead, use 4x4 blocks but add more combinations
    
    # Alternative: Use multiple overlapping 4x4 Hadamards
    hadamard_4 = [
        [1, 1, 1, 1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
        [1, -1, -1, 1]
    ]
    
    # Apply H4 on different coordinate sets
    # Set 1: {0,1,2,3}
    for row in hadamard_4:
        v = np.zeros(d, dtype=int)
        v[0:4] = row
        centers.append(v.copy())
        centers.append((-v).copy())
    
    # Set 2: {4,5,6,7}
    for row in hadamard_4:
        v = np.zeros(d, dtype=int)
        v[4:8] = row
        centers.append(v.copy())
        centers.append((-v).copy())
    
    # Set 3: {1,2,5,6} - overlapping to add more diversity
    for row in hadamard_4:
        v = np.zeros(d, dtype=int)
        v[1] = row[0]
        v[2] = row[1]
        v[5] = row[2]
        v[6] = row[3]
        centers.append(v.copy())
        centers.append((-v).copy())
    
    # Set 4: {0,3,4,7}
    for row in hadamard_4:
        v = np.zeros(d, dtype=int)
        v[0] = row[0]
        v[3] = row[1]
        v[4] = row[2]
        v[7] = row[3]
        centers.append(v.copy())
        centers.append((-v).copy())
    
    # Stop here to maintain validity (54 vectors total)
    # Further additions would violate the minimum distance condition
    
    return np.array(centers, dtype=int)


def check_lemma(points: np.ndarray) -> bool:
    P = np.asarray(points, dtype=int)
    if P.ndim != 2:
        return False
    # 0 not in C
    norms_sq = np.sum(P * P, axis=1)
    if len(norms_sq) == 0 or np.min(norms_sq) <= 0:
        return False
    max_sq = int(np.max(norms_sq))
    n = P.shape[0]
    if n <= 1: # Need at least 2 points for pairwise comparison
        return False
        
    min_pair_sq = None
    for i in range(n):
        for j in range(i + 1, n):
            diff = P[i] - P[j]
            d2 = int(np.dot(diff, diff))
            if min_pair_sq is None or d2 < min_pair_sq:
                min_pair_sq = d2
    return min_pair_sq is not None and min_pair_sq >= max_sq


def run_code():
    """Return (points,) where points is an (n, d) integer array.

    The evaluator will verify the lemma condition and score by |C|.
    """
    points = construct_centers(d=11)
    assert check_lemma(points), "Starter set failed lemma check unexpectedly"
    return (points,)

if __name__ == "__main__":
    pts_tuple = run_code()
    pts = pts_tuple[0]
    print(f"Constructed d=11 centers with |C|={pts.shape[0]}")