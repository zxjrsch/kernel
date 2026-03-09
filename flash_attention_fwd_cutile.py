import math
from _operator import index
import math
import cuda.tile as ct
import torch 

@ct.kernel()
def flash_mha_kernel(
    Q, K, V, 
    Activation,
    num_q_heads: ct.ConstInt[int],
    num_q_per_kv: ct.ConstInt[int],
    dim_head: ct.ConstInt[int],
    TILE_M: ct.ConstInt[int],
    TILE_N: ct.ConstInt[int],
):
    """
    For every batch, for every query head
        computes qkv for [TILE_M] queries against keys of all tokens
    """

    # TODO optimize wave scheduling with programid remapping
    # bid_x = NUM_M_BLOCKS - 1 - ct.bid(0)
    bid_x, bid_y = ct.bid(0), ct.bid(1)

    batch_idx = bid_y // num_q_heads
    q_head_idx = bid_y % num_q_heads
    kv_head_idx = q_head_idx // num_q_heads

    query_indices = bid_x * TILE_M + ct.arange(TILE_M, dtype=ct.int32)
    query_indices = query_indices[:, None] # [TILE_M, 1]

    key_offsets = ct.arange(TILE_N, dtype=ct.int32)
    key_offsets = key_offsets[None, :] # [1, TILE_N]

    # float32 for exponentiation stability
    # updated by each main loop iteration that 
    # proccesses keys in chunks of [TILE_N]
    online_max = ct.full((TILE_M, 1), -math.inf, dtype=ct.float32)
    online_sum = ct.full((TILE_M, 1), 0, dtype=ct.float32)
    activation_accumulator = ct.full((TILE_M, dim_head), 0, dtype=ct.float32)

    # exponentiation in softmax will use base 2 instead of e 
    qk_scale = 1 / math.sqrt(dim_head) / math.log(2)

    # for a given batch, given query head, takes [TILE_M] query tokens
    q = ct.load(
        Q,
        index=(batch_idx, q_head_idx, bid_x, 0),
        shape=(1, 1, TILE_M, dim_head)
    ).reshape((TILE_M, dim_head))   # [TILE_M, dim_head]

    # boundaries
    tile_boundary = (bid_x + 1) * TILE_M
    seq_len = K.shape[2]
    boundary = min(tile_boundary, seq_len)

    num_acc_steps = ct.cdiv(boundary, TILE_N)
    for j in range(0, num_acc_steps):
        k = ct.load(
            K,
            order = (0, 1, 3, 2), # transpose
            index=(batch_idx, kv_head_idx, 0, j),
            shape=(1, 1, dim_head, TILE_N),
            latency=2
        ).reshape(dim_head, TILE_N) # [dim_head, TILE_N]

        # TILE_M query tokens
        # TILE_N key tokens
        # matmul
        qk_acc = ct.full((TILE_M, TILE_N), 0, dtype=ct.float32)
        qk_acc = ct.mma(q, k, qk_acc)

        key_indices = j * TILE_N + key_offsets
        mask = ct.full((TILE_M, TILE_N), True, dtype=ct.bool_)

        # query tokens only attends to key tokens earlier (≤) in the sequence
        mask = mask & (key_indices <= query_indices) # TODO tiled causal mask
        mask = ct.where(mask, 0, -math.inf) # 0 where True, -inf where False
        qk_acc += mask # [TILE_M, TILE_N]

        # Softmax computation starts
        qk_max = ct.max(qk_acc, axis=-1, keepdims=True)
        qk_max_scaled = qk_max * qk_scale # max input to softmax
        current_max = max(online_max, qk_max_scaled)
    
        qk_acc = qk_acc * qk_scale - current_max
        attn_scores = ct.exp2(qk_acc)
        
        partial_sum = ct.sum(attn_scores, axis=-1, keepdims=True)
        correction_factor = ct.exp2(online_max-current_max)
        online_sum = correction_factor * online_sum + partial_sum
        activation_accumulator * correction_factor
        online_max = current_max
        # Softmax computation ends

        v = ct.load(
            V,
            index=(batch_idx, kv_head_idx, j, 0),
            shape=(1, 1, TILE_N, dim_head),
            latency=4
        ).reshape((TILE_N, dim_head)) # [TILE_N, dim_head]

        # use input dtype for Tensor Core MMA
        attn_scores = attn_scores.astype(Q.dtype)
        activation_accumulator = ct.mma(attn_scores, v, activation_accumulator)

    # divide by partition function, TODO convert to fast math 
    activation_accumulator = ct.truediv(activation_accumulator, online_sum)
    
    activation_accumulator = activation_accumulator.reshape((1, 1, TILE_M, dim_head)).astype(Activation.dtype)
    ct.store(Activation, index=(batch_idx, q_head_idx, bid_x, 0), tile=activation_accumulator)


def launch_flash_mha(Q, K, V):
    """Group Query Attention

    Q [batch, heads, seq_len, dim_head]
    K [batch, kv_heads, seq_len, dim_head]
    V [batch, kv_heads, seq_len, dim_head]

    """

    Q = Q.contiguous()
    K = K.contiguous()
    V = V.contiguous()

    Activation = torch.empty_like(Q)

    batch_size, num_q_heads, seq_len, dim_head = Q.shape
    num_kv_heads = K.shape[1]
    num_q_per_kv = num_q_heads // num_kv_heads  # aka group size

    """
    Tile shape has the following interpretation:
        - given [TILE_M] queries and [TILE_N] keys
        - compute [TILE_M x TILE_N] qk dot products per main-loop iteration
    """
    TILE_M, TILE_N = 64, 64 

    grid_x = (seq_len + TILE_M - 1) // TILE_M
    grid_y = batch_size * num_q_heads
    grid = (grid_x, grid_y, 1)

    ct.launch(
        torch.cuda.current_stream(),
        grid,
        flash_mha_kernel,
        (Q, K, V, Activation,
        num_q_heads, num_q_per_kv, dim_head,
        TILE_M, TILE_N)
    )

    return Activation

# TODO Autotuning
