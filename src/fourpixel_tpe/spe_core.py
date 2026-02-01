"""fourpixel_tpe.spe_core

核心：SPE (3-pixel/4-pixel) 加/解密。

修正說明：
1. 針對區塊像素數無法被 3 或 4 整除的情況（如圖像邊緣），新增「重疊加密 (Overlap)」機制，確保所有像素皆被加密。
2. 移除 4-pixel 核心中對輸入範圍的強制限制，以支援 int16 格式的重疊運算。
"""

import numpy as np

# --- SPE (3-pixel) 加密核心 ---
def encrypt_block_3pixel(block, key):
    a, b, c = block.astype(np.int32)
    d = 255
    s = a + b + c
    a_p, b_p, c_p = 0, 0, 0
    try:
        if 0 < s < d:
            divisor_ac1 = a + c + 1
            if divisor_ac1 == 0:
                a_p, b_p, c_p = a, b, c
            else:
                a_p = (a + key) % divisor_ac1
                divisor_b1 = s - a_p + 1
                if divisor_b1 == 0:
                    b_p = b
                    c_p = s - a_p - b_p
                else:
                    b_p = (b + key) % divisor_b1
                    c_p = s - a_p - b_p
        elif d <= s <= 2 * d:
            term_ac = a + c
            if term_ac < d:
                divisor_ap2a = term_ac + 1
                if divisor_ap2a == 0:
                    a_p = a
                else:
                    a_p = (a + key) % divisor_ap2a
            else:
                divisor_ap2b = (2 * d - term_ac + 1)
                if divisor_ap2b == 0:
                    a_p = a
                else:
                    a_p = (term_ac - d) + ((d - a + key) % divisor_ap2b)

            term_sa = s - a_p
            if term_sa < d:
                divisor_bp2a = term_sa + 1
                if divisor_bp2a == 0:
                    b_p = b
                else:
                    b_p = (b + key) % divisor_bp2a
            else:
                divisor_bp2b = (2 * d - term_sa + 1)
                if divisor_bp2b == 0:
                    b_p = b
                else:
                    b_p = d - ((d - b + key) % divisor_bp2b)
            c_p = s - a_p - b_p
        elif s > 2 * d:
            term_ab = a + b
            divisor_ap3 = (2 * d - term_ab + 1)
            if divisor_ap3 == 0:
                a_p, b_p, c_p = a, b, c
            else:
                a_p = (term_ab - d) + ((d - a + key) % divisor_ap3)
                term_sa_3 = s - a_p
                divisor_bp3 = (2 * d - term_sa_3 + 1)
                if divisor_bp3 == 0:
                    b_p = b
                    c_p = s - a_p - b_p
                else:
                    b_p = d - ((d - c + key) % divisor_bp3)
                    c_p = s - a_p - b_p
        else:
            a_p, b_p, c_p = a, b, c
    except Exception:
        a_p, b_p, c_p = a, b, c
    return np.array([max(0, min(255, a_p)), max(0, min(255, b_p)), max(0, min(255, c_p))], dtype=np.uint8)


# --- SPE (3-pixel) 解密核心 ---
def decrypt_block_3pixel(block_enc, key):
    a_p, b_p, c_p = block_enc.astype(np.int32)
    d = 255
    s = a_p + b_p + c_p
    a, b, c = 0, 0, 0
    try:
        if 0 < s < d:
            b = -1
            divisor_b = s - a_p + 1
            if divisor_b != 0:
                for Kb in range(256):
                    temp_b = (divisor_b) * Kb + b_p - key
                    if 0 <= temp_b <= 255:
                        b = temp_b
                        break
            if b == -1:
                b = b_p 

            a = -1
            divisor_a = s - b + 1
            if divisor_a != 0:
                for Ka in range(256):
                    temp_a = (divisor_a) * Ka + a_p - key
                    if 0 <= temp_a <= 255:
                        a = temp_a
                        break
            if a == -1:
                a = a_p
            c = s - a - b
        elif d <= s <= 2 * d:
            b = -1
            term_sa = s - a_p
            divisor_b1 = term_sa + 1
            divisor_b2 = 2 * d - term_sa + 1
            for K in range(256):
                temp_b = -1
                if term_sa < d:
                    if divisor_b1 != 0:
                        temp_b = divisor_b1 * K + b_p - key
                    else:
                        temp_b = b_p
                        break
                else:
                    if divisor_b2 != 0:
                        temp_b = key + b_p - divisor_b2 * K
                    else:
                        temp_b = b_p
                        break
                if 0 <= temp_b <= 255:
                    b = temp_b
                    break
            if b == -1:
                b = b_p

            a = -1
            term_sb = s - b
            divisor_a1 = term_sb + 1
            divisor_a2 = 2 * d - term_sb + 1
            for K in range(256):
                temp_a = -1
                if term_sb < d:
                    if divisor_a1 != 0:
                        temp_a = divisor_a1 * K + a_p - key
                    else:
                        temp_a = a_p
                        break
                else:
                    if divisor_a2 != 0:
                        temp_a = (key - a_p + term_sb) - divisor_a2 * K
                    else:
                        temp_a = a_p
                        break
                if 0 <= temp_a <= 255:
                    a = temp_a
                    break
            if a == -1:
                a = a_p
            c = s - a - b
        elif s > 2 * d:
            c = -1
            term_sa_3 = s - a_p
            divisor_c3 = 2 * d - term_sa_3 + 1
            for K in range(256):
                temp_c = -1
                if divisor_c3 != 0:
                    temp_c = key + b_p - divisor_c3 * K
                else:
                    temp_c = c_p
                    break
                if 0 <= temp_c <= 255:
                    c = temp_c
                    break
            if c == -1:
                c = c_p

            a = -1
            term_sc = s - c
            divisor_a3 = 2 * d - term_sc + 1
            for K in range(256):
                temp_a = -1
                if divisor_a3 != 0:
                    temp_a = (key - a_p + term_sc) - divisor_a3 * K
                else:
                    temp_a = a_p
                    break
                if 0 <= temp_a <= 255:
                    a = temp_a
                    break
            if a == -1:
                a = a_p
            b = s - a - c
        else:
            a, b, c = a_p, b_p, c_p
    except Exception:
        a, b, c = a_p, b_p, c_p
    return np.array([max(0, min(255, a)), max(0, min(255, b)), max(0, min(255, c))], dtype=np.uint8)


# --- SPE (4-pixel) 加密核心 ---
def encrypt_block_4pixel(block, key):
    """
    Encrypts a block (uint8 or int16) using 4-pixel SPE.
    Returns raw int64 result.
    """
    if not isinstance(block, np.ndarray):
        block = np.array(block)
    
    # Check size
    if block.size != 4:
        return block.astype(np.int64)

    # Note: Removed the strict 0-255 clipping check here to allow
    # "overlap encryption" where input might be int16 (already encrypted pixels).
    # The math handles larger sums via the 'else' branch (s > 3*e).

    a, b, c, d_val = block.astype(np.int64)
    r = int(key)
    e = 256
    a_, b_, c_, d_ = a, b, c, d_val

    try:
        s = a + b + c + d_val
        if 0 <= s < e:
            s1 = a + b
            divisor1 = s1 + 1
            if divisor1 == 0: raise ValueError
            a_ = (a + r) % divisor1
            b_ = s1 - a_
            s2 = s - s1
            divisor2 = s2 + 1
            if divisor2 == 0: raise ValueError
            c_ = (c + r) % divisor2
            d_ = s - a_ - b_ - c_
        elif e <= s <= 2 * e:
            s1 = a + b
            if s1 < e:
                a_ = (a + r) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                if divisor1b == 0: raise ValueError
                a_ = (s1 - e) + ((e - a + r) % divisor1b)
            b_ = s1 - a_
            s2 = s - s1
            if s2 < e:
                c_ = (c + r) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                if divisor2b == 0: raise ValueError
                c_ = e - ((e - c + r) % divisor2b)
            d_ = s - a_ - b_ - c_
        elif 2 * e < s <= 3 * e:
            s1 = a + c
            if s1 < e:
                a_ = (a + r) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                if divisor1b == 0: raise ValueError
                a_ = (s1 - e) + ((e - a + r) % divisor1b)
            c_ = s1 - a_
            s2 = s - s1
            if s2 < e:
                b_ = (b + r) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                if divisor2b == 0: raise ValueError
                b_ = e - ((e - b + r) % divisor2b)
            d_ = s - a_ - b_ - c_
        else:  # s > 3 * e (Also handles large int16 inputs)
            s1 = b + c
            if s1 < e:
                b_ = (b + r) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                if divisor1b == 0: raise ValueError
                b_ = (s1 - e) + ((e - b + r) % divisor1b)
            c_ = s1 - b_
            s2 = s - s1
            if s2 < e:
                a_ = (a + r) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                if divisor2b == 0: raise ValueError
                a_ = e - ((e - a + r) % divisor2b)
            d_ = s - a_ - b_ - c_
    except Exception:
        pass

    return np.array([a_, b_, c_, d_], dtype=np.int64)


# --- SPE (4-pixel) 解密核心 ---
def decrypt_block_4pixel(block_enc_int, key):
    """
    Decrypts an int64/int16 block using 4-pixel SPE.
    """
    if not isinstance(block_enc_int, np.ndarray):
        block_enc_int = np.array(block_enc_int)
    if block_enc_int.size != 4:
        return np.clip(block_enc_int, 0, 255).astype(np.uint8)

    a_, b_, c_, d_ = block_enc_int.astype(np.int64)
    r = int(key)
    e = 256
    a, b, c, d = a_, b_, c_, d_

    try:
        s = a_ + b_ + c_ + d_
        if 0 <= s < e:
            s1 = a_ + b_
            divisor1 = s1 + 1
            a = (a_ - r % divisor1 + divisor1) % divisor1
            b = s1 - a
            s2 = s - s1
            divisor2 = s2 + 1
            c = (c_ - r % divisor2 + divisor2) % divisor2
            d = s - a - b - c
        elif e <= s <= 2 * e:
            s1 = a_ + b_
            if s1 < e:
                a = (a_ - r % (s1 + 1) + (s1 + 1)) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                temp_mod_arg = a_ - s1 + e - r
                a = e - ((temp_mod_arg % divisor1b + divisor1b) % divisor1b)
            b = s1 - a
            s2 = s - s1
            if s2 < e:
                c = (c_ - r % (s2 + 1) + (s2 + 1)) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                temp_mod_arg = e - c_ - r
                c = e - ((temp_mod_arg % divisor2b + divisor2b) % divisor2b)
            d = s - a - b - c
        elif 2 * e < s <= 3 * e:
            s1 = a_ + c_
            if s1 < e:
                a = (a_ - r % (s1 + 1) + (s1 + 1)) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                temp_mod_arg = a_ - s1 + e - r
                a = e - ((temp_mod_arg % divisor1b + divisor1b) % divisor1b)
            c = s1 - a
            s2 = s - s1
            if s2 < e:
                b = (b_ - r % (s2 + 1) + (s2 + 1)) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                temp_mod_arg = e - b_ - r
                b = e - ((temp_mod_arg % divisor2b + divisor2b) % divisor2b)
            d = s - a - b - c
        else:  # s > 3 * e
            s1 = b_ + c_
            if s1 < e:
                b = (b_ - r % (s1 + 1) + (s1 + 1)) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                temp_mod_arg = b_ - s1 + e - r
                b = e - ((temp_mod_arg % divisor1b + divisor1b) % divisor1b)
            c = s1 - b
            s2 = s - s1
            if s2 < e:
                a = (a_ - r % (s2 + 1) + (s2 + 1)) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                temp_mod_arg = e - a_ - r
                a = e - ((temp_mod_arg % divisor2b + divisor2b) % divisor2b)
            d = s - a - b - c
    except Exception:
        pass

    # 注意：這裡不強制 clip 回 0-255，保留 int64 範圍以支援多層加密的還原
    # 外部 wrapper 會負責最終的轉型
    return np.array([a, b, c, d], dtype=np.int64)


# --- Block Processing Wrappers (3-pixel) ---
def spe_encrypt_3px_block(flat_block_uint8, key):
    encrypted_block = np.zeros_like(flat_block_uint8)
    n = len(flat_block_uint8)
    
    # 1. Main loop (divisible by 3)
    limit = n - (n % 3)
    for i in range(0, limit, 3):
        encrypted_block[i : i + 3] = encrypt_block_3pixel(flat_block_uint8[i : i + 3], key)
        
    # 2. Handle leftovers (Overlap Encryption)
    if n % 3 != 0:
        # If leftovers exist, borrow from the end of the encrypted part
        # to form a group of 3.
        # Ex: process [n-3 : n], which overlaps with the last group.
        if n >= 3:
            remainder_group = np.zeros(3, dtype=np.uint8)
            # Fill from previously encrypted part + leftovers
            # Indices: n-3, n-2, n-1
            # Note: The part from n-3 to limit is already encrypted. 
            # The part from limit to n is raw.
            # We take the combined slice and encrypt it.
            
            # Construct the group from the current state of 'encrypted_block' (which has raw leftovers at end)
            # Copy raw leftovers first
            encrypted_block[limit : n] = flat_block_uint8[limit : n]
            
            group_slice = encrypted_block[n-3 : n]
            encrypted_block[n-3 : n] = encrypt_block_3pixel(group_slice, key)
        else:
            # Block is tiny (< 3 pixels), cannot encrypt with 3px SPE.
            encrypted_block[limit : n] = flat_block_uint8[limit : n]
            
    return encrypted_block

def spe_decrypt_3px_block(flat_encrypted_block_uint8, key):
    decrypted_block = flat_encrypted_block_uint8.copy()
    n = len(flat_encrypted_block_uint8)
    limit = n - (n % 3)

    # 1. Decrypt leftovers (Reverse order: Overlap first)
    if n % 3 != 0:
        if n >= 3:
            group_slice = decrypted_block[n-3 : n]
            decrypted_block[n-3 : n] = decrypt_block_3pixel(group_slice, key)
        # If n < 3, it was skipped during encryption, so do nothing.

    # 2. Main loop
    for i in range(0, limit, 3):
        decrypted_block[i : i + 3] = decrypt_block_3pixel(decrypted_block[i : i + 3], key)
            
    return decrypted_block


# --- Block Processing Wrappers (4-pixel) ---
# --------------------------------------------------------------------------
# 4px SPE wrappers (Hybrid Grouping; no overlap)
# --------------------------------------------------------------------------
# Why this exists:
#   In the original paper-style implementation, blocks are assumed to have
#   a pixel count divisible by 4 (e.g., b×b with b even, and images sized so
#   that all blocks are full). Once we support arbitrary image sizes, the
#   boundary blocks (rightmost / bottom) can have pixel counts not divisible
#   by 4. The previous "overlap" strategy re-encrypted already encrypted
#   int16 values, which can produce out-of-range ciphertext values and
#   visible artifacts after uint8 preview clipping (e.g., a bright/white edge).
#
#   This refactor uses a deterministic Hybrid Grouping: cover the 1-D block
#   with 4-pixel groups where possible, and use 3-pixel groups for the tail
#   when n%4 != 0, so that every pixel is encrypted exactly once.
#
#   For tiny blocks with n in {1,2,5} where 3/4 grouping is impossible, we
#   fall back to a simple reversible (p + key) mod 256 per-pixel transform.
#   These cases only occur for extremely thin boundary blocks and are
#   negligible in typical benchmarking images, but they avoid plaintext leak.

def _fallback_add_enc_u8_to_i16(flat_u8: np.ndarray, key: int) -> np.ndarray:
    """Reversible per-pixel fallback for very small tails (encrypt).

    NOTE: This is *not* sum-preserving. It is only used for pathological
    small blocks where 3/4-group partitioning is impossible (n in {1,2,5}).
    """
    k = int(key) & 0xFF
    return ((flat_u8.astype(np.int16) + k) & 0xFF).astype(np.int16)


def _fallback_add_dec_i16_to_u8(flat_i16: np.ndarray, key: int) -> np.ndarray:
    """Inverse of _fallback_add_enc_u8_to_i16 (decrypt)."""
    k = int(key) & 0xFF
    return ((flat_i16.astype(np.int64) - k) % 256).astype(np.uint8)


def _hybrid_plan_4px(n: int) -> tuple[int, int, int]:
    """Plan a 4px-mode block of length n as (n4, n3, n_fallback).

    - n4: number of pixels processed by 4px groups (multiple of 4)
    - n3: number of pixels processed by 3px groups (multiple of 3)
    - n_fallback: remaining pixels (only possible for n in {1,2,5})
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0, 0, 0

    rem = n % 4
    if rem == 0:
        return n, 0, 0
    if rem == 1:
        # Use 3+3+3 at the tail (9 pixels) when possible: n = 4k + 9
        if n >= 9:
            return n - 9, 9, 0
        # n is 1 or 5
        if n >= 4:
            return 4, 0, n - 4  # 5 -> 4 + 1(fallback)
        return 0, 0, n          # 1 -> fallback
    if rem == 2:
        # Tail as 3+3 (6 pixels): n = 4k + 6
        if n >= 6:
            return n - 6, 6, 0
        return 0, 0, n          # 2 -> fallback
    # rem == 3
    # Tail as 3 pixels: n = 4k + 3 (works for n>=3)
    if n >= 3:
        return n - 3, 3, 0
    return 0, 0, n


def spe_encrypt_4px_block(flat_block_uint8: np.ndarray, key: int) -> np.ndarray:
    """Apply 4px SPE to an 1-D uint8 block. Returns int16 ciphertext.

    Hybrid Grouping rule (deterministic, metadata-free):
      - If n % 4 == 0: use all 4px groups
      - If n % 4 == 1: use ... + (3,3,3) tail  (i.e., 4k + 9)
      - If n % 4 == 2: use ... + (3,3) tail    (i.e., 4k + 6)
      - If n % 4 == 3: use ... + (3) tail      (i.e., 4k + 3)

    For n in {1,2,5}, we use a tiny reversible fallback transform.
    """
    n = int(flat_block_uint8.size)
    out = np.empty(n, dtype=np.int16)
    if n == 0:
        return out

    n4, n3, nfb = _hybrid_plan_4px(n)

    # 4px groups
    for i in range(0, n4, 4):
        grp = flat_block_uint8[i:i + 4].astype(np.int16, copy=False)
        out[i:i + 4] = encrypt_block_4pixel(grp, key).astype(np.int16)

    # 3px tail groups
    tail3_start = n4
    for j in range(tail3_start, tail3_start + n3, 3):
        grp3 = flat_block_uint8[j:j + 3]
        out[j:j + 3] = encrypt_block_3pixel(grp3, key).astype(np.int16)

    # fallback tail (n in {1,2,5})
    if nfb:
        fb_start = n4 + n3
        out[fb_start:] = _fallback_add_enc_u8_to_i16(flat_block_uint8[fb_start:], key)

    return out


def spe_decrypt_4px_block(flat_encrypted_block_int16: np.ndarray, key: int) -> np.ndarray:
    """Inverse of spe_encrypt_4px_block. Input is int16 ciphertext; output is uint8."""
    n = int(flat_encrypted_block_int16.size)
    out = np.empty(n, dtype=np.uint8)
    if n == 0:
        return out

    n4, n3, nfb = _hybrid_plan_4px(n)

    # 4px groups
    for i in range(0, n4, 4):
        grp = flat_encrypted_block_int16[i:i + 4].astype(np.int16, copy=False)
        out[i:i + 4] = decrypt_block_4pixel(grp, key)

    # 3px tail groups
    tail3_start = n4
    for j in range(tail3_start, tail3_start + n3, 3):
        grp3 = flat_encrypted_block_int16[j:j + 3].astype(np.uint8, copy=False)
        out[j:j + 3] = decrypt_block_3pixel(grp3, key)

    # fallback tail (n in {1,2,5})
    if nfb:
        fb_start = n4 + n3
        out[fb_start:] = _fallback_add_dec_i16_to_u8(flat_encrypted_block_int16[fb_start:], key)

    return out
