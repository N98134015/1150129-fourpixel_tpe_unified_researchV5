import numpy as np

from fourpixel_tpe.tpe import TPEConfig, encrypt_image, decrypt_image
from fourpixel_tpe.metrics import block_sum_mse
from fourpixel_tpe.io_utils import cipher_preview_u8


def _cfg(spe_mode: str, block_size: int, key_kind: str, perm_kind: str) -> TPEConfig:
    master = "00" * 32  # 256-bit all-zero key (for deterministic tests)
    return TPEConfig(
        spe_mode=spe_mode,
        block_size=block_size,
        key_schedule_kind=key_kind,
        key_schedule_cfg={
            "kind": key_kind,
            "master_key_hex": master,
            "image_id": "unit_test",
            "mode": "continuous",
            "burn_in": 8,
            "lattice_size": 8,
        },
        perm_kind=perm_kind,
        perm_cfg={
            "kind": perm_kind,
            "master_key_hex": master,
            "image_id": "unit_test",
            "seed_mode": "continuous",
            "burn_in": 8,
            "lattice_size": 8,
        },
        channel_mode="shared",
    )


def test_roundtrip_grayscale_non_divisible():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(41, 39), dtype=np.uint8)  # not divisible by typical block sizes
    cfg = _cfg("4px", 16, "mcml", "ijcml")
    cipher = encrypt_image(img, cfg)
    dec = decrypt_image(cipher, cfg)
    assert dec.dtype == np.uint8
    assert np.array_equal(dec, img)

    # block sum should be preserved on raw cipher
    bsm = block_sum_mse(img, cipher, block_size=cfg.block_size)
    assert bsm["blocksum_max_abs"] == 0.0


def test_roundtrip_rgb():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(64, 63, 3), dtype=np.uint8)
    cfg = _cfg("3px", 8, "logistic", "logistic")
    cipher = encrypt_image(img, cfg)
    dec = decrypt_image(cipher, cfg)
    assert np.array_equal(dec, img)

    bsm = block_sum_mse(img, cipher, block_size=cfg.block_size)
    assert bsm["blocksum_max_abs"] == 0.0


def test_cipher_preview_shape():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    cfg = _cfg("4px", 16, "logistic", "logistic")
    cipher = encrypt_image(img, cfg)
    prev = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)
    assert prev.dtype == np.uint8
    assert prev.shape == img.shape
