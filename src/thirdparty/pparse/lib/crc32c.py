"""Incremental Castagnoli CRC-32 and the TensorFlow/LevelDB storage mask."""

_POLYNOMIAL = 0x82F63B78
_MASK = 0xFFFFFFFF


def _table_entry(value: int) -> int:
    for _ in range(8):
        value = (value >> 1) ^ (_POLYNOMIAL if value & 1 else 0)
    return value


_TABLE = tuple(_table_entry(value) for value in range(256))


def crc32c(data: bytes, previous: int = 0) -> int:
    """Return CRC32C, continuing from a previously returned CRC if supplied."""
    crc = previous ^ _MASK
    for byte in data:
        crc = _TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ _MASK


def mask_crc32c(crc: int) -> int:
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & _MASK
