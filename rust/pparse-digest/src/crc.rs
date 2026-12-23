//! Table-driven reflected CRC-32 variants.

const fn make_table(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static IEEE: [u32; 256] = make_table(0xEDB8_8320);
static CASTAGNOLI: [u32; 256] = make_table(0x82F6_3B78);

fn feed(table: &[u32; 256], state: u32, data: &[u8]) -> u32 {
    let mut c = state;
    for &b in data {
        c = table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

macro_rules! crc_type {
    ($name:ident, $table:ident, $oneshot:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug)]
        pub struct $name {
            state: u32,
        }

        impl $name {
            pub const fn new() -> Self {
                Self { state: 0xFFFF_FFFF }
            }

            /// Resume from a previously finalized checksum value.
            pub const fn from_value(value: u32) -> Self {
                Self { state: !value }
            }

            pub fn update(&mut self, data: &[u8]) {
                self.state = feed(&$table, self.state, data);
            }

            /// The checksum of everything fed so far; the hasher stays usable.
            pub const fn value(&self) -> u32 {
                !self.state
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        /// One-shot checksum of `data`.
        pub fn $oneshot(data: &[u8]) -> u32 {
            let mut h = $name::new();
            h.update(data);
            h.value()
        }
    };
}

crc_type!(Crc32, IEEE, crc32, "CRC-32/IEEE (zlib, zip, gzip).");
crc_type!(Crc32c, CASTAGNOLI, crc32c, "CRC-32C (Castagnoli).");
