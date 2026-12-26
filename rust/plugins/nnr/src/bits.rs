//! Fields of bits, the highest first, and Exp-Golomb codes.

use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The bytes that are there end before the header does.
    More,
    Bad(&'static str),
    /// The syntax is known, or was never seen, but is not read.
    Unsupported(&'static str),
}

pub type Res<T> = Result<T, Stop>;

pub struct Bits<'a> {
    pub data: &'a [u8],
    pub at: usize,
}

impl Bits<'_> {
    fn left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.at)
    }

    /// At most 57 bits.
    pub fn u(&mut self, n: usize) -> Res<u64> {
        if n > self.left() {
            return Err(Stop::More);
        }
        let mut v = 0;
        for b in self.data.iter().skip(self.at / 8).take((self.at % 8 + n).div_ceil(8)) {
            v = v << 8 | u64::from(*b);
        }
        self.at += n;
        Ok((v >> ((8 - self.at % 8) % 8)) & ((1 << n) - 1))
    }

    pub fn flag(&mut self) -> Res<bool> {
        Ok(self.u(1)? == 1)
    }

    pub fn i(&mut self, n: usize) -> Res<i64> {
        let v = self.u(n)? as i64;
        Ok(if v >> (n - 1) == 1 { v - (1 << n) } else { v })
    }

    pub fn ue(&mut self, mut k: usize) -> Res<u64> {
        let (mut v, first) = (0u64, k);
        while !self.flag()? {
            v += 1 << k;
            k += 1;
            if k - first > 32 {
                return Err(Stop::Bad("a number in the header is too long"));
            }
        }
        Ok(v + self.u(k)?)
    }

    pub fn ie(&mut self, k: usize) -> Res<i64> {
        let v = self.ue(k)? as i64;
        Ok(if v & 1 == 1 { (v + 1) >> 1 } else { -(v >> 1) })
    }

    /// A 1 and zeros up to the next byte.
    pub fn align(&mut self) -> Res<()> {
        let n = 8 - self.at % 8;
        if self.u(n)? == 1 << (n - 1) { Ok(()) } else { Err(Stop::Bad("the header is not filled up to a whole byte")) }
    }

    pub fn string(&mut self) -> Res<Vec<u8>> {
        if self.at % 8 != 0 {
            return Err(Stop::Bad("a name does not begin with a byte"));
        }
        let rest = self.data.get(self.at / 8..).unwrap_or(&[]);
        let n = rest.iter().position(|b| *b == 0).ok_or(Stop::More)?;
        self.at += (n + 1) * 8;
        Ok(rest[..n].to_vec())
    }

    /// A number of things with at least so many bits each.
    pub fn count(&mut self, n: u64, limit: u64, bits: u64) -> Res<usize> {
        if n > limit {
            return Err(Stop::Bad("the header counts more things than are allowed"));
        }
        if n * bits > self.left() as u64 { Err(Stop::More) } else { Ok(n as usize) }
    }
}
