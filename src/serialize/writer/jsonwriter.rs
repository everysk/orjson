// SPDX-License-Identifier: MPL-2.0
// Copyright ijl (2026)

/// Writing into a buffer whose capacity the caller has already secured.
///
/// Reserving capacity is deliberately not part of this trait: `SmallFixedBuffer`
/// cannot grow, so a growable-only method here would have to panic for it, and
/// the release profile aborts on panic. Growth lives on `BytesWriter` instead,
/// which makes that mistake a compile error rather than a dead interpreter.
pub(crate) unsafe trait JsonWriter {
    fn as_mut_buffer_ptr(&mut self) -> *mut u8;

    unsafe fn advance_mut(&mut self, cnt: usize);

    fn remaining_mut(&self) -> usize;

    fn put_null(&mut self);

    fn put_u8(&mut self, value: u8);

    fn put_bytes(&mut self, val: u8, cnt: usize);

    fn put_slice(&mut self, src: &[u8]);

    fn quote(&mut self);
}
