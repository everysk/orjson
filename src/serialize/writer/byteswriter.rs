// SPDX-License-Identifier: MPL-2.0
// Copyright ijl (2020-2026)

use super::jsonwriter::JsonWriter;
use crate::ffi::{PyBytes_FromStringAndSize, PyObject};
use crate::serialize::SerializeError;
use crate::util::usize_to_isize;
use core::ptr::NonNull;

#[cfg(CPython)]
const BUFFER_LENGTH: usize = 4096 - core::mem::size_of::<crate::ffi::PyBytesObject>();

#[cfg(not(CPython))]
const BUFFER_LENGTH: usize = 4096;

const OVERALLOCATION: usize = 64;
const MINIMUM_RESERVE: usize = OVERALLOCATION * 2;
const MAX_CAPACITY: usize = (isize::MAX as usize) - 1;
// everysk: a str of this size or more is scanned for characters to escape, so
// that it can get its own length and not 8 times its length. A smaller str
// reserves 8 times its length, as in 3.13.0: that reservation stays at 32 MiB
// or less, which the allocator gives with no new pages, and the scan would
// cost as much as the write of the str.
const LARGE_STR: usize = 4 * 1024 * 1024 - 4096;

pub(crate) struct BytesWriter {
    #[cfg(CPython)]
    bytes: *mut crate::ffi::PyBytesObject,
    #[cfg(not(CPython))]
    bytes: *mut u8,
    cap: usize,
    len: usize,
    indent: usize,
    // everysk: `cap` less the space that the open containers are owed. See
    // `enter_container`.
    avail: usize,
}

impl BytesWriter {
    #[inline]
    pub fn new() -> Result<Self, SerializeError> {
        let writer = BytesWriter {
            cap: BUFFER_LENGTH,
            len: 0,
            indent: 0,
            avail: BUFFER_LENGTH,
            #[cfg(CPython)]
            bytes: unsafe {
                PyBytes_FromStringAndSize(core::ptr::null_mut(), usize_to_isize(BUFFER_LENGTH))
                    .cast::<crate::ffi::PyBytesObject>()
            },
            #[cfg(not(CPython))]
            bytes: unsafe { crate::ffi::PyMem_Malloc(BUFFER_LENGTH).cast::<u8>() },
        };
        if writer.bytes.is_null() {
            return Err(SerializeError::AllocationFailed);
        }
        Ok(writer)
    }

    // `self.bytes` is null after any of the release paths below, and both
    // Py_XDECREF and PyMem_Free are no-ops on null, so releasing twice is safe.
    #[cfg(CPython)]
    pub fn abort(&mut self) {
        unsafe {
            crate::ffi::Py_XDECREF(self.bytes.cast::<PyObject>());
        }
        self.bytes = core::ptr::null_mut();
    }

    #[cfg(not(CPython))]
    pub fn abort(&mut self) {
        unsafe {
            crate::ffi::PyMem_Free(self.bytes.cast::<core::ffi::c_void>());
        }
        self.bytes = core::ptr::null_mut();
    }

    fn append_and_terminate(&mut self, append: bool) -> Result<(), SerializeError> {
        if append {
            self.reserve(1)?;
            unsafe {
                core::ptr::write(self.buffer_ptr(), b'\n');
            }
            self.len += 1;
        }
        // CPython allocates an extra byte for the NUL terminator.
        #[cfg(CPython)]
        unsafe {
            core::ptr::write(self.buffer_ptr(), 0);
        }
        Ok(())
    }

    #[cfg(CPython)]
    #[inline]
    pub fn finish(&mut self, append: bool) -> Result<NonNull<PyObject>, SerializeError> {
        self.append_and_terminate(append)?;
        // everysk: set the size and do not reallocate. 3.13.0 calls
        // `_PyBytes_Resize` after `Py_SET_SIZE`, and that call returns at once
        // because the size did not change, so 3.13.0 does not reallocate
        // either. A reallocation to release the unused capacity costs more
        // than the serialization of a small or medium document.
        unsafe {
            crate::ffi::Py_SET_SIZE(
                self.bytes.cast::<crate::ffi::PyVarObject>(),
                usize_to_isize(self.len),
            );
        }
        Ok(unsafe { NonNull::new_unchecked(self.bytes.cast::<PyObject>()) })
    }

    #[cfg(not(CPython))]
    #[inline]
    pub fn finish(&mut self, append: bool) -> Result<NonNull<PyObject>, SerializeError> {
        self.append_and_terminate(append)?;
        unsafe {
            let bytes = PyBytes_FromStringAndSize(
                self.bytes.cast::<i8>().cast_const(),
                usize_to_isize(self.len),
            );
            let bytes = NonNull::new(bytes).ok_or(SerializeError::AllocationFailed)?;
            crate::ffi::PyMem_Free(self.bytes.cast::<core::ffi::c_void>());
            self.bytes = core::ptr::null_mut();
            Ok(bytes)
        }
    }

    #[cfg(CPython)]
    #[inline]
    const fn buffer_ptr(&self) -> *mut u8 {
        unsafe { (&raw mut (*self.bytes).ob_sval).cast::<u8>().add(self.len) }
    }

    #[cfg(not(CPython))]
    #[inline]
    const fn buffer_ptr(&self) -> *mut u8 {
        debug_assert!(!self.bytes.is_null());
        unsafe { self.bytes.add(self.len) }
    }

    #[cfg(CPython)]
    #[inline]
    pub fn resize(&mut self, len: usize) -> Result<(), SerializeError> {
        let result = unsafe {
            crate::ffi::_PyBytes_Resize(
                (&raw mut self.bytes).cast::<*mut PyObject>(),
                usize_to_isize(len),
            )
        };
        if result != 0 {
            return Err(SerializeError::AllocationFailed);
        }
        let owed = self.owed();
        self.cap = len;
        self.avail = len.saturating_sub(owed);
        Ok(())
    }

    #[cfg(not(CPython))]
    #[inline]
    pub fn resize(&mut self, len: usize) -> Result<(), SerializeError> {
        let bytes = unsafe {
            crate::ffi::PyMem_Realloc(self.bytes.cast::<core::ffi::c_void>(), len).cast::<u8>()
        };
        if bytes.is_null() {
            return Err(SerializeError::AllocationFailed);
        }
        self.bytes = bytes;
        let owed = self.owed();
        self.cap = len;
        self.avail = len.saturating_sub(owed);
        Ok(())
    }

    #[inline(never)]
    fn grow(&mut self, len: usize) -> Result<(), SerializeError> {
        if len >= MAX_CAPACITY {
            return Err(SerializeError::OutputTooLarge);
        }
        let mut cap = self.cap;
        while len >= cap {
            cap = cap.saturating_mul(2).min(MAX_CAPACITY);
        }
        self.resize(cap)
    }

    #[cfg(feature = "inline_int")]
    #[inline]
    pub fn put_bool(&mut self, val: bool) {
        debug_assert!(self.cap.saturating_sub(self.len) > 8);
        unsafe {
            const TRUE: (u64, usize) = (u64::from_ne_bytes(*b"true0000"), 4);
            const FALSE: (u64, usize) = (u64::from_ne_bytes(*b"false000"), 5);
            let (pattern, len) = core::hint::select_unpredictable(val, TRUE, FALSE);
            #[allow(clippy::cast_ptr_alignment)]
            core::ptr::write_unaligned(self.buffer_ptr().cast::<u64>(), pattern);
            self.advance_mut(len);
        }
    }

    #[cfg(not(feature = "inline_int"))]
    #[inline]
    pub fn put_bool(&mut self, val: bool) {
        debug_assert!(self.cap.saturating_sub(self.len) > 8);
        self.put_slice(core::hint::select_unpredictable(val, b"true", b"false"));
    }

    #[inline(always)]
    pub fn indent(&mut self) {
        self.indent += INDENT;
    }

    #[inline(always)]
    pub fn dedent(&mut self) {
        self.indent -= INDENT;
    }

    #[inline(always)]
    pub fn put_indent(&mut self) {
        self.put_bytes(b' ', self.indent);
    }

    /// Secures capacity for `len` more bytes, growing the buffer if needed.
    ///
    /// Inherent rather than part of `JsonWriter` so that the fixed-size writers
    /// cannot be asked to grow; see the trait's documentation.
    #[inline(always)]
    pub fn reserve(&mut self, len: usize) -> Result<(), SerializeError> {
        if len >= self.cap.saturating_sub(self.len) {
            cold_path!();
            self.grow(self.len.saturating_add(len))?;
        }
        Ok(())
    }

    // everysk: how the writer stays in bounds without a check for each token.
    //
    // A container reserves, once, the space for all of its items of bounded
    // size (int, float, bool, None, date and time types, UUID: each much
    // smaller than the per-item estimate) with their separators and its
    // closing delimiter. The sum of these reservations for the containers
    // that are open is what they are "owed"; `avail` is `cap` less that sum.
    // A value of unbounded size (str, a nested container, a Fragment, a big
    // integer) checks its own maximum output against `avail`, not `cap`, so
    // when it ends the space that the open containers count on is still free.
    // The bounded values and the separators then need no check.
    //
    // Exception: a NumPy array, a NumPy scalar and a dataclass check against
    // `cap` (`reserve_array`, `reserve_delimiter`, `reserve_minimum`), so they
    // can write into the space that the open containers are owed. They are
    // safe only because `serialize_unlikely` calls `reserve_owed` after each
    // of them. A new caller of these writers must also call `reserve_owed`
    // after the value.

    /// Reserves `width` bytes for the bounded items of a container that opens,
    /// on top of what the open containers are owed. Returns `width` for
    /// `leave_container`.
    #[inline(always)]
    pub fn enter_container(&mut self, width: usize) -> Result<usize, SerializeError> {
        if self.len.saturating_add(width) >= self.avail {
            cold_path!();
            self.grow(self.len.saturating_add(width).saturating_add(self.owed()))?;
        }
        // No underflow: `len + width` is below `avail`.
        self.avail -= width;
        Ok(width)
    }

    /// Gives back the reservation of a container that closed. `width` is the
    /// value that `enter_container` returned.
    #[inline(always)]
    pub fn leave_container(&mut self, width: usize) {
        self.avail += width;
        // The values of the container that closed used only its own
        // reservation, not the space of the containers that are still open.
        debug_assert!(self.len <= self.avail);
    }

    /// The space that the open containers are owed.
    #[inline(always)]
    fn owed(&self) -> usize {
        self.cap - self.avail
    }

    /// Reserves `len` bytes for a value of unbounded size and keeps free what
    /// the open containers are owed.
    #[inline(always)]
    pub fn reserve_value(&mut self, len: usize) -> Result<(), SerializeError> {
        if self.len.saturating_add(len) >= self.avail {
            cold_path!();
            self.grow(self.len.saturating_add(len).saturating_add(self.owed()))?;
        }
        Ok(())
    }

    /// Restores what the open containers are owed after a value that did its
    /// own reservations.
    #[inline(always)]
    pub fn reserve_owed(&mut self) -> Result<(), SerializeError> {
        self.reserve_value(MINIMUM_RESERVE)
    }

    #[inline(always)]
    pub fn write_escaped_str(&mut self, value: &str) -> Result<(), SerializeError> {
        // At most 8 bytes of output for each byte, plus the quotes and the
        // formatter's final vector store.
        // everysk: on 64-bit, plain arithmetic, as in 3.13.0: a str is far
        // smaller than 2^61 bytes, so 8 times its length fits, and `len` is
        // below `cap`, which is below isize::MAX. On 32-bit, a str of 512 MiB
        // or more makes 8 times its length wrap, so the arithmetic saturates
        // and `grow` gives OutputTooLarge. `cfg!` is a constant, so the 64-bit
        // build has no extra instruction.
        let (need, end) = if cfg!(target_pointer_width = "64") {
            let need = value.len() * 8 + 32;
            (need, self.len + need)
        } else {
            let need = value.len().saturating_mul(8).saturating_add(32);
            (need, self.len.saturating_add(need))
        };
        if end >= self.avail {
            // everysk: out of line, to keep the callers small. This function
            // is inlined in every container loop.
            cold_path!();
            self.reserve_str(value, need)?;
        }
        self.len += super::format_escaped_str(self, value);
        Ok(())
    }

    /// Grows the buffer for a str. A str of `LARGE_STR` or more with no character
    /// to escape gets its own length, not 8 times its length.
    #[cold]
    #[inline(never)]
    fn reserve_str(&mut self, value: &str, need: usize) -> Result<(), SerializeError> {
        let len = value.len();
        let max_escaped_reservation = need.saturating_add(self.owed());
        // Check size and capacity first so most strings skip the escape scan.
        if len < LARGE_STR
            || len <= self.cap
            || self.len.saturating_add(max_escaped_reservation) >= MAX_CAPACITY
            || value.as_bytes().chunks(256).any(|block| {
                // Check every byte in this block so the compiler can vectorize the scan.
                block.iter().copied().fold(false, |found, byte| {
                    found | (byte < 0x20) | (byte == b'"') | (byte == b'\\')
                })
            })
        {
            self.grow(self.len.saturating_add(max_escaped_reservation))
        } else {
            // Allow space for quotes, the formatter's final vector store, and delimiters.
            self.resize(self.len + len + 2 * MINIMUM_RESERVE + self.owed())
        }
    }

    /// Reserves the space for one delimiter or separator with its indent,
    /// one level deeper than the current indent at most.
    #[inline]
    pub fn reserve_delimiter(&mut self) -> Result<(), SerializeError> {
        self.reserve(
            MINIMUM_RESERVE
                .saturating_add(self.indent)
                .saturating_add(INDENT),
        )
    }

    #[inline]
    pub fn reserve_minimum(&mut self) -> Result<(), SerializeError> {
        self.reserve(MINIMUM_RESERVE)
    }
}

const INDENT: usize = 2;

unsafe impl JsonWriter for BytesWriter {
    #[inline]
    fn as_mut_buffer_ptr(&mut self) -> *mut u8 {
        self.buffer_ptr()
    }

    #[inline]
    unsafe fn advance_mut(&mut self, cnt: usize) {
        self.len += cnt;
    }

    #[inline]
    fn remaining_mut(&self) -> usize {
        self.cap.saturating_sub(self.len)
    }

    #[inline]
    fn put_u8(&mut self, value: u8) {
        debug_assert!(self.remaining_mut() > 8);
        unsafe {
            core::ptr::write(self.buffer_ptr(), value);
            self.advance_mut(1);
        }
    }

    #[inline]
    fn put_bytes(&mut self, val: u8, cnt: usize) {
        debug_assert!(self.remaining_mut() > cnt);
        debug_assert!(self.remaining_mut() > 8);
        unsafe {
            core::ptr::write_bytes(self.buffer_ptr(), val, cnt);
            self.advance_mut(cnt);
        };
    }

    #[inline]
    fn put_slice(&mut self, src: &[u8]) {
        let len = src.len();
        debug_assert!(self.remaining_mut() > len);
        debug_assert!(self.remaining_mut() > 8);
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), self.buffer_ptr(), len);
            self.advance_mut(len);
        }
    }

    fn quote(&mut self) {
        self.put_u8(b'"');
    }

    #[cfg(feature = "inline_int")]
    #[inline]
    fn put_null(&mut self) {
        debug_assert!(self.cap.saturating_sub(self.len) > 8);
        unsafe {
            const VAL: u32 = u32::from_ne_bytes(*b"null");
            #[allow(clippy::cast_ptr_alignment)]
            core::ptr::write_unaligned(self.buffer_ptr().cast::<u32>(), VAL);
            self.advance_mut(4);
        }
    }

    #[cfg(not(feature = "inline_int"))]
    #[inline]
    fn put_null(&mut self) {
        debug_assert!(self.cap.saturating_sub(self.len) > 8);
        self.put_slice(b"null");
    }
}

pub(crate) trait WriteFormatter {
    /// Indentation this formatter adds to every item of a container.
    ///
    /// `array_open`/`map_open` apply it, but they run *after*
    /// `container_width`, so `container_width` adds it itself rather than
    /// reading the not-yet-incremented `writer.indent`.
    const ITEM_INDENT: usize;

    fn array_open(writer: &mut BytesWriter) -> Result<(), SerializeError>;

    fn array_close(writer: &mut BytesWriter) -> Result<(), SerializeError>;

    fn map_open(writer: &mut BytesWriter) -> Result<(), SerializeError>;

    fn map_key_value_separator(writer: &mut BytesWriter) -> Result<(), SerializeError>;

    fn map_close(writer: &mut BytesWriter) -> Result<(), SerializeError>;

    fn item_separator(writer: &mut BytesWriter) -> Result<(), SerializeError>;

    /// Bytes a container of `num_items` items needs, including its own
    /// delimiters, separators and indentation.
    ///
    /// Typed arrays pass the exact maximum JSON width of one item, excluding
    /// separators, which makes the result a sufficient bound for the whole
    /// array on its own. Python containers pass an estimate of the widest
    /// bounded value instead. A value of unbounded size in a Python container
    /// does its own reservation; a bounded value writes with no new check.
    #[inline]
    fn container_width(writer: &BytesWriter, num_items: usize, max_item_width: usize) -> usize {
        // Open/close indent the items one level deeper than the current indent.
        let indent = writer.indent.saturating_add(Self::ITEM_INDENT);
        // Per item: its value, the indent it sits at, and a separator.
        let item_width = max_item_width.saturating_add(indent).saturating_add(4);
        // Base: the open and close delimiters, each on its own indented line.
        OVERALLOCATION
            .saturating_add(indent.saturating_mul(2))
            .saturating_add(num_items.saturating_mul(item_width))
    }

    #[inline]
    fn reserve_array(
        writer: &mut BytesWriter,
        num_items: usize,
        max_item_width: usize,
    ) -> Result<(), SerializeError> {
        let width = Self::container_width(writer, num_items, max_item_width);
        writer.reserve(width)
    }
}

#[derive(Clone)]
pub(crate) struct CompactFormatter;

// everysk: these functions do not check the capacity. The container that
// calls them reserved the space: see `BytesWriter::enter_container`.
impl WriteFormatter for CompactFormatter {
    const ITEM_INDENT: usize = 0;

    #[inline]
    fn array_open(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_u8(b'[');
        Ok(())
    }

    #[inline]
    fn array_close(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_u8(b']');
        Ok(())
    }

    #[inline]
    fn map_open(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_u8(b'{');
        Ok(())
    }

    #[inline]
    fn map_key_value_separator(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_u8(b':');
        Ok(())
    }

    #[inline]
    fn map_close(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_u8(b'}');
        Ok(())
    }

    #[inline]
    fn item_separator(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_u8(b',');
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct IndentFormatter;

// everysk: no function here checks the capacity. The container that opens
// reserved the space for its delimiters, its separators and the indent of
// each item (`container_width`); a caller with no such reservation must call
// `BytesWriter::reserve_delimiter` first.
impl WriteFormatter for IndentFormatter {
    const ITEM_INDENT: usize = INDENT;

    #[inline]
    fn array_open(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.indent();
        writer.put_u8(b'[');
        writer.put_u8(b'\n');
        writer.put_indent();
        Ok(())
    }

    #[inline]
    fn array_close(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.dedent();
        writer.put_u8(b'\n');
        writer.put_indent();
        writer.put_u8(b']');
        Ok(())
    }

    #[inline]
    fn map_open(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.indent();
        writer.put_u8(b'{');
        writer.put_u8(b'\n');
        writer.put_indent();
        Ok(())
    }

    #[inline]
    fn map_key_value_separator(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_slice(b": ");
        Ok(())
    }

    #[inline]
    fn map_close(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.dedent();
        writer.put_u8(b'\n');
        writer.put_indent();
        writer.put_u8(b'}');
        Ok(())
    }

    #[inline]
    fn item_separator(writer: &mut BytesWriter) -> Result<(), SerializeError> {
        writer.put_slice(b",\n");
        writer.put_indent();
        Ok(())
    }
}
