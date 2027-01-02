#![cfg(all(feature = "__matio", target_family = "unix"))]
//! Crosscheck the serde layer against the reference `matio` C library.
//!
// `matio-rs` on crates.io compiles its bundled libmatio with `MAT73=OFF`,
// which omits reading HDF5-based version 7.3 MAT files. This test links
// against the system libmatio through a hand-written FFI binding.
//
// Enabled by passing `--features __matio` to `hdf5-pure-crosscheck`. Requires
// libmatio installed (`brew install libmatio` on macOS, `apt install
// libmatio-dev` on Debian).

// =======================================================================
// FFI bindings to system libmatio.
// =======================================================================

mod ffi {
    use core::ffi::{c_char, c_int, c_uint, c_void};

    #[repr(C)]
    pub(super) struct Mat {
        _private: [u8; 0],
    }

    /// Layout of `matvar_t` from matio.h. Fields are stable public API.
    #[repr(C)]
    pub(super) struct MatVariable {
        pub nbytes: usize,
        pub rank: c_int,
        pub data_type: c_int,
        pub data_size: c_int,
        pub class_type: c_int,
        pub is_complex: c_int,
        pub is_global: c_int,
        pub is_logical: c_int,
        pub dims: *mut usize,
        pub name: *mut c_char,
        pub data: *mut c_void,
        pub mem_conserve: c_int,
        pub compression: c_int,
        pub internal: *mut c_void,
    }

    /// A complex variable's data pointer: matio splits the real and imaginary
    /// planes into two arrays, unlike the interleaved `{real, imag}` compound
    /// the file stores.
    #[repr(C)]
    pub(super) struct ComplexSplit {
        pub re: *const c_void,
        pub im: *const c_void,
    }

    // File versions
    pub(super) const MAT_FT_MAT73: c_uint = 0x0200;

    // Access modes
    pub(super) const MAT_ACC_RDONLY: c_int = 0;

    // matio_classes
    pub(super) const MAT_C_STRUCT: c_int = 2;
    pub(super) const MAT_C_DOUBLE: c_int = 6;
    pub(super) const MAT_C_INT16: c_int = 10;
    pub(super) const MAT_C_INT32: c_int = 12;
    pub(super) const MAT_C_UINT32: c_int = 13;

    // matio_types
    pub(super) const MAT_T_INT16: c_int = 3;
    pub(super) const MAT_T_INT32: c_int = 5;
    pub(super) const MAT_T_UINT32: c_int = 6;
    pub(super) const MAT_T_DOUBLE: c_int = 9;

    pub(super) const MAT_COMPRESSION_NONE: c_int = 0;

    /// `Mat_VarCreate` option flag marking the data as complex; the `data`
    /// pointer is then a `mat_complex_split_t` rather than a flat array.
    pub(super) const MAT_F_COMPLEX: c_int = 0x0800;

    unsafe extern "C" {
        #[link_name = "Mat_CreateVer"]
        pub(super) unsafe fn mat_create_ver(
            matname: *const c_char,
            hdr_str: *const c_char,
            version: c_uint,
        ) -> *mut Mat;
        #[link_name = "Mat_Open"]
        pub(super) unsafe fn mat_open(matname: *const c_char, mode: c_int) -> *mut Mat;
        #[link_name = "Mat_Close"]
        pub(super) unsafe fn mat_close(mat: *mut Mat) -> c_int;

        #[link_name = "Mat_VarRead"]
        pub(super) unsafe fn mat_var_read(mat: *mut Mat, name: *const c_char) -> *mut MatVariable;
        #[link_name = "Mat_VarFree"]
        pub(super) unsafe fn mat_var_free(matvar: *mut MatVariable);

        #[link_name = "Mat_VarCreate"]
        pub(super) unsafe fn mat_var_create(
            name: *const c_char,
            class_type: c_int,
            data_type: c_int,
            rank: c_int,
            dims: *const usize,
            data: *const c_void,
            opt: c_int,
        ) -> *mut MatVariable;
        #[link_name = "Mat_VarWrite"]
        pub(super) unsafe fn mat_var_write(
            mat: *mut Mat,
            matvar: *mut MatVariable,
            compress: c_int,
        ) -> c_int;

        #[link_name = "Mat_VarGetStructFieldByName"]
        pub(super) unsafe fn mat_var_get_struct_field_by_name(
            matvar: *const MatVariable,
            field_name: *const c_char,
            index: usize,
        ) -> *mut MatVariable;
        #[link_name = "Mat_VarCreateStruct2"]
        pub(super) unsafe fn mat_var_create_struct2(
            name: *const c_char,
            rank: c_int,
            dims: *const usize,
            fields: *const *const c_char,
        ) -> *mut MatVariable;
        #[link_name = "Mat_VarSetStructFieldByName"]
        pub(super) unsafe fn mat_var_set_struct_field_by_name(
            matvar: *mut MatVariable,
            field_name: *const c_char,
            index: usize,
            field: *mut MatVariable,
        ) -> *mut MatVariable;
    }
}

// =======================================================================
// Safe-ish wrappers. Test-quality: unwraps on error, does not impose any
// lifetime discipline on borrowed struct-field pointers.
// =======================================================================

use alloc::ffi::CString;
use core::ffi::c_void;
use core::ptr;
use std::path::Path;

pub(crate) struct MatFile {
    ptr: *mut ffi::Mat,
}

impl MatFile {
    /// Create a new empty v7.3 `.mat` file.
    pub(crate) fn create_v73(path: &Path) -> Self {
        let c = CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path and a null header string requests the default.
        let ptr = unsafe { ffi::mat_create_ver(c.as_ptr(), ptr::null(), ffi::MAT_FT_MAT73) };
        assert!(!ptr.is_null(), "Mat_CreateVer failed for {path:?}");
        Self { ptr }
    }

    /// Open an existing `.mat` file for reading.
    pub(crate) fn open(path: &Path) -> Self {
        let c = CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path and `MAT_ACC_RDONLY` is a valid open mode.
        let ptr = unsafe { ffi::mat_open(c.as_ptr(), ffi::MAT_ACC_RDONLY) };
        assert!(!ptr.is_null(), "Mat_Open failed for {path:?}");
        Self { ptr }
    }

    /// Read a named variable (fully, including data). Returns `None` if not found.
    pub(crate) fn read(&self, name: &str) -> Option<MatVar> {
        let c = CString::new(name).unwrap();
        // SAFETY: `self.ptr` is an open matio handle and `c` is a valid NUL-terminated name.
        let p = unsafe { ffi::mat_var_read(self.ptr, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(MatVar {
                ptr: p,
                owned: true,
            })
        }
    }

    /// Write a prepared `MatVar` to this file.
    pub(crate) fn write(&self, var: MatVar) {
        // SAFETY: `self.ptr` is an open writable matio handle and `var.ptr` is a live variable.
        let rc = unsafe { ffi::mat_var_write(self.ptr, var.ptr, ffi::MAT_COMPRESSION_NONE) };
        assert_eq!(rc, 0, "Mat_VarWrite failed ({rc})");
        // matio keeps a reference after Mat_VarWrite; still must free on our side.
        drop(var);
    }
}

impl Drop for MatFile {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is an open matio handle owned exclusively by `self`.
        unsafe {
            ffi::mat_close(self.ptr);
        }
    }
}

/// Reference to a MATLAB variable. `owned = true` means the pointer came from
/// `Mat_VarRead` / `Mat_VarCreate` and we must free it; `owned = false` means
/// it's a child pointer (struct field) owned by a parent.
pub(crate) struct MatVar {
    ptr: *mut ffi::MatVariable,
    owned: bool,
}

impl MatVar {
    // ---- builders ----

    fn create_numeric<T: Copy>(
        name: &str,
        class_type: i32,
        data_type: i32,
        dims: &[usize],
        data: &[T],
    ) -> Self {
        let c = CString::new(name).unwrap();
        let rank = i32::try_from(dims.len()).unwrap();
        // SAFETY: `c` is NUL-terminated, `dims` has `rank` entries, and `data` holds the elements
        // copied by `Mat_VarCreate`.
        let ptr = unsafe {
            ffi::mat_var_create(
                c.as_ptr(),
                class_type,
                data_type,
                rank,
                dims.as_ptr(),
                data.as_ptr().cast::<c_void>(),
                0,
            )
        };
        assert!(!ptr.is_null(), "Mat_VarCreate({name}) failed");
        Self { ptr, owned: true }
    }

    pub(crate) fn f64_scalar(name: &str, v: f64) -> Self {
        Self::create_numeric(name, ffi::MAT_C_DOUBLE, ffi::MAT_T_DOUBLE, &[1, 1], &[v])
    }
    pub(crate) fn f64_row_vec(name: &str, v: &[f64]) -> Self {
        Self::create_numeric(name, ffi::MAT_C_DOUBLE, ffi::MAT_T_DOUBLE, &[1, v.len()], v)
    }
    /// Build a 2-D f64 matrix. `data` must be in column-major order (MATLAB).
    pub(crate) fn f64_matrix(name: &str, rows: usize, cols: usize, col_major: &[f64]) -> Self {
        assert_eq!(col_major.len(), rows * cols);
        Self::create_numeric(
            name,
            ffi::MAT_C_DOUBLE,
            ffi::MAT_T_DOUBLE,
            &[rows, cols],
            col_major,
        )
    }
    /// Build a complex variable of `class_type` from split real/imaginary
    /// planes, the form matio takes complex data in. `dims` are MATLAB dims.
    fn create_complex<T: Copy>(
        name: &str,
        class_type: i32,
        data_type: i32,
        dims: &[usize],
        re: &[T],
        im: &[T],
    ) -> Self {
        assert_eq!(re.len(), im.len());
        let c = CString::new(name).unwrap();
        let split = ffi::ComplexSplit {
            re: re.as_ptr().cast::<c_void>(),
            im: im.as_ptr().cast::<c_void>(),
        };
        let rank = i32::try_from(dims.len()).unwrap();
        // SAFETY: `c` is NUL-terminated, `dims` has `rank` entries, and `split` points to the real
        // and imaginary slices copied by `Mat_VarCreate` under `MAT_F_COMPLEX`.
        let ptr = unsafe {
            ffi::mat_var_create(
                c.as_ptr(),
                class_type,
                data_type,
                rank,
                dims.as_ptr(),
                ptr::from_ref(&split).cast::<c_void>(),
                ffi::MAT_F_COMPLEX,
            )
        };
        assert!(!ptr.is_null(), "Mat_VarCreate({name}) failed");
        Self { ptr, owned: true }
    }

    pub(crate) fn complex_i16_row_vec(name: &str, re: &[i16], im: &[i16]) -> Self {
        Self::create_complex(
            name,
            ffi::MAT_C_INT16,
            ffi::MAT_T_INT16,
            &[1, re.len()],
            re,
            im,
        )
    }

    pub(crate) fn i32_scalar(name: &str, v: i32) -> Self {
        Self::create_numeric(name, ffi::MAT_C_INT32, ffi::MAT_T_INT32, &[1, 1], &[v])
    }
    pub(crate) fn i32_row_vec(name: &str, v: &[i32]) -> Self {
        Self::create_numeric(name, ffi::MAT_C_INT32, ffi::MAT_T_INT32, &[1, v.len()], v)
    }
    pub(crate) fn u32_scalar(name: &str, v: u32) -> Self {
        Self::create_numeric(name, ffi::MAT_C_UINT32, ffi::MAT_T_UINT32, &[1, 1], &[v])
    }

    // ---- accessors ----

    pub(crate) fn class_type(&self) -> i32 {
        // SAFETY: `self.ptr` points to an initialized `MatVariable` for the lifetime of `self`.
        unsafe { (*self.ptr).class_type }
    }
    pub(crate) fn rank(&self) -> i32 {
        // SAFETY: `self.ptr` points to an initialized `MatVariable` for the lifetime of `self`.
        unsafe { (*self.ptr).rank }
    }
    pub(crate) fn dims(&self) -> Vec<usize> {
        let r = usize::try_from(self.rank()).unwrap();
        if r == 0 {
            return Vec::new();
        }
        // SAFETY: `self.ptr` points to an initialized `MatVariable` for the lifetime of `self`.
        let dp = unsafe { (*self.ptr).dims };
        assert!(!dp.is_null(), "MatVariable::dims is null for rank {r}");
        // SAFETY: `dp` points to `r` initialized `usize` dimensions owned by `self.ptr`.
        unsafe { core::slice::from_raw_parts(dp, r) }.to_vec()
    }
    pub(crate) fn nelements(&self) -> usize {
        self.dims().iter().product()
    }
    pub(crate) fn is_complex(&self) -> bool {
        // SAFETY: `self.ptr` points to an initialized `MatVariable` for the lifetime of `self`.
        unsafe { (*self.ptr).is_complex != 0 }
    }

    /// Read data as a `Vec<T>`. The caller is responsible for picking a T
    /// matching the on-disk class.
    pub(crate) fn data_as<T: Copy>(&self) -> Vec<T> {
        let n = self.nelements();
        if n == 0 {
            return Vec::new();
        }
        // SAFETY: `self.ptr` points to an initialized `MatVariable` for the lifetime of `self`.
        let p = unsafe { (*self.ptr).data }.cast::<T>();
        assert!(!p.is_null(), "MatVariable::data is null for {n} elements");
        // SAFETY: `p` points to `n` initialized `T` values matching the variable's stored class.
        unsafe { core::slice::from_raw_parts(p, n) }.to_vec()
    }

    /// Read a complex variable's split real and imaginary planes. `T` must
    /// match the on-disk component class.
    pub(crate) fn complex_data_as<T: Copy>(&self) -> (Vec<T>, Vec<T>) {
        assert!(self.is_complex(), "variable is not complex");
        let n = self.nelements();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        // SAFETY: `self.ptr` points to an initialized `MatVariable` for the lifetime of `self`.
        let data = unsafe { (*self.ptr).data }.cast::<ffi::ComplexSplit>();
        assert!(!data.is_null(), "complex MatVariable::data is null");
        // SAFETY: A complex variable's `data` pointer references a live `ComplexSplit`.
        let split = unsafe { &*data };
        assert!(
            !split.re.is_null() && !split.im.is_null(),
            "complex split planes are null for {n} elements"
        );
        // SAFETY: `split.re` points to `n` initialized `T` real components owned by `self.ptr`.
        let re = unsafe { core::slice::from_raw_parts(split.re.cast::<T>(), n) }.to_vec();
        // SAFETY: `split.im` points to `n` initialized `T` imaginary components owned by `self.ptr`.
        let im = unsafe { core::slice::from_raw_parts(split.im.cast::<T>(), n) }.to_vec();
        (re, im)
    }

    pub(crate) fn scalar_f64(&self) -> f64 {
        assert_eq!(self.class_type(), ffi::MAT_C_DOUBLE);
        assert_eq!(self.nelements(), 1);
        self.data_as::<f64>()[0]
    }
    pub(crate) fn scalar_i32(&self) -> i32 {
        assert_eq!(self.class_type(), ffi::MAT_C_INT32);
        assert_eq!(self.nelements(), 1);
        self.data_as::<i32>()[0]
    }
    pub(crate) fn scalar_u32(&self) -> u32 {
        assert_eq!(self.class_type(), ffi::MAT_C_UINT32);
        assert_eq!(self.nelements(), 1);
        self.data_as::<u32>()[0]
    }

    /// Access a struct field by name. The returned borrow is invalidated if
    /// this parent is dropped; tests must not move the parent.
    pub(crate) fn field(&self, name: &str) -> Option<Self> {
        let c = CString::new(name).unwrap();
        // SAFETY: `self.ptr` is a live `MatVariable` and `c` is a valid NUL-terminated field name.
        let p = unsafe { ffi::mat_var_get_struct_field_by_name(self.ptr, c.as_ptr(), 0) };
        if p.is_null() {
            None
        } else {
            Some(Self {
                ptr: p,
                owned: false,
            })
        }
    }

    // ---- struct building (for write tests) ----

    /// Build an empty struct variable with the given field names. Fields are
    /// populated afterwards via [`set_field`](Self::set_field).
    pub(crate) fn empty_struct(name: &str, field_names: &[&str]) -> Self {
        let c = CString::new(name).unwrap();
        let dims = [1usize, 1];
        // Mat_VarCreateStruct2 expects a NULL-terminated array of C strings
        // (unlike the deprecated Mat_VarCreateStruct which takes a count).
        let cfields: Vec<CString> = field_names
            .iter()
            .map(|f| CString::new(*f).unwrap())
            .collect();
        let mut cfield_ptrs: Vec<*const core::ffi::c_char> =
            cfields.iter().map(|c| c.as_ptr()).collect();
        cfield_ptrs.push(ptr::null());
        // SAFETY: `c` is NUL-terminated, `dims` has two entries, and `cfield_ptrs` is
        // NULL-terminated.
        let ptr = unsafe {
            ffi::mat_var_create_struct2(c.as_ptr(), 2, dims.as_ptr(), cfield_ptrs.as_ptr())
        };
        assert!(!ptr.is_null(), "Mat_VarCreateStruct2({name}) failed");
        Self { ptr, owned: true }
    }

    /// Build MATLAB `struct([])`: a struct array of zero elements and no
    /// fields. The reference library's own encoding of the value the serde
    /// writer produces for `None` under `NullPolicy::EmptyStructArray`.
    pub(crate) fn empty_struct_array(name: &str) -> Self {
        let c = CString::new(name).unwrap();
        let dims = [0usize, 0];
        let field_ptrs: [*const core::ffi::c_char; 1] = [ptr::null()];
        // SAFETY: `c` is NUL-terminated, `dims` has two entries, and `field_ptrs` is
        // NULL-terminated.
        let ptr = unsafe {
            ffi::mat_var_create_struct2(c.as_ptr(), 2, dims.as_ptr(), field_ptrs.as_ptr())
        };
        assert!(!ptr.is_null(), "Mat_VarCreateStruct2({name}) failed");
        Self { ptr, owned: true }
    }

    /// Attach `value` as the named field. Transfers ownership of `value`.
    pub(crate) fn set_field(&mut self, name: &str, mut value: Self) {
        let c = CString::new(name).unwrap();
        let raw = value.ptr;
        // After transfer, the struct owns the child. Prevent our Drop from
        // double-freeing.
        value.owned = false;
        // SAFETY: `self.ptr` is a live struct variable, `c` is NUL-terminated, and ownership of
        // `raw` transfers to `self.ptr` with `value.owned` cleared so `Drop` does not free it.
        unsafe {
            ffi::mat_var_set_struct_field_by_name(self.ptr, c.as_ptr(), 0, raw);
        }
    }
}

impl Drop for MatVar {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: `self.owned` marks `self.ptr` as an exclusively owned `MatVariable`.
            unsafe {
                ffi::mat_var_free(self.ptr);
            }
        }
    }
}

// =======================================================================
// Tests
// =======================================================================

use hdf5_pure_mat::{ComplexI16, MatBuilder, Matrix, Options};
use serde::{Deserialize, Serialize};

use test_util_hdf5::lock;

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Scalars {
    x: f64,
    n: i32,
    u: u32,
}

#[test]
fn matio_reads_scalars_from_hdf5_pure() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scalars.mat");
    hdf5_pure_mat::to_file(
        &Scalars {
            x: 1.5,
            n: -7,
            u: 42,
        },
        &path,
    )
    .unwrap();

    let f = MatFile::open(&path);
    assert_eq!(f.read("x").unwrap().scalar_f64(), 1.5);
    assert_eq!(f.read("n").unwrap().scalar_i32(), -7);
    assert_eq!(f.read("u").unwrap().scalar_u32(), 42);
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Vectors {
    xs: Vec<f64>,
    ns: Vec<i32>,
}

#[test]
fn matio_reads_vectors_from_hdf5_pure() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vectors.mat");
    hdf5_pure_mat::to_file(
        &Vectors {
            xs: vec![1.0, 2.0, 3.0, 4.0],
            ns: vec![-1, 0, 1],
        },
        &path,
    )
    .unwrap();

    // matio reports dims in MATLAB order (post-transpose), so our HDF5 shape
    // [1, N] — which represents a MATLAB column vector — is presented as
    // [N, 1]. The values are unchanged.
    let f = MatFile::open(&path);
    let xs_v = f.read("xs").unwrap();
    assert_eq!(xs_v.class_type(), ffi::MAT_C_DOUBLE);
    assert_eq!(xs_v.dims(), vec![4, 1]);
    assert_eq!(xs_v.data_as::<f64>(), vec![1.0, 2.0, 3.0, 4.0]);

    let ns_v = f.read("ns").unwrap();
    assert_eq!(ns_v.class_type(), ffi::MAT_C_INT32);
    assert_eq!(ns_v.dims(), vec![3, 1]);
    assert_eq!(ns_v.data_as::<i32>(), vec![-1, 0, 1]);
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct MatrixOnly {
    m: Matrix<f64>,
}

#[test]
fn matio_reads_2d_matrix_from_hdf5_pure() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matrix.mat");

    // Rust row-major 2×3:
    //   [[1 2 3]
    //    [4 5 6]]
    let v = MatrixOnly {
        m: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    };
    hdf5_pure_mat::to_file(&v, &path).unwrap();

    let f = MatFile::open(&path);
    let m = f.read("m").unwrap();
    assert_eq!(m.class_type(), ffi::MAT_C_DOUBLE);
    // matio exposes the MATLAB shape directly: 2 rows × 3 cols.
    assert_eq!(m.dims(), vec![2, 3]);
    // Stored column-major.
    assert_eq!(m.data_as::<f64>(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Config {
    threshold: f64,
    trial: i32,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Nested {
    name: i32, // using i32 to keep matio-side decoding simple
    config: Config,
}

#[test]
fn matio_reads_nested_struct_from_hdf5_pure() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested.mat");

    hdf5_pure_mat::to_file(
        &Nested {
            name: 99,
            config: Config {
                threshold: 0.25,
                trial: 3,
            },
        },
        &path,
    )
    .unwrap();

    let f = MatFile::open(&path);
    assert_eq!(f.read("name").unwrap().scalar_i32(), 99);

    let cfg = f.read("config").unwrap();
    assert_eq!(cfg.class_type(), ffi::MAT_C_STRUCT);
    let threshold = cfg.field("threshold").unwrap();
    assert_eq!(threshold.scalar_f64(), 0.25);
    let trial = cfg.field("trial").unwrap();
    assert_eq!(trial.scalar_i32(), 3);
}

// ---------------------------------------------------------------------------
// matio → hdf5-pure
// ---------------------------------------------------------------------------

#[test]
fn hdf5_pure_reads_scalars_written_by_matio() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matio_scalars.mat");
    {
        let f = MatFile::create_v73(&path);
        f.write(MatVar::f64_scalar("x", 1.5));
        f.write(MatVar::i32_scalar("n", -7));
        f.write(MatVar::u32_scalar("u", 42));
    }

    let parsed: Scalars = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(
        parsed,
        Scalars {
            x: 1.5,
            n: -7,
            u: 42
        }
    );
}

#[test]
fn hdf5_pure_reads_vectors_written_by_matio() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matio_vectors.mat");
    {
        let f = MatFile::create_v73(&path);
        f.write(MatVar::f64_row_vec("xs", &[1.0, 2.0, 3.0, 4.0]));
        f.write(MatVar::i32_row_vec("ns", &[-1, 0, 1]));
    }

    let parsed: Vectors = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(
        parsed,
        Vectors {
            xs: vec![1.0, 2.0, 3.0, 4.0],
            ns: vec![-1, 0, 1]
        }
    );
}

#[test]
fn hdf5_pure_reads_matrix_written_by_matio() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matio_matrix.mat");
    {
        let f = MatFile::create_v73(&path);
        // MATLAB 2×3 matrix in column-major order:
        //   [[1 2 3]
        //    [4 5 6]]  -> columns [1,4,2,5,3,6]
        f.write(MatVar::f64_matrix(
            "m",
            2,
            3,
            &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        ));
    }

    let parsed: MatrixOnly = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(parsed.m.rows(), 2);
    assert_eq!(parsed.m.cols(), 3);
    assert_eq!(parsed.m.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn hdf5_pure_reads_nested_struct_written_by_matio() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matio_nested.mat");
    {
        let f = MatFile::create_v73(&path);
        f.write(MatVar::i32_scalar("name", 99));

        let mut cfg = MatVar::empty_struct("config", &["threshold", "trial"]);
        cfg.set_field("threshold", MatVar::f64_scalar("threshold", 0.25));
        cfg.set_field("trial", MatVar::i32_scalar("trial", 3));
        f.write(cfg);
    }

    let parsed: Nested = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(
        parsed,
        Nested {
            name: 99,
            config: Config {
                threshold: 0.25,
                trial: 3
            }
        }
    );
}

// ---------------------------------------------------------------------------
// Full roundtrip: hdf5-pure → matio → hdf5-pure
// ---------------------------------------------------------------------------

#[test]
fn full_roundtrip_via_matio() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path1 = dir.path().join("a.mat");
    let path2 = dir.path().join("b.mat");

    hdf5_pure_mat::to_file(
        &Vectors {
            xs: vec![0.5, 1.5, 2.5],
            ns: vec![10, 20, 30],
        },
        &path1,
    )
    .unwrap();

    // matio reads → matio rewrites
    {
        let src = MatFile::open(&path1);
        let xs = src.read("xs").unwrap().data_as::<f64>();
        let ns = src.read("ns").unwrap().data_as::<i32>();

        let dst = MatFile::create_v73(&path2);
        dst.write(MatVar::f64_row_vec("xs", &xs));
        dst.write(MatVar::i32_row_vec("ns", &ns));
    }

    let parsed: Vectors = hdf5_pure_mat::from_file(&path2).unwrap();
    assert_eq!(parsed.xs, vec![0.5, 1.5, 2.5]);
    assert_eq!(parsed.ns, vec![10, 20, 30]);
}

/// Regression: a column-vector matrix written by matio (MATLAB [N,1]) must
/// round-trip through our Matrix<T> reader as a Matrix of shape (N, 1), not
/// (1, N). This exercises the reader path that used to silently flatten 2-D
/// datasets with a unit dimension into `Vec1D` and lose the orientation.
#[test]
fn hdf5_pure_reads_column_vector_matrix_from_matio() {
    #[derive(serde::Deserialize)]
    struct ColOnly {
        m: Matrix<f64>,
    }

    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("colvec.mat");
    {
        let f = MatFile::create_v73(&path);
        // MATLAB 3×1 column. Column-major bytes of a 3×1 are just [a, b, c].
        f.write(MatVar::f64_matrix("m", 3, 1, &[10.0, 20.0, 30.0]));
    }

    let parsed: ColOnly = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(parsed.m.rows(), 3);
    assert_eq!(parsed.m.cols(), 1);
    assert_eq!(parsed.m.data(), &[10.0, 20.0, 30.0]);
}

/// Companion: row-vector matrix from matio round-trips as (1, N).
#[test]
fn hdf5_pure_reads_row_vector_matrix_from_matio() {
    #[derive(serde::Deserialize)]
    struct RowOnly {
        m: Matrix<f64>,
    }

    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rowvec.mat");
    {
        let f = MatFile::create_v73(&path);
        // MATLAB 1×4 row. Column-major bytes of a 1×4 are [a, b, c, d].
        f.write(MatVar::f64_matrix("m", 1, 4, &[10.0, 20.0, 30.0, 40.0]));
    }

    let parsed: RowOnly = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(parsed.m.rows(), 1);
    assert_eq!(parsed.m.cols(), 4);
    assert_eq!(parsed.m.data(), &[10.0, 20.0, 30.0, 40.0]);
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Capture {
    samples: Vec<ComplexI16>,
}

/// matio reports the complex flag and the element class as two independent
/// facts, so this is the check that both agree: a complex `int16` array, not
/// a complex double and not a two-field struct.
#[test]
fn matio_reads_complex_int16_from_hdf5_pure() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.mat");

    hdf5_pure_mat::to_file(
        &Capture {
            samples: vec![
                ComplexI16::new(i16::MIN, i16::MAX),
                ComplexI16::new(0, -1),
                ComplexI16::new(1234, -4321),
            ],
        },
        &path,
    )
    .unwrap();

    let f = MatFile::open(&path);
    let v = f.read("samples").unwrap();
    assert!(v.is_complex(), "matio should see a complex array");
    assert_eq!(v.class_type(), ffi::MAT_C_INT16);
    assert_eq!(v.nelements(), 3);

    let (re, im) = v.complex_data_as::<i16>();
    assert_eq!(re, vec![i16::MIN, 0, 1234]);
    assert_eq!(im, vec![i16::MAX, -1, -4321]);
}

/// The other direction, and the one that settles what the layout should be:
/// `libmatio` — the reference C implementation of the MAT format — writes the
/// complex `int16` array, and this crate reads it. Nothing about the encoding
/// is this crate's choice here.
#[test]
fn hdf5_pure_reads_complex_int16_written_by_matio() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matio_capture.mat");
    {
        let f = MatFile::create_v73(&path);
        f.write(MatVar::complex_i16_row_vec(
            "samples",
            &[i16::MIN, 0, 1234],
            &[i16::MAX, -1, -4321],
        ));
    }

    // The datatype matio produced is the one this crate writes: a 4-byte
    // compound, `real` at 0 and `imag` at 2, both 2-byte signed integers.
    let file = hdf5_pure::File::open(&path).unwrap();
    let ds = file.dataset("samples").unwrap();
    let datatype = ds.datatype().unwrap();
    let hdf5_pure::Datatype::Compound(compound) = datatype else {
        panic!("expected a compound datatype, got {datatype:?}");
    };
    assert_eq!(compound.size().get(), 4);
    let members = compound.members();
    assert_eq!(members[0].name().as_bytes(), b"real");
    assert_eq!(members[0].byte_offset(), 0);
    assert_eq!(members[1].name().as_bytes(), b"imag");
    assert_eq!(members[1].byte_offset(), 2);
    for m in members {
        let hdf5_pure::Datatype::FixedPoint(numeric) = m.datatype() else {
            panic!("expected a fixed-point component, got {:?}", m.datatype());
        };
        assert_eq!(numeric.size().get(), 2);
        assert!(numeric.layout().signed());
    }

    // And so are the attribute conventions: the class names the component,
    // and no `MATLAB_int_decode` accompanies a numeric class (matio writes
    // that one only for `logical` and `char`).
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(
        attrs
            .get("MATLAB_class")
            .and_then(hdf5_pure::AttrValue::as_str),
        Some("int16")
    );
    assert!(!attrs.contains_key("MATLAB_int_decode"));

    let parsed: Capture = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(
        parsed,
        Capture {
            samples: vec![
                ComplexI16::new(i16::MIN, i16::MAX),
                ComplexI16::new(0, -1),
                ComplexI16::new(1234, -4321),
            ]
        }
    );

    // Same MATLAB dims through this crate's builder: the stored shape and the
    // payload bytes come out identical to matio's, interleaved `(re, im)`
    // little-endian pairs.
    let ours = dir.path().join("ours_capture.mat");
    let mut mb = MatBuilder::new(Options::default());
    mb.write_complex_i16(
        "samples",
        &[1, 3],
        &[(i16::MIN, i16::MAX), (0, -1), (1234, -4321)],
    )
    .unwrap();
    std::fs::write(&ours, mb.finish().unwrap()).unwrap();

    let our_ds = hdf5_pure::File::open(&ours).unwrap();
    let our_ds = our_ds.dataset("samples").unwrap();
    assert_eq!(our_ds.shape().unwrap(), ds.shape().unwrap());
    assert_eq!(our_ds.read_raw().unwrap(), ds.read_raw().unwrap());
}

// ---------------------------------------------------------------------------
// Empty markers
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct MaybeHolder {
    maybe: Option<u8>,
    tail: i32,
}

// Compares `hdf5_pure_mat::to_bytes` and `hdf5_pure_mat::to_bytes_with_options` on a `None` field
// under default `NullPolicy::EmptyStructArray`, and checks the marker against libmatio.
#[test]
fn empty_struct_array_agrees_with_matio_and_across_both_emitters() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let v = MaybeHolder {
        maybe: None,
        tail: 7,
    };

    let no_options = hdf5_pure_mat::to_bytes(&v).unwrap();
    let with_options = hdf5_pure_mat::to_bytes_with_options(&v, &Options::default()).unwrap();
    assert_eq!(
        no_options, with_options,
        "`to_bytes` and `to_bytes_with_options(&Options::default())` must agree byte for byte"
    );

    let path = dir.path().join("maybe.mat");
    std::fs::write(&path, &no_options).unwrap();

    // The empty marker itself: zero-element dataset, MATLAB `[0, 0]`, tagged.
    let f = hdf5_pure::File::open(&path).unwrap();
    let ds = f.dataset("maybe").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2]);
    assert_eq!(ds.read::<u64>().unwrap(), vec![0, 0]);
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(
        attrs
            .get("MATLAB_class")
            .and_then(hdf5_pure::AttrValue::as_str),
        Some("struct")
    );
    assert!(attrs.contains_key("MATLAB_empty"));

    // matio reads it as a struct, and the field after it still parses, so the
    // marker doesn't derail the rest of the file.
    let mf = MatFile::open(&path);
    let var = mf.read("maybe").expect("matio reads the empty marker");
    assert_eq!(var.class_type(), ffi::MAT_C_STRUCT);
    assert_eq!(mf.read("tail").unwrap().scalar_i32(), 7);

    // Pin the geometry matio reports, which the class assertion above does not
    // cover — and which is the real reason the data-as-dims encoding is the
    // default. Under it the payload *is* the dims vector, so the reference
    // library recovers the shape and reports zero elements.
    //
    // The zero-element encoding this replaced left the payload empty, and matio
    // then recovered nothing: rank 0, no dims, and an element count of 1 (the
    // empty product) for a value that is empty. That is what forced MATLAB-side
    // emptiness to be tested with `isempty(fieldnames(x))` rather than a bare
    // `isempty(x)`, since a reader trusting the count saw one element.
    assert_eq!(
        (var.rank(), var.dims(), var.nelements()),
        (2, vec![0, 0], 0)
    );

    // And the marker matches what matio itself writes, in every part: matio uses
    // the data-as-dims encoding too, so the shape and payload now agree rather
    // than only the element type.
    let theirs = dir.path().join("matio_empty.mat");
    {
        let g = MatFile::create_v73(&theirs);
        g.write(MatVar::empty_struct_array("maybe"));
    }
    let tf = hdf5_pure::File::open(&theirs).unwrap();
    let their_ds = tf.dataset("maybe").unwrap();
    assert_eq!(their_ds.shape().unwrap(), ds.shape().unwrap());
    assert_eq!(their_ds.read::<u64>().unwrap(), ds.read::<u64>().unwrap());
    assert_eq!(
        their_ds.datatype().unwrap().numeric_kind(),
        ds.datatype().unwrap().numeric_kind()
    );
}

/// Reading the same file back reconstructs the `None`, without the
/// `#[serde(default)]` the dropped-field encoding used to require.
#[test]
fn empty_struct_array_reads_back_as_none() {
    let _g = lock::matio_lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("maybe_roundtrip.mat");
    let v = MaybeHolder {
        maybe: None,
        tail: 7,
    };
    hdf5_pure_mat::to_file(&v, &path).unwrap();
    let parsed: MaybeHolder = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(parsed, v);
}
