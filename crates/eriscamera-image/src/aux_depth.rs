//! Extraction of embedded camera depth & disparity auxiliary maps (e.g. Apple iPhone Portrait
//! dual-camera disparity and LiDAR metric depth stored inside HEIC and ProRAW DNG containers).

use std::path::Path;

use crate::exif::Orientation;

/// Metric depth map (in meters) extracted directly from an image container's embedded auxiliary
/// depth or disparity data (aligned upright with the decoded photograph).
#[derive(Debug, Clone)]
pub struct EmbeddedDepthData {
    pub width: u32,
    pub height: u32,
    /// Metric depth in meters (`width * height` row-major).
    pub meters: Vec<f32>,
    /// True when the auxiliary plane was direct metric depth (e.g. LiDAR), false when disparity.
    pub is_direct_depth: bool,
    /// Human-readable backend description (e.g. `"Embedded LiDAR Depth"` or `"Embedded Portrait Depth"`).
    pub label: String,
}

/// Attempts to extract an embedded depth or disparity map from `path` (HEIC / ProRAW DNG) and
/// applies `orientation` so it aligns pixel-for-pixel with the upright photograph.
#[cfg(target_os = "macos")]
pub fn extract_embedded_depth(path: &Path, orientation: Orientation) -> Option<EmbeddedDepthData> {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::os::unix::ffi::OsStrExt;

    use half::f16;
    use objc2::runtime::AnyObject;
    use objc2_core_foundation::{CFDictionary, CFIndex, CFString, CFURL};
    use objc2_foundation::{NSData, NSDictionary, NSNumber, NSString};

    #[repr(C)]
    struct CGImageSource {
        _opaque: [u8; 0],
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithURL(url: &CFURL, options: Option<&CFDictionary>) -> *mut CGImageSource;
        fn CGImageSourceGetCount(isrc: &CGImageSource) -> usize;
        fn CGImageSourceCopyAuxiliaryDataInfoAtIndex(
            isrc: &CGImageSource,
            index: usize,
            auxiliary_data_type: &CFString,
        ) -> *mut CFDictionary;
        static kCGImageAuxiliaryDataTypeDepth: &'static CFString;
        static kCGImageAuxiliaryDataTypeDisparity: &'static CFString;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    struct OwnedCf(NonNull<c_void>);
    impl Drop for OwnedCf {
        fn drop(&mut self) {
            unsafe { CFRelease(self.0.as_ptr()) };
        }
    }

    let abs_path = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().ok()?.join(path) };
    let path_bytes = abs_path.as_os_str().as_bytes();
    let cf_url = unsafe {
        CFURL::from_file_system_representation(None, path_bytes.as_ptr(), path_bytes.len() as CFIndex, false)
    }?;

    let src_ptr = unsafe { CGImageSourceCreateWithURL(&cf_url, None) };
    let src_nn = NonNull::new(src_ptr)?;
    let _src_guard = OwnedCf(src_nn.cast());

    let count = unsafe { CGImageSourceGetCount(src_nn.as_ref()) }.clamp(1, 8);

    // Prefer direct metric Depth (LiDAR) over inverse Disparity (dual-camera Portrait).
    let aux_types: [(&CFString, bool, &str); 2] = [
        (unsafe { kCGImageAuxiliaryDataTypeDepth }, true, "Embedded Depth (LiDAR)"),
        (unsafe { kCGImageAuxiliaryDataTypeDisparity }, false, "Embedded Depth (Portrait)"),
    ];

    for (aux_type, is_direct, label) in aux_types {
        for idx in 0..count {
            let info_ptr = unsafe { CGImageSourceCopyAuxiliaryDataInfoAtIndex(src_nn.as_ref(), idx, aux_type) };
            let Some(info_nn) = NonNull::new(info_ptr) else {
                continue;
            };
            let _info_guard = OwnedCf(info_nn.cast());
            let dict: &NSDictionary<NSString, AnyObject> =
                unsafe { &*(info_nn.as_ptr() as *const NSDictionary<NSString, AnyObject>) };

            let data_obj = match dict.objectForKey(&NSString::from_str("AuxData")) {
                Some(o) => o,
                None => continue,
            };
            let desc_obj = match dict.objectForKey(&NSString::from_str("AuxDataInfo")) {
                Some(o) => o,
                None => continue,
            };

            let Some(ns_data) = data_obj.downcast_ref::<NSData>() else {
                continue;
            };
            let is_desc_dict: bool =
                unsafe { objc2::msg_send![&*desc_obj, isKindOfClass: objc2::class!(NSDictionary)] };
            if !is_desc_dict {
                continue;
            }
            let desc_dict: objc2::rc::Retained<NSDictionary<NSString, AnyObject>> =
                unsafe { objc2::rc::Retained::cast_unchecked(desc_obj) };

            let get_u32 = |key: &str| -> Option<u32> {
                let obj = desc_dict.objectForKey(&NSString::from_str(key))?;
                let num = obj.downcast_ref::<NSNumber>()?;
                u32::try_from(num.integerValue()).ok()
            };

            let width = match get_u32("Width") {
                Some(w) if w > 0 => w,
                _ => continue,
            };
            let height = match get_u32("Height") {
                Some(h) if h > 0 => h,
                _ => continue,
            };
            let bpr = match get_u32("BytesPerRow") {
                Some(b) if b > 0 => b as usize,
                _ => continue,
            };
            let pix_fmt = get_u32("PixelFormat").unwrap_or(0);

            // CoreVideo fourCCs:
            // 'hdep' (0x68646570) / 'hdis' (0x68646973) = 16-bit IEEE half float
            // 'fdep' (0x66646570) / 'fdis' (0x66646973) = 32-bit IEEE float
            let is_f16 = matches!(pix_fmt, 0x6864_6570 | 0x6864_6973) || (bpr / (width as usize) == 2);
            let is_f32 = matches!(pix_fmt, 0x6664_6570 | 0x6664_6973) || (bpr / (width as usize) == 4);
            if !is_f16 && !is_f32 {
                continue;
            }

            let bytes = unsafe { ns_data.as_bytes_unchecked() };
            if bytes.len() < bpr * (height as usize) {
                continue;
            }

            let mut meters = vec![0.0_f32; (width as usize) * (height as usize)];
            let mut valid_count = 0usize;
            for y in 0..(height as usize) {
                let row = &bytes[y * bpr..];
                for x in 0..(width as usize) {
                    let raw = if is_f16 {
                        let bits = u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]);
                        f16::from_bits(bits).to_f32()
                    } else {
                        f32::from_le_bytes([row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]])
                    };
                    let d = if raw.is_finite() && raw > 1e-4 {
                        valid_count += 1;
                        if is_direct { raw } else { 1.0 / raw }
                    } else {
                        0.0
                    };
                    meters[y * (width as usize) + x] = d;
                }
            }

            if valid_count < (width as usize * height as usize) / 10 {
                continue;
            }

            // Fill any NaN/zero invalid holes with median valid depth and clamp to metric range.
            let mut valid_vals: Vec<f32> = meters.iter().copied().filter(|&v| v > 0.0).collect();
            valid_vals.sort_by(|a, b| a.total_cmp(b));
            let median = valid_vals[valid_vals.len() / 2].clamp(0.10, 150.0);
            for m in &mut meters {
                if *m <= 0.0 || !m.is_finite() {
                    *m = median;
                } else {
                    *m = m.clamp(0.10, 200.0);
                }
            }

            let (rot_w, rot_h, rot_meters) = apply_orientation_to_plane(width, height, &meters, orientation);
            return Some(EmbeddedDepthData {
                width: rot_w,
                height: rot_h,
                meters: rot_meters,
                is_direct_depth: is_direct,
                label: label.to_string(),
            });
        }
    }

    None
}

#[cfg(not(target_os = "macos"))]
pub fn extract_embedded_depth(_path: &Path, _orientation: Orientation) -> Option<EmbeddedDepthData> {
    None
}

/// Applies EXIF [`Orientation`] to a scalar row-major plane (`width * height`) so embedded depth
/// aligns pixel-for-pixel with upright decoded photos.
pub fn apply_orientation_to_plane(
    width: u32,
    height: u32,
    src: &[f32],
    orientation: Orientation,
) -> (u32, u32, Vec<f32>) {
    let w = width as usize;
    let h = height as usize;
    if orientation == Orientation::Normal || w == 0 || h == 0 || src.len() != w * h {
        return (width, height, src.to_vec());
    }
    let (out_w, out_h) = if orientation.swaps_dimensions() { (h, w) } else { (w, h) };
    let mut dst = vec![0.0_f32; out_w * out_h];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = match orientation {
                Orientation::Normal => (x, y),
                Orientation::FlipH => (w - 1 - x, y),
                Orientation::Rotate180 => (w - 1 - x, h - 1 - y),
                Orientation::FlipV => (x, h - 1 - y),
                Orientation::Transpose => (y, x),
                Orientation::Rotate90Cw => (h - 1 - y, x),
                Orientation::Transverse => (h - 1 - y, w - 1 - x),
                Orientation::Rotate90Ccw => (y, w - 1 - x),
            };
            dst[dy * out_w + dx] = src[y * w + x];
        }
    }
    (out_w as u32, out_h as u32, dst)
}
